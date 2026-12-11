# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""Streaming forecasts, available with TiRex-2 PRO.

The streamer of TiRex-2 PRO (``tirex2.pro.TiRex2Streamer``) carries a recurrent state from call to call, so that only
the new observations run through the model. A client sends the full context of its stream with every request, together
with the stream id the server handed out. The server keeps, per stream id, the state and the length of the context it
has seen, and feeds the model only the context beyond that length. A stream the server does not know (no id, or
expired, evicted or lost with a restart) is recovered from the context under a new id, so the context is the source of
truth and the state only a cache.

Stream ids are UUIDs created by the server. A single streaming worker process holds the streamer and the state of every
stream; running all streams in one process keeps the updates of each stream in order.
"""

import asyncio
import multiprocessing as mp
import os
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Executor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import torch

from app.config import Settings
from app.utils import cpu_quota, exit_with_parent
from tirex2 import TimeseriesType, load_model

Series = tuple[np.ndarray, np.ndarray | None, np.ndarray | None]

PRO_REQUIRED_MESSAGE = (
    "Streaming forecasts require TiRex-2 PRO. Please use a TiRex-2 PRO license to enable streaming; "
    "contact NXAI for details."
)


class StreamingUnavailableError(Exception):
    """Streaming was requested, but TiRex-2 PRO is not installed."""

    def __init__(self):
        super().__init__(PRO_REQUIRED_MESSAGE)


class StreamNotFoundError(Exception):
    """No stream with the given id, e.g. because it was closed or expired."""


def import_streamer():
    """The ``TiRex2Streamer`` class of TiRex-2 PRO, or None if TiRex-2 PRO is not installed or not compatible."""
    try:
        from tirex2.pro import TiRex2Streamer
    except ImportError as e:
        print(f"Streaming disabled, TiRex-2 PRO is not available: {e}", flush=True)
        return None
    return TiRex2Streamer


class StreamPool:
    """Forecasts streams in a single worker process that keeps the state of every stream."""

    def __init__(self, settings: Settings, executor: Executor | None = None):
        self.executor = executor or _start_worker(settings)

    async def forecast(
        self,
        stream_id: str | None,
        ts: TimeseriesType,
        prediction_length: int,
        future_covariate_lead: int | None = None,
    ) -> tuple[np.ndarray, str]:
        """Forecast ``[targets, quantiles, prediction_length]`` after the full context ``ts`` of a stream.

        Returns the forecast and the id of the stream, to send with the next request. For a known ``stream_id``, only
        the context beyond the length seen so far runs through the model. Without a ``stream_id``, for an unknown one,
        or for a context shorter than the one seen, the stream is (re)started from ``ts`` under a new id.
        """
        if prediction_length < 1:
            raise ValueError(f"prediction_length must be >= 1, got {prediction_length}.")
        return await self._run(_forecast_in_worker, stream_id, _to_series(ts), prediction_length, future_covariate_lead)

    async def append(self, stream_id: str, new: TimeseriesType, prediction_length: int) -> tuple[np.ndarray, int]:
        """Forecast after feeding only the new observations ``new`` of a known stream.

        Returns the forecast and the context length of the stream including ``new``.

        Unlike ``forecast``, the server cannot recover a stream it does not know, as it never sees the full context:
        an unknown ``stream_id`` raises ``StreamNotFoundError``. Future covariates of ``new`` start at its first step.
        """
        if prediction_length < 1:
            raise ValueError(f"prediction_length must be >= 1, got {prediction_length}.")
        return await self._run(_append_in_worker, stream_id, _to_series(new), prediction_length)

    async def close(self, stream_id: str) -> None:
        """Drop the state of a stream."""
        if not await self._run(_close_in_worker, stream_id):
            raise StreamNotFoundError(f"No stream with id {stream_id!r}.")

    async def _run(self, fn, *args):
        try:
            return await asyncio.wrap_future(self.executor.submit(fn, *args))
        except BrokenProcessPool:
            print("The streaming worker died, shutting down the server.", flush=True)
            os._exit(1)


def _start_worker(settings: Settings) -> ProcessPoolExecutor:
    print("Starting the streaming worker and warming up...", flush=True)
    executor = ProcessPoolExecutor(
        1, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(settings,)
    )
    executor.submit(_noop).result()
    return executor


_streamer = None
# stream id -> (state, context length seen, last used), least recently used first
_streams: "OrderedDict[str, tuple[object, int, float]]" = OrderedDict()
_stream_ttl: float = 3600.0
_max_streams: int = 10000


def _init_worker(settings: Settings):
    global _streamer, _stream_ttl, _max_streams
    exit_with_parent()
    _stream_ttl = settings.stream_ttl_s
    _max_streams = settings.max_streams
    if settings.model_device == "cpu":
        cpus = min(torch.get_num_threads(), cpu_quota() or torch.get_num_threads())
        torch.set_num_threads(max(1, cpus // settings.model_workers))

    streamer_cls = import_streamer()
    if streamer_cls is None:
        raise RuntimeError(PRO_REQUIRED_MESSAGE)
    _streamer = streamer_cls(load_model(settings.model_path, device=settings.model_device))

    # warm up on a throwaway stream
    warmup = (np.arange(256, dtype=np.float32).reshape(1, -1), None, None)
    _, stream_id = _forecast_in_worker(None, warmup, prediction_length=32, future_covariate_lead=None)
    _close_in_worker(stream_id)
    print(f"Streaming worker ready on {_streamer._device}.", flush=True)


def _forecast_in_worker(
    stream_id: str | None, series: Series, prediction_length: int, future_covariate_lead: int | None
) -> tuple[np.ndarray, str]:
    _evict_streams()
    target, past_covariates, future_covariates = series
    length = target.shape[-1]
    state, seen = _streams[stream_id][:2] if stream_id in _streams else (None, 0)
    if state is not None and length >= seen:
        # only the observations beyond the context seen so far; future covariates are aligned with the target
        new = tuple(x[:, seen:] if x is not None else None for x in series)
        kwargs = {}
    else:
        # recover the stream from its full context, under a new id; the lead only applies when a stream is started,
        # padding and differencing follow the defaults of batch forecasts
        _streams.pop(stream_id, None)
        stream_id, state, new = str(uuid.uuid4()), None, series
        kwargs = {"future_covariate_leads": future_covariate_lead}
    forecasts, (state,) = _streamer.forecast_stream([_to_timeseries(new)], prediction_length, [state], **kwargs)
    _streams[stream_id] = (state, length, time.monotonic())
    _streams.move_to_end(stream_id)
    _evict_streams()
    return forecasts[0].cpu().numpy(), stream_id


def _append_in_worker(stream_id: str, new: Series, prediction_length: int) -> tuple[np.ndarray, int]:
    _evict_streams()
    if stream_id not in _streams:
        raise StreamNotFoundError(f"No stream with id {stream_id!r}.")
    state, seen, _ = _streams[stream_id]
    forecasts, (state,) = _streamer.forecast_stream([_to_timeseries(new)], prediction_length, [state])
    seen += new[0].shape[-1]
    _streams[stream_id] = (state, seen, time.monotonic())
    _streams.move_to_end(stream_id)
    return forecasts[0].cpu().numpy(), seen


def _close_in_worker(stream_id: str) -> bool:
    return _streams.pop(stream_id, None) is not None


def _evict_streams():
    """Drop streams unused for longer than the TTL, and the least recently used ones beyond the maximum."""
    now = time.monotonic()
    while _streams:
        _, (*_, last_used) = next(iter(_streams.items()))
        if now - last_used <= _stream_ttl and len(_streams) <= _max_streams:
            break
        _streams.popitem(last=False)


def _to_series(ts: TimeseriesType) -> Series:
    def to_numpy(x):
        return x.numpy() if x is not None else None

    return to_numpy(ts.target), to_numpy(ts.past_covariates), to_numpy(ts.future_covariates)


def _to_timeseries(series: Series) -> TimeseriesType:
    def to_tensor(x):
        return torch.from_numpy(x) if x is not None else None

    return TimeseriesType(*(to_tensor(x) for x in series))


def _noop():
    pass
