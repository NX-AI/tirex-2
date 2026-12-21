# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""Streaming forecasts, available with TiRex-2 PRO.

The streamer of TiRex-2 PRO (``tirex2.pro.TiRex2Streamer``) carries a recurrent state from call to call, so that only
the new observations run through the model. A client sends the full context of its stream with every request, together
with the stream id the server handed out. The server keeps, per stream id, the state and the length of the context it
has seen, and feeds the model only the context beyond that length. A stream the server does not know (no id, or
expired, evicted or lost with a restart) is recovered from the context under a new id, so the context is the source of
truth and the state only a cache.

Scenarios forecast a known stream for several futures of its known covariates without changing its state; the
client then sends the chosen future with its next update.

Stream ids are UUIDs created by the server. A single streaming worker process holds the streamer and the state of every
stream; running all streams in one process keeps the updates of each stream in order.
"""

import asyncio
import logging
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
from app.utils import cpu_quota, exit_with_parent, setup_logging
from tirex2 import TimeseriesType, load_model

log = logging.getLogger(__name__)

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
        log.warning(f"Streaming disabled, TiRex-2 PRO is not available: {e}")
        return None
    return TiRex2Streamer


class StreamPool:
    """Forecasts streams in a single worker process that keeps the state of every stream."""

    def __init__(self, settings: Settings, executor: Executor | None = None):
        self.executor = executor or _start_worker(settings)
        self.max_scenarios = settings.max_scenarios
        self.scenario_chunk = settings.scenario_chunk

    async def forecast(
        self,
        stream_id: str | None,
        ts: TimeseriesType,
        prediction_length: int,
        recut: bool | None = None,
    ) -> tuple[np.ndarray, str]:
        """Forecast ``[targets, quantiles, prediction_length]`` after the full context ``ts`` of a stream.

        Returns the forecast and the id of the stream, to send with the next request. For a known ``stream_id``, only
        the context beyond the length seen so far runs through the model. Without a ``stream_id``, for an unknown one,
        or for a context shorter than the one seen, the stream is (re)started from ``ts`` under a new id; ``recut``
        only applies then. Future covariates cover the context plus at least ``prediction_length`` steps. An update
        the streamer rejects (``ValueError``) ends the stream: the server drops its state.
        """
        return await self._run(_forecast_in_worker, stream_id, _to_series(ts), prediction_length, recut)

    async def append(self, stream_id: str, new: TimeseriesType, prediction_length: int) -> tuple[np.ndarray, int]:
        """Forecast after feeding only the new observations ``new`` of a known stream.

        Returns the forecast and the context length of the stream including ``new``.

        Unlike ``forecast``, the server cannot recover a stream it does not know, as it never sees the full context:
        an unknown ``stream_id`` raises ``StreamNotFoundError``. Future covariates of ``new`` start at its first step.
        A rejected update ends the stream, as in ``forecast``.
        """
        return await self._run(_append_in_worker, stream_id, _to_series(new), prediction_length)

    async def scenarios(
        self,
        stream_id: str,
        future_covariates: list[np.ndarray],
        prediction_length: int,
    ) -> tuple[list[np.ndarray], int]:
        """Forecasts of a known stream for several futures of its known covariates; the stream is not changed.

        Each scenario is ``[future covariates, >= prediction_length]``, from the step after the latest observation on. Returns one
        forecast ``[targets, quantiles, prediction_length]`` per scenario, in order, and the context length of the
        stream they are based on. The scenarios run in chunks of ``scenario_chunk``, so that other streams are served
        in between; all chunks use the state of the stream when the request started, even if it is updated meanwhile.
        """
        if prediction_length < 1:
            raise ValueError(f"prediction_length must be >= 1, got {prediction_length}.")
        if not 1 <= len(future_covariates) <= self.max_scenarios:
            raise ValueError(f"Expected 1 to {self.max_scenarios} scenarios, got {len(future_covariates)}.")
        request_id, forecasts = str(uuid.uuid4()), []
        try:
            for start in range(0, len(future_covariates), self.scenario_chunk):
                chunk = future_covariates[start : start + self.scenario_chunk]
                chunk_forecasts, seen = await self._run(
                    _scenarios_in_worker, request_id, stream_id, chunk, prediction_length
                )
                forecasts.extend(chunk_forecasts)
        finally:
            await self._run(_release_in_worker, request_id)
        return forecasts, seen

    async def close(self, stream_id: str) -> None:
        """Drop the state of a stream."""
        if not await self.end(stream_id):
            raise StreamNotFoundError(f"No stream with id {stream_id!r}.")

    async def end(self, stream_id: str | None) -> bool:
        """Drop the state of a stream if there is one, e.g. after a rejected update; return whether there was."""
        return await self._run(_close_in_worker, stream_id)

    async def _run(self, fn, *args):
        try:
            return await asyncio.wrap_future(self.executor.submit(fn, *args))
        except BrokenProcessPool:
            log.error("The streaming worker died, shutting down the server.")
            os._exit(1)


def _start_worker(settings: Settings) -> ProcessPoolExecutor:
    log.info("Starting the streaming worker and warming up...")
    name = (
        f"{mp.current_process().name} streaming worker"  # one per server process, e.g. "gRPC Server streaming worker"
    )
    executor = ProcessPoolExecutor(
        1, mp_context=mp.get_context("spawn"), initializer=_init_logged_worker, initargs=(name, settings)
    )
    executor.submit(_noop).result()
    return executor


_streamer = None
# stream id -> (state, context length seen, last used), least recently used first
_streams: "OrderedDict[str, tuple[object, int, float]]" = OrderedDict()
# scenario request id -> (state, context length) of its stream when the request started
_scenario_states: dict[str, tuple[object, int]] = {}
_stream_ttl: float = 3600.0
_max_streams: int = 10000


def _init_logged_worker(name: str, settings: Settings):
    setup_logging(name)
    _init_worker(settings)


def _init_worker(settings: Settings):
    global _streamer, _stream_ttl, _max_streams
    exit_with_parent()
    _stream_ttl = settings.stream_ttl_s
    _max_streams = settings.max_streams
    if settings.model_device == "cpu":
        cpus = min(torch.get_num_threads(), cpu_quota() or torch.get_num_threads())
        threads = min(settings.stream_threads, cpus) if settings.stream_threads else cpus // settings.model_workers
        torch.set_num_threads(max(1, threads))

    streamer_cls = import_streamer()
    if streamer_cls is None:
        raise RuntimeError(PRO_REQUIRED_MESSAGE)
    model = load_model(settings.model_path, device=settings.model_device)
    _streamer = streamer_cls(model, recut_patches=settings.stream_recut_patches)

    # warm up on a throwaway stream
    warmup = (np.arange(256, dtype=np.float32).reshape(1, -1), None, None)
    _, stream_id = _forecast_in_worker(None, warmup, prediction_length=32, recut=None)
    _close_in_worker(stream_id)
    log.info(f"Streaming worker ready on {_streamer._device}.")


def _forecast_in_worker(
    stream_id: str | None,
    series: Series,
    prediction_length: int,
    recut: bool | None,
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
        # recover the stream from its full context, under a new id; recut only applies when a stream is started,
        # padding and differencing follow the defaults of batch forecasts
        _streams.pop(stream_id, None)
        stream_id, state, new = str(uuid.uuid4()), None, series
        kwargs = {"recut": recut}
    forecasts, state = _update(stream_id, state, new, prediction_length, **kwargs)
    _streams[stream_id] = (state, length, time.monotonic())
    _streams.move_to_end(stream_id)
    _evict_streams()
    return forecasts[0].cpu().numpy(), stream_id


def _append_in_worker(stream_id: str, new: Series, prediction_length: int) -> tuple[np.ndarray, int]:
    _evict_streams()
    if stream_id not in _streams:
        raise StreamNotFoundError(f"No stream with id {stream_id!r}.")
    state, seen, _ = _streams[stream_id]
    forecasts, state = _update(stream_id, state, new, prediction_length)
    seen += new[0].shape[-1]
    _streams[stream_id] = (state, seen, time.monotonic())
    _streams.move_to_end(stream_id)
    return forecasts[0].cpu().numpy(), seen


def _update(stream_id: str, state, new: Series, prediction_length: int, **kwargs) -> tuple[list, object]:
    """Feed ``new`` to the stream; if the update is rejected, the stream ends (its state is dropped)."""
    try:
        if prediction_length < 1:
            raise ValueError(f"prediction_length must be >= 1, got {prediction_length}.")
        forecasts, (state,) = _streamer.forecast_stream([_to_timeseries(new)], prediction_length, [state], **kwargs)
    except ValueError as e:
        if _streams.pop(stream_id, None) is None:
            raise
        raise ValueError(f"{e} The stream {stream_id} has ended.") from e
    return forecasts, state


def _scenarios_in_worker(
    request_id: str, stream_id: str, future_covariates: list[np.ndarray], prediction_length: int
) -> tuple[list[np.ndarray], int]:
    """One chunk of the scenarios of request ``request_id``, on the state the stream had at its first chunk."""
    _evict_streams()
    if request_id not in _scenario_states:
        if stream_id not in _streams:
            raise StreamNotFoundError(f"No stream with id {stream_id!r}.")
        _scenario_states[request_id] = _streams[stream_id][:2]
    state, seen = _scenario_states[request_id]
    scenarios = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in future_covariates]
    forecasts = _streamer.forecast_scenarios(state, scenarios, prediction_length)
    # the stream was used, but its state does not change
    if stream_id in _streams:
        _streams[stream_id] = (*_streams[stream_id][:2], time.monotonic())
        _streams.move_to_end(stream_id)
    return [f.cpu().numpy() for f in forecasts], seen


def _release_in_worker(request_id: str) -> None:
    _scenario_states.pop(request_id, None)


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
