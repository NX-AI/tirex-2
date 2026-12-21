# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

import asyncio
import inspect
import logging
import multiprocessing as mp
import os
import threading
import time
from collections import deque
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import numpy as np
import torch

from app.config import Settings
from app.utils import cpu_quota, exit_with_parent, setup_logging
from tirex2 import ForecastModel, TimeseriesType, load_model

log = logging.getLogger(__name__)

Series = tuple[np.ndarray, np.ndarray | None, np.ndarray | None]


class QueueFullError(Exception):
    pass


@dataclass
class Request:
    series: list[Series]
    prediction_length: int
    result: Future = field(default_factory=Future)
    queued_at: float = field(default_factory=time.monotonic)


class ModelPool:
    def __init__(self, settings: Settings, executor: Executor | None = None):
        self.max_queue_wait = settings.max_queue_wait_s
        self.max_worker_batch_size = settings.max_worker_batch_size
        self.max_request_batch_size = settings.max_request_batch_size
        self.executor = executor or _start_workers(settings)

        self.requests: deque[Request] = deque()
        self.requests_changed = threading.Condition()
        for _ in range(settings.model_workers):
            threading.Thread(target=self._batch_loop, daemon=True).start()

    async def predict(self, contexts: list[TimeseriesType], prediction_length: int) -> list[np.ndarray]:
        if prediction_length < 1:
            raise ValueError(f"prediction_length must be >= 1, got {prediction_length}.")
        if len(contexts) > self.max_request_batch_size:
            raise ValueError(
                f"A request can contain at most {self.max_request_batch_size} series, got {len(contexts)}."
            )
        series = [_to_series(c) for c in contexts]
        for s in series:
            _check_covariate_lengths(s, prediction_length)
        request = Request(series, prediction_length)
        with self.requests_changed:
            if self.requests and time.monotonic() - self.requests[0].queued_at > self.max_queue_wait:
                raise QueueFullError("The server is overloaded, try again later.")
            self.requests.append(request)
            self.requests_changed.notify()
        return await asyncio.wrap_future(request.result)

    def _batch_loop(self):
        while True:
            self._forecast(self._take_batch())

    def _take_batch(self) -> list[Request]:
        batch, size = [], 0
        with self.requests_changed:
            while not batch:
                while not self.requests:
                    self.requests_changed.wait()
                while self.requests and (
                    not batch or size + len(self.requests[0].series) <= self.max_worker_batch_size
                ):
                    request = self.requests.popleft()
                    if not request.result.set_running_or_notify_cancel():
                        continue
                    if time.monotonic() - request.queued_at > self.max_queue_wait:
                        request.result.set_exception(QueueFullError("The server is overloaded, try again later."))
                        continue
                    batch.append(request)
                    size += len(request.series)
        return batch

    def _forecast(self, requests: list[Request]):
        prediction_length = max(request.prediction_length for request in requests)
        series = [
            _pad_future_covariates(s, request.prediction_length, prediction_length)
            for request in requests
            for s in request.series
        ]
        try:
            forecasts = self.executor.submit(_forecast_in_worker, series, prediction_length).result()
        except BrokenProcessPool:
            log.error("A model worker died, shutting down the server.")
            os._exit(1)
        except Exception as e:
            if len(requests) == 1:
                requests[0].result.set_exception(e)
            else:
                for request in requests:
                    self._forecast([request])
            return

        start = 0
        for request in requests:
            end = start + len(request.series)
            request.result.set_result([f[..., : request.prediction_length] for f in forecasts[start:end]])
            start = end


def _pad_future_covariates(series: Series, prediction_length: int, padded_length: int) -> Series:
    target, past_covariates, future_covariates = series
    length = target.shape[-1] + prediction_length
    if future_covariates is None or future_covariates.shape[-1] < length:
        return series
    padding = np.full((future_covariates.shape[0], padded_length - prediction_length), np.nan, np.float32)
    return target, past_covariates, np.concatenate([future_covariates[..., :length], padding], axis=-1)


def _check_covariate_lengths(series: Series, prediction_length: int):
    """The model's own checks, done before queueing: an invalid request would fail its whole batch, whose requests
    then run one by one and can make the requests behind them wait too long."""
    target, past_covariates, future_covariates = series
    if past_covariates is not None and past_covariates.shape[-1] != target.shape[-1]:
        raise ValueError(
            "Past covariates and targets have to have the same length "
            f"(expected {target.shape[-1]}, got {past_covariates.shape[-1]})."
        )
    if future_covariates is not None and future_covariates.shape[-1] < target.shape[-1] + prediction_length:
        raise ValueError(
            "Future known covariates must be at least as long as the target + the prediction length "
            f"(expected at least {target.shape[-1] + prediction_length}, got {future_covariates.shape[-1]})."
        )


def _to_series(ts: TimeseriesType) -> Series:
    def to_numpy(x):
        return x.numpy() if x is not None else None

    return to_numpy(ts.target), to_numpy(ts.past_covariates), to_numpy(ts.future_covariates)


def _to_timeseries(series: Series) -> TimeseriesType:
    def to_tensor(x):
        return torch.from_numpy(x) if x is not None else None

    return TimeseriesType(*(to_tensor(x) for x in series))


def _start_workers(settings: Settings) -> ProcessPoolExecutor:
    num_workers = settings.model_workers
    log.info(f"Starting {num_workers} model workers and warming up...")
    ctx = mp.get_context("spawn")
    worker_indices = ctx.Queue()
    for index in range(num_workers):
        worker_indices.put(index)
    executor = ProcessPoolExecutor(
        num_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(settings, worker_indices, ctx.Barrier(num_workers)),
    )
    for started in [executor.submit(_noop) for _ in range(num_workers)]:
        started.result()
    return executor


_model: ForecastModel | None = None
_max_worker_batch_size: int | None = None


def _init_worker(settings: Settings, worker_indices, all_ready):
    global _model, _max_worker_batch_size
    exit_with_parent()
    _max_worker_batch_size = settings.max_worker_batch_size
    index = worker_indices.get()
    setup_logging(f"model worker {index}")
    if settings.model_device == "cpu":
        cpus = min(torch.get_num_threads(), cpu_quota() or torch.get_num_threads())
        threads = min(settings.model_threads, cpus) if settings.model_threads else cpus // settings.model_workers
        torch.set_num_threads(max(1, threads))
    elif settings.model_device == "cuda":
        # Not "cuda:<index>": tirex2 only uses its Triton kernels for the device "cuda".
        torch.cuda.set_device(index % torch.cuda.device_count())

    kwargs = {}
    if "cuda_graphs" in inspect.signature(load_model).parameters:
        kwargs["cuda_graphs"] = False
    _model = load_model(settings.model_path, device=settings.model_device, **kwargs)
    warmup_series = (np.arange(2048, dtype=np.float32).reshape(1, -1), None, None)
    for batch_size in _warmup_batch_sizes(settings.max_worker_batch_size):
        _forecast_in_worker([warmup_series] * batch_size, prediction_length=32)
    log.info(f"Worker {index} ready on {next(_model.parameters()).device}.")
    all_ready.wait()


def _forecast_in_worker(series: list[Series], prediction_length: int) -> list[np.ndarray]:
    contexts = [_to_timeseries(s) for s in series]
    return _model.forecast(
        contexts,
        prediction_length=prediction_length,
        output_type="numpy",
        batch_size=min(len(contexts), _max_worker_batch_size),
    )


def _warmup_batch_sizes(max_batch_size: int) -> list[int]:
    """1, 2, 3 and the powers of 2 up to max_batch_size, and max_batch_size: 1, 2, 3, 4, 8, 16, 32, 64 for 64."""
    powers = [2**i for i in range(1, max_batch_size.bit_length())]
    return sorted(size for size in {1, 2, 3, *powers, max_batch_size} if size <= max_batch_size)


def _noop():
    pass
