# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""gRPC streaming API (TiRex-2 PRO), the gRPC counterpart of the HTTP /streaming endpoints.

See app/proto/tirex_streaming.proto for the contract. The server runs in its own process with its own streaming
worker, so stream ids of the gRPC API and the HTTP API are not shared.
"""

import asyncio
import logging
import signal
import time

import grpc
import numpy as np
import torch
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from app.config import Settings
from app.proto import tirex_streaming_pb2 as pb, tirex_streaming_pb2_grpc as pb_grpc
from app.streaming import (
    StreamingUnavailableError,
    StreamNotFoundError,
    StreamPool,
    import_streamer,
)
from app.utils import INTERNAL_ERROR_MESSAGE
from tirex2 import TimeseriesType

log = logging.getLogger(__name__)

MEDIAN_QUANTILE_INDEX = 4
DEFAULT_PREDICTION_LENGTH = 32
SERVICE_NAME = pb.DESCRIPTOR.services_by_name["TirexStreaming"].full_name


def tensor_to_numpy(tensor: pb.Tensor, name: str, ndim: int) -> np.ndarray:
    shape = tuple(tensor.shape)
    if len(shape) != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {list(shape)}.")
    values = np.asarray(tensor.values, dtype=np.float32)
    if values.size != int(np.prod(shape)):
        raise ValueError(f"{name} has shape {list(shape)} but {values.size} values.")
    return values.reshape(shape)


def numpy_to_tensor(array: np.ndarray) -> pb.Tensor:
    return pb.Tensor(shape=array.shape, values=array.ravel().tolist())


def to_timeseries(series: pb.Series) -> TimeseriesType:
    if not series.HasField("target"):
        raise ValueError("target is required.")

    def optional(name: str):
        if not series.HasField(name):
            return None
        return torch.from_numpy(tensor_to_numpy(getattr(series, name), name, 2))

    return TimeseriesType(
        target=torch.from_numpy(tensor_to_numpy(series.target, "target", 2)),
        past_covariates=optional("past_covariates"),
        future_covariates=optional("future_covariates"),
    )


def to_output(forecast: np.ndarray, output: int) -> pb.Tensor:
    """forecast: [variate, quantile, timestep]; the mean output takes the median quantile per variate."""
    if output == pb.OUTPUT_TYPE_MEAN:
        forecast = forecast[:, MEDIAN_QUANTILE_INDEX, :]
    return numpy_to_tensor(np.ascontiguousarray(forecast))


def _optional(message, field: str):
    """The value of an optional field, or None if it is not set."""
    return getattr(message, field) if message.HasField(field) else None


def _status(exc: Exception) -> tuple[grpc.StatusCode, str]:
    if isinstance(exc, StreamingUnavailableError):
        return grpc.StatusCode.UNIMPLEMENTED, str(exc)
    if isinstance(exc, StreamNotFoundError):
        return grpc.StatusCode.NOT_FOUND, str(exc)
    if isinstance(exc, ValueError):
        return grpc.StatusCode.INVALID_ARGUMENT, str(exc)
    log.error("Internal error", exc_info=exc)  # not described to the client
    return grpc.StatusCode.INTERNAL, INTERNAL_ERROR_MESSAGE


class TirexStreamingServicer(pb_grpc.TirexStreamingServicer):
    def __init__(self, stream_pool: StreamPool | None):
        self.stream_pool = stream_pool
        self._closing: set[asyncio.Task] = set()

    def _pool(self) -> StreamPool:
        if self.stream_pool is None:
            raise StreamingUnavailableError()
        return self.stream_pool

    async def Stream(self, request_iterator, context: grpc.aio.ServicerContext):
        stream_id, updates, started = None, 0, time.monotonic()
        ending = "cancelled (connection lost or server stopping)"  # unless it ends otherwise below
        try:
            pool = self._pool()
            async for request in request_iterator:
                ts = to_timeseries(request.observations)
                prediction_length = request.prediction_length or DEFAULT_PREDICTION_LENGTH
                if stream_id is None:
                    forecast, stream_id = await pool.forecast(
                        None,
                        ts,
                        prediction_length,
                        _optional(request, "recut"),
                    )
                    seen = ts.target.shape[-1]
                    log.info(f"Stream {stream_id} opened by {context.peer()} with {seen} steps of history")
                else:
                    forecast, seen = await pool.append(stream_id, ts, prediction_length)
                    updates += 1
                yield pb.StreamResponse(
                    stream_id=stream_id, forecast=to_output(forecast, request.output), observations_seen=seen
                )
            ending = "ended by the client"
        except Exception as e:
            ending = f"rejected: {e}"
            await context.abort(*_status(e))
        finally:
            duration = time.monotonic() - started
            if stream_id is None:
                if ending.startswith("rejected"):
                    log.warning(f"Stream from {context.peer()} not started, {ending}")
            else:
                (log.warning if ending.startswith("rejected") else log.info)(
                    f"Stream {stream_id} closed after {updates} updates in {duration:.1f} s, {ending}"
                )
            # the state of the stream lives as long as the call; close it without blocking a cancelled call
            if stream_id is not None:
                task = asyncio.get_running_loop().create_task(self._close_quietly(stream_id))
                self._closing.add(task)
                task.add_done_callback(self._closing.discard)

    async def _close_quietly(self, stream_id: str):
        try:
            await self.stream_pool.close(stream_id)
        except StreamNotFoundError:
            pass

    async def Forecast(self, request: pb.ForecastRequest, context: grpc.aio.ServicerContext) -> pb.ForecastResponse:
        try:
            pool = self._pool()
            try:
                ts = to_timeseries(request.context)
            except ValueError:
                await pool.end(_optional(request, "stream_id"))  # a rejected update ends the stream
                raise
            requested = _optional(request, "stream_id")
            forecast, stream_id = await pool.forecast(
                requested,
                ts,
                request.prediction_length or DEFAULT_PREDICTION_LENGTH,
                _optional(request, "recut"),
            )
            if stream_id != requested:  # new, or the server no longer knew the requested one
                how = "started" if requested is None else f"started again from the context (unknown: {requested})"
                log.info(f"Stream {stream_id} {how} by {context.peer()} with Forecast")
        except Exception as e:
            log.warning(f"Forecast from {context.peer()} rejected: {e}")
            await context.abort(*_status(e))
        return pb.ForecastResponse(stream_id=stream_id, forecast=to_output(forecast, request.output))

    async def Scenarios(self, request: pb.ScenariosRequest, context: grpc.aio.ServicerContext) -> pb.ScenariosResponse:
        try:
            forecasts, seen = await self._pool().scenarios(
                request.stream_id,
                [tensor_to_numpy(t, "future_covariates", 2) for t in request.future_covariates],
                request.prediction_length or DEFAULT_PREDICTION_LENGTH,
            )
            log.info(f"Stream {request.stream_id}: {len(forecasts)} scenarios")
        except Exception as e:
            log.warning(f"Scenarios for stream {request.stream_id} rejected: {e}")
            await context.abort(*_status(e))
        return pb.ScenariosResponse(
            stream_id=request.stream_id,
            observations_seen=seen,
            forecasts=[to_output(forecast, request.output) for forecast in forecasts],
        )

    async def Close(self, request: pb.CloseRequest, context: grpc.aio.ServicerContext) -> pb.CloseResponse:
        try:
            await self._pool().close(request.stream_id)
            log.info(f"Stream {request.stream_id} closed with Close")
        except Exception as e:
            await context.abort(*_status(e))
        return pb.CloseResponse()


async def serve(settings: Settings):
    # streaming needs TiRex-2 PRO; without it, every call answers with UNIMPLEMENTED
    stream_pool = StreamPool(settings) if import_streamer() is not None else None

    max_message = settings.grpc_max_message_mb * 1024 * 1024
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", max_message),
            ("grpc.max_send_message_length", max_message),
        ]
    )
    pb_grpc.add_TirexStreamingServicer_to_server(TirexStreamingServicer(stream_pool), server)

    health_servicer = health.aio.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    for service in ("", SERVICE_NAME):
        await health_servicer.set(service, health_pb2.HealthCheckResponse.SERVING)

    address = f"{settings.grpc_host}:{settings.grpc_port}"
    server.add_insecure_port(address)
    await server.start()
    log.info(f"gRPC server listening on {address}")

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.ensure_future(server.stop(grace=5)))
    try:
        await server.wait_for_termination()
    finally:
        # see app.main.shutdown_pools: stop the streaming worker before this process exits
        if stream_pool is not None:
            stream_pool.executor.shutdown(wait=True, cancel_futures=True)
