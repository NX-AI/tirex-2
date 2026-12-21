# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""Example clients of the streaming APIs (TiRex-2 PRO): HTTP and gRPC.

Start the TiRex-2 PRO container with both APIs:

    docker run -e GRPC_ENABLED=1 -p 8000:8000 -p 50051:50051 tirex2-pro-cpu

then run this demo from the inference directory, or copy the classes into your code:

    pip install numpy requests          # enough for HTTP
    pip install grpcio protobuf         # for gRPC, which also needs the generated code in app/proto
    python scripts/streaming_client.py --protocol grpc --address localhost:50051

``create_client`` picks the client by protocol; all clients share the interface of ``BaseTiRexClient``:

    with create_client("grpc", prediction_length=24) as client:
        forecast = client.update(history)
        for value in new_values:
            forecast = client.update([value])

With future-known covariates, ``scenarios`` forecasts the stream for several futures of them without changing it.
"""

from __future__ import annotations  # type hints such as pb.Tensor are not evaluated, so HTTP works without gRPC

import argparse
import logging
import queue
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Self, get_args

import numpy as np
import requests
from numpy.typing import ArrayLike, NDArray

# for app.proto, the generated gRPC code: next to this file, or in the inference directory above scripts/
_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here if (_here / "app" / "proto").is_dir() else _here.parent))

try:  # only the gRPC client needs grpcio, protobuf and the generated code in app/proto
    import grpc
    from app.proto import tirex_streaming_pb2 as pb, tirex_streaming_pb2_grpc as pb_grpc
except Exception as e:  # also e.g. a protobuf too old for the generated code: HTTP still works
    grpc = pb = pb_grpc = None
    _grpc_unavailable = e

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float32]
StreamProtocol = Literal["http", "grpc"]
Output = Literal["mean", "quantiles"]

HTTP_TIMEOUT_S = 60
GRPC_CLOSE_TIMEOUT_S = 5.0  # how long close waits for the server to end the call


class TiRexClientError(Exception):
    """The server could not be reached or rejected a request."""


@dataclass(frozen=True, slots=True)
class Observations:
    """Observations of one stream, each array as [variates, steps]."""

    target: FloatArray
    past_covariates: FloatArray | None = None
    future_covariates: FloatArray | None = None

    @classmethod
    def from_values(
        cls, target: ArrayLike, past_covariates: ArrayLike | None, future_covariates: ArrayLike | None
    ) -> Self:
        return cls(
            target=_as_2d(target),
            past_covariates=None if past_covariates is None else _as_2d(past_covariates),
            future_covariates=None if future_covariates is None else _as_2d(future_covariates),
        )

    def extended_by(self, new: "Observations") -> "Observations":
        """These observations followed by ``new``, whose future covariates replace those sent ahead before."""
        steps = self.target.shape[1]
        return Observations(
            target=np.concatenate([self.target, new.target], axis=1),
            past_covariates=_concatenate(self.past_covariates, new.past_covariates, steps),
            future_covariates=_concatenate(self.future_covariates, new.future_covariates, steps),
        )


class BaseTiRexClient(ABC):
    """One forecast stream. Use it as a context manager, or call ``close`` when done; do not use it afterwards.

    Args:
        address: Address of the server; defaults to the local server.
        prediction_length: Number of steps to forecast, unless ``update`` is given another one.
        output: ``"mean"`` for forecasts [targets, prediction_length] (the median), ``"quantiles"`` for
            [targets, 9 quantiles, prediction_length] (the quantile levels 0.1, 0.2, ..., 0.9).
        recut: ``True`` to forecast after any number of new steps. ``False`` for streams that only ever send whole
            patches of 32 steps, which is cheaper for streams without future covariates; fixed for the stream.
    """

    default_address: ClassVar[str]

    def __init__(
        self,
        address: str | None = None,
        *,
        prediction_length: int = 32,
        output: Output = "mean",
        recut: bool = True,
    ) -> None:
        self.address = address or self.default_address
        self.prediction_length = prediction_length
        self.output: Output = output
        self.recut = recut
        self.stream_id: str | None = None  # set by the server with the first update
        self._ended = False  # the server rejected an update and dropped the stream

    def update(
        self,
        target: ArrayLike,
        past_covariates: ArrayLike | None = None,
        future_covariates: ArrayLike | None = None,
        *,
        prediction_length: int | None = None,
    ) -> FloatArray:
        """Send new observations and return the forecast after them.

        The first update sends the history the stream starts from, every later one only the observations that arrived
        since. Arrays are [variates, steps], or [steps] for a single variate.

        Args:
            target: Target values of the new steps.
            past_covariates: Past covariates of the new steps.
            future_covariates: Future covariates from the first new step on, covering the new steps and at least
                ``prediction_length`` steps after them.
            prediction_length: Number of steps to forecast, for this update only.

        Raises:
            TiRexClientError: The server could not be reached or rejected the update. A rejected update ends the
                stream on the server; every later call raises too, so create a new client.
        """
        self._check_not_ended()
        observations = Observations.from_values(target, past_covariates, future_covariates)
        return self._send(observations, self.prediction_length if prediction_length is None else prediction_length)

    def scenarios(
        self, future_covariates: Sequence[ArrayLike], *, prediction_length: int | None = None
    ) -> list[FloatArray]:
        """Forecast the stream for several futures of its known covariates, without changing the stream.

        Use it to compare, e.g., control plans before committing to one: send the chosen plan as the future
        covariates of the next ``update``.

        Args:
            future_covariates: One array [future covariates, steps >= prediction_length] per scenario, from the step
                after the latest observation on.
            prediction_length: Number of steps to forecast, for this request only.

        Returns:
            One forecast per scenario, in order, shaped like those of ``update``.

        Raises:
            TiRexClientError: No update was sent yet, or the server could not be reached or rejected the request.
        """
        self._check_not_ended()
        if self.stream_id is None:
            raise TiRexClientError("Start the stream with update before asking for scenarios.")
        scenarios = [_as_2d(values) for values in future_covariates]
        return self._scenarios(scenarios, self.prediction_length if prediction_length is None else prediction_length)

    def _check_not_ended(self) -> None:
        if self._ended:
            raise TiRexClientError("The server rejected an update and ended the stream; create a new client.")

    @abstractmethod
    def _send(self, observations: Observations, prediction_length: int) -> FloatArray:
        """Send the new observations, set ``stream_id`` and return the forecast."""

    @abstractmethod
    def _scenarios(self, future_covariates: list[FloatArray], prediction_length: int) -> list[FloatArray]:
        """Request the forecasts of the scenarios."""

    @abstractmethod
    def close(self) -> None:
        """End the stream, so that the server drops its state, and release the connection."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class HttpTiRexClient(BaseTiRexClient):
    """A stream over the HTTP API (POST /streaming/forecast/*, DELETE /streaming/{id}).

    The HTTP API takes the full context and the latest stream_id with every request; this client keeps both. A stream
    the server lost (expired, restarted) is started again from the context under a new stream_id. An update that did
    not reach the server can be repeated; one the server rejected ends the stream. JSON cannot carry
    missing values (NaN); use gRPC for those.
    """

    default_address = "http://localhost:8000"

    def __init__(
        self,
        address: str | None = None,
        *,
        prediction_length: int = 32,
        output: Output = "mean",
        recut: bool = True,
    ) -> None:
        super().__init__(
            address,
            prediction_length=prediction_length,
            output=output,
            recut=recut,
        )
        self._url = f"{self.address.rstrip('/')}/streaming"
        self._session = requests.Session()
        self._context: Observations | None = None

    def _send(self, observations: Observations, prediction_length: int) -> FloatArray:
        context = observations if self._context is None else self._context.extended_by(observations)
        body = {
            "stream_id": self.stream_id,
            "target": context.target.tolist(),
            "past_covariates": _to_list(context.past_covariates),
            "future_covariates": _to_list(context.future_covariates),
            "prediction_length": prediction_length,
            "recut": self.recut,
        }
        result = self._post(f"{self._url}/forecast/{self.output}", body, rejection_ends_stream=True)
        self.stream_id = result["stream_id"]
        self._context = context  # only now, so that an update that did not reach the server can be repeated
        return np.asarray(result["forecast"], dtype=np.float32)

    def _scenarios(self, future_covariates: list[FloatArray], prediction_length: int) -> list[FloatArray]:
        body = {
            "future_covariates": [f.tolist() for f in future_covariates],
            "prediction_length": prediction_length,
        }
        result = self._post(f"{self._url}/{self.stream_id}/scenarios/{self.output}", body)
        return [np.asarray(f, dtype=np.float32) for f in result["forecasts"]]

    def _post(self, url: str, body: dict, rejection_ends_stream: bool = False) -> dict:
        try:
            response = self._session.post(url, json=body, timeout=HTTP_TIMEOUT_S)
        except requests.RequestException as e:
            raise TiRexClientError(f"HTTP request failed: {e}") from e
        if response.status_code == 422 and rejection_ends_stream:
            self._ended = True  # the server dropped the stream
        if not response.ok:
            raise TiRexClientError(f"HTTP {response.status_code}: {response.text}")
        return response.json()

    def close(self) -> None:
        if self.stream_id is not None:
            # if this fails, the server drops the stream once it expires
            with suppress(requests.RequestException):
                self._session.delete(f"{self._url}/{self.stream_id}", timeout=HTTP_TIMEOUT_S)
            self.stream_id = None
        self._session.close()


class GrpcTiRexClient(BaseTiRexClient):
    """A stream over the gRPC API: one bidirectional ``Stream`` call that carries only the new observations.

    The server drops the stream when the call ends, i.e. on ``close`` and also when it rejects an update; start a new
    client then.
    """

    default_address = "localhost:50051"

    def __init__(
        self,
        address: str | None = None,
        *,
        prediction_length: int = 32,
        output: Output = "mean",
        recut: bool = True,
    ) -> None:
        if grpc is None:
            log.debug("gRPC is not available", exc_info=_grpc_unavailable)
            raise ImportError("gRPC is not installed: pip install grpcio protobuf") from None
        super().__init__(
            address,
            prediction_length=prediction_length,
            output=output,
            recut=recut,
        )
        self._channel = grpc.insecure_channel(self.address)
        # the call takes its requests from this queue until it finds None, and answers each with one response
        self._requests: queue.Queue[pb.StreamRequest | None] = queue.Queue()
        self._stub = pb_grpc.TirexStreamingStub(self._channel)
        self._responses: Iterator[pb.StreamResponse] = self._stub.Stream(iter(self._requests.get, None))

    def _send(self, observations: Observations, prediction_length: int) -> FloatArray:
        request = pb.StreamRequest(
            observations=pb.Series(
                target=_to_tensor(observations.target),
                past_covariates=_to_tensor(observations.past_covariates),
                future_covariates=_to_tensor(observations.future_covariates),
            ),
            prediction_length=prediction_length,
            output=pb.OUTPUT_TYPE_MEAN if self.output == "mean" else pb.OUTPUT_TYPE_QUANTILES,
            recut=self.recut,  # the server reads it from the first request only
        )
        self._requests.put(request)
        try:
            response = next(self._responses)
        except grpc.RpcError as e:
            self._ended = True  # an error ends the call, and the server drops the stream
            raise TiRexClientError(f"gRPC {e.code().name}: {e.details()}") from e
        except StopIteration as e:
            self._ended = True
            raise TiRexClientError("The server ended the stream.") from e

        self.stream_id = response.stream_id
        return _from_tensor(response.forecast)

    def _scenarios(self, future_covariates: list[FloatArray], prediction_length: int) -> list[FloatArray]:
        request = pb.ScenariosRequest(
            stream_id=self.stream_id,
            future_covariates=[_to_tensor(f) for f in future_covariates],
            prediction_length=prediction_length,
            output=pb.OUTPUT_TYPE_MEAN if self.output == "mean" else pb.OUTPUT_TYPE_QUANTILES,
        )
        try:
            response = self._stub.Scenarios(request)
        except grpc.RpcError as e:
            raise TiRexClientError(f"gRPC {e.code().name}: {e.details()}") from e
        return [_from_tensor(f) for f in response.forecasts]

    def close(self) -> None:
        # End the call and wait until it has ended before closing the channel: a call that gRPC is still ending in
        # the background when Python exits can leave the interpreter hanging in gRPC's cleanup.
        ended = threading.Event()
        self._responses.add_done_callback(lambda _: ended.set())  # the response iterator is also the call
        self._requests.put(None)  # no more requests: the server ends the call
        if not ended.wait(GRPC_CLOSE_TIMEOUT_S):
            self._responses.cancel()
        self._channel.close()


_CLIENTS: dict[StreamProtocol, type[BaseTiRexClient]] = {"http": HttpTiRexClient, "grpc": GrpcTiRexClient}


def create_client(
    protocol: StreamProtocol,
    address: str | None = None,
    *,
    prediction_length: int = 32,
    output: Output = "mean",
    recut: bool = True,
) -> BaseTiRexClient:
    """Create the client for ``protocol``; see ``BaseTiRexClient`` for the other arguments."""
    if protocol not in _CLIENTS:
        raise ValueError(f"protocol must be one of {list(_CLIENTS)}, got {protocol!r}.")
    return _CLIENTS[protocol](
        address,
        prediction_length=prediction_length,
        output=output,
        recut=recut,
    )


def _as_2d(values: ArrayLike) -> FloatArray:
    """values as [variates, steps]; 1D values are a single variate."""
    array = np.asarray(values, dtype=np.float32)
    return array[None, :] if array.ndim == 1 else array


def _concatenate(old: FloatArray | None, new: FloatArray | None, steps: int) -> FloatArray | None:
    """The first ``steps`` steps of ``old`` followed by ``new``."""
    if old is None and new is None:
        return None
    if old is None or new is None:
        raise ValueError("Covariates must be sent with every update of a stream or with none.")
    return np.concatenate([old[:, :steps], new], axis=1)


def _to_list(array: FloatArray | None) -> list[list[float]] | None:
    return None if array is None else array.tolist()


def _to_tensor(array: FloatArray | None) -> pb.Tensor | None:
    return None if array is None else pb.Tensor(shape=array.shape, values=array.ravel().tolist())


def _from_tensor(tensor: pb.Tensor) -> FloatArray:
    return np.asarray(tensor.values, dtype=np.float32).reshape(tuple(tensor.shape))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=get_args(StreamProtocol), default="http")
    parser.add_argument("--address", help="default: the local server, http://localhost:8000 or localhost:50051")
    args = parser.parse_args()

    t = np.arange(400)
    series = 10 * np.sin(2 * np.pi * t / 24) + 0.05 * t

    with create_client(args.protocol, args.address, prediction_length=6) as client:
        forecast = client.update(series[:300])  # the history the stream starts from
        for value in series[300:]:  # then one new observation at a time
            forecast = client.update([value])
        print(f"{args.protocol} stream {client.stream_id}: {np.round(forecast[0], 2)}")


if __name__ == "__main__":
    main()
