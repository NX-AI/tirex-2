# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""Example clients of the streaming APIs (TiRex-2 PRO): HTTP and gRPC.

Start the TiRex-2 PRO container with both APIs:

    docker run -e GRPC_ENABLED=1 -p 8000:8000 -p 50051:50051 tirex2-pro-cpu

then run this demo from the inference directory, or copy the classes into your code:

    pip install numpy requests grpcio
    python scripts/streaming_client.py --http http://localhost:8000 --grpc localhost:50051

Both clients have the same interface: the first ``update`` sends the history the stream starts from, every later one
only the observations that arrived since; each returns the forecast, [variates, prediction_length] (mean) or
[variates, 9 quantiles, prediction_length].
"""

import argparse
import queue
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for app.proto, the generated gRPC code


def as_2d(values) -> np.ndarray:
    """values as [variates, steps]; 1D values are a single variate."""
    array = np.asarray(values, dtype=np.float32)
    return array[None, :] if array.ndim == 1 else array


class HttpStream:
    """A stream over the HTTP API (POST /streaming/forecast/*, DELETE /streaming/{id}).

    The HTTP API takes the full context and the stream_id of the previous response with every request; this class
    keeps both, so ``update`` takes only the new observations. A stream the server lost (expired, restarted) is
    started again from the context under a new stream_id.
    """

    def __init__(self, url="http://localhost:8000", prediction_length=32, quantiles=False, future_covariate_lead=None):
        self.url = url.rstrip("/")
        self.prediction_length = prediction_length
        self.output = "quantiles" if quantiles else "mean"
        self.future_covariate_lead = future_covariate_lead
        self.stream_id = None
        self.target = self.past = self.future = None

    def update(self, target, past_covariates=None, future_covariates=None) -> np.ndarray:
        """target and past covariates over the new steps; future covariates from the first new step on, covering the
        new steps and the lead."""
        target, past, future = (None if x is None else as_2d(x) for x in (target, past_covariates, future_covariates))
        if self.target is None:
            self.target, self.past, self.future = target, past, future
        else:
            seen = self.target.shape[1]
            self.target = np.concatenate([self.target, target], axis=1)
            if past is not None:
                self.past = np.concatenate([self.past, past], axis=1)
            if future is not None:  # the future covariates of an update replace those sent ahead before
                self.future = np.concatenate([self.future[:, :seen], future], axis=1)

        body = {
            "stream_id": self.stream_id,
            "target": self.target.tolist(),
            "past_covariates": None if self.past is None else self.past.tolist(),
            "future_covariates": None if self.future is None else self.future.tolist(),
            "prediction_length": self.prediction_length,
            "future_covariate_lead": self.future_covariate_lead,
        }
        response = requests.post(f"{self.url}/streaming/forecast/{self.output}", json=body, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        self.stream_id = response.json()["stream_id"]
        return np.asarray(response.json()["forecast"], dtype=np.float32)

    def close(self):
        """Drop the state of the stream on the server."""
        if self.stream_id is not None:
            requests.delete(f"{self.url}/streaming/{self.stream_id}", timeout=60)
            self.stream_id = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class GrpcStream:
    """A stream over the gRPC API: one bidirectional ``Stream`` call, sending only the new observations.

    The server drops the state of the stream when the call ends, i.e. on ``close``. Missing values (NaN) are fine
    over gRPC, unlike over JSON.
    """

    def __init__(self, target="localhost:50051", prediction_length=32, quantiles=False, future_covariate_lead=None):
        import grpc
        from app.proto import tirex_streaming_pb2 as pb, tirex_streaming_pb2_grpc as pb_grpc

        self.pb = pb
        self.channel = grpc.insecure_channel(target)
        self.prediction_length = prediction_length
        self.output = pb.OUTPUT_TYPE_QUANTILES if quantiles else pb.OUTPUT_TYPE_MEAN
        self.future_covariate_lead = future_covariate_lead
        self.stream_id = None
        # the call takes its requests from this queue and answers each with one response
        self.requests = queue.Queue()
        self.responses = pb_grpc.TirexStreamingStub(self.channel).Stream(iter(self.requests.get, None))

    def tensor(self, values):
        array = as_2d(values)
        return self.pb.Tensor(shape=array.shape, values=array.ravel().tolist())

    def update(self, target, past_covariates=None, future_covariates=None) -> np.ndarray:
        """target and past covariates over the new steps; future covariates from the first new step on, covering the
        new steps and the lead."""
        request = self.pb.StreamRequest(prediction_length=self.prediction_length, output=self.output)
        request.observations.target.CopyFrom(self.tensor(target))
        if past_covariates is not None:
            request.observations.past_covariates.CopyFrom(self.tensor(past_covariates))
        if future_covariates is not None:
            request.observations.future_covariates.CopyFrom(self.tensor(future_covariates))
        if self.stream_id is None and self.future_covariate_lead is not None:
            request.future_covariate_lead = self.future_covariate_lead

        self.requests.put(request)
        response = next(self.responses)  # raises grpc.RpcError, e.g. INVALID_ARGUMENT, if the server rejects it
        self.stream_id = response.stream_id
        return np.asarray(response.forecast.values, dtype=np.float32).reshape(tuple(response.forecast.shape))

    def close(self):
        """End the call; the server drops the state of the stream."""
        self.requests.put(None)
        self.channel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--http", default="http://localhost:8000", help="URL of the HTTP API")
    parser.add_argument("--grpc", default="localhost:50051", help="host:port of the gRPC API; '' to skip")
    args = parser.parse_args()

    t = np.arange(400)
    series = (10 * np.sin(2 * np.pi * t / 24) + 0.05 * t).astype(np.float32)
    streams = {"HTTP": HttpStream(args.http, prediction_length=6)}
    if args.grpc:
        streams["gRPC"] = GrpcStream(args.grpc, prediction_length=6)

    for name, stream in streams.items():
        with stream:
            forecast = stream.update(series[:300])  # the history the stream starts from
            for value in series[300:]:  # then one new observation at a time
                forecast = stream.update([value])
            print(f"{name:4} stream {stream.stream_id}: {np.round(forecast[0], 2)}")


if __name__ == "__main__":
    main()
