# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""The gRPC streaming API forecasts what the HTTP streaming API forecasts, on the real model (TiRex-2 PRO).

Starts the server with HTTP and gRPC, then feeds the same streams through both: HTTP with the full context every
request, gRPC Stream with only the new observations, gRPC Forecast with the full context.

    TEST_MODEL_PATH=../model-hf pytest tests/test_grpc_parity.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import requests

grpc = pytest.importorskip("grpc")
pytest.importorskip("tirex2.pro")

from app.proto import (
    tirex_streaming_pb2 as pb,  # noqa: E402
    tirex_streaming_pb2_grpc as pb_grpc,  # noqa: E402
)
from grpc_health.v1 import health_pb2, health_pb2_grpc  # noqa: E402

MODEL_PATH = os.getenv("TEST_MODEL_PATH")
HTTP_PORT, GRPC_PORT = 8013, 50063
TOLERANCE = dict(rtol=1e-5, atol=1e-5)

pytestmark = pytest.mark.skipif(not MODEL_PATH, reason="set TEST_MODEL_PATH to a TiRex-2 checkpoint")


@pytest.fixture(scope="module")
def server():
    env = os.environ | {
        "MODEL_PATH": str(Path(MODEL_PATH).resolve()),
        "HTTP_ENABLED": "1",
        "HTTP_HOST": "127.0.0.1",
        "HTTP_PORT": str(HTTP_PORT),
        "GRPC_ENABLED": "1",
        "GRPC_HOST": "127.0.0.1",
        "GRPC_PORT": str(GRPC_PORT),
        "MQTT_ENABLED": "0",
    }
    log = open("test-grpc-server.log", "w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-m", "app.main"], env=env, stdout=log, stderr=subprocess.STDOUT)
    channel = grpc.insecure_channel(f"127.0.0.1:{GRPC_PORT}")
    try:
        deadline = time.monotonic() + 180
        while True:
            assert process.poll() is None, "server exited, see test-grpc-server.log"
            assert time.monotonic() < deadline, "server not ready, see test-grpc-server.log"
            try:
                http_ok = requests.get(f"http://127.0.0.1:{HTTP_PORT}/health", timeout=1).status_code == 200
                grpc_ok = (
                    health_pb2_grpc.HealthStub(channel).Check(health_pb2.HealthCheckRequest(), timeout=1).status
                    == health_pb2.HealthCheckResponse.SERVING
                )
                if http_ok and grpc_ok:
                    break
            except (requests.RequestException, grpc.RpcError):
                pass
            time.sleep(1)
        yield f"http://127.0.0.1:{HTTP_PORT}", pb_grpc.TirexStreamingStub(channel)
    finally:
        channel.close()
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


def tensor(array) -> pb.Tensor:
    array = np.asarray(array, dtype=np.float32)
    return pb.Tensor(shape=array.shape, values=array.ravel().tolist())


def array(t: pb.Tensor) -> np.ndarray:
    return np.asarray(t.values, dtype=np.float32).reshape(tuple(t.shape))


def make_series(length: int, variates: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    return np.stack(
        [10 * np.sin(2 * np.pi * t / (24 + 7 * v)) + 0.05 * t + rng.normal(0, 0.5, length) for v in range(variates)]
    ).astype(np.float32)


def cut(x, start, stop):
    return None if x is None else x[:, start:stop]


def run_both(base_url, stub, target, past=None, future=None, lead=None, start=256, steps=(1, 31, 32, 5, 64, 1, 100)):
    """Feed one stream through HTTP (full context) and gRPC Stream (deltas) / Forecast (full context)."""
    lengths = [start] + list(start + np.cumsum(steps))
    horizon = lead or 48
    extra = lead or 0

    def http_body(length, stream_id):
        body = {"stream_id": stream_id, "target": target[:, :length].tolist(), "prediction_length": horizon}
        if past is not None:
            body["past_covariates"] = past[:, :length].tolist()
        if future is not None:
            body["future_covariates"] = future[:, : length + extra].tolist()
        if lead is not None and stream_id is None:
            body["future_covariate_lead"] = lead
        return body

    def series(lo, hi):
        s = pb.Series(target=tensor(target[:, lo:hi]))
        if past is not None:
            s.past_covariates.CopyFrom(tensor(past[:, lo:hi]))
        if future is not None:
            s.future_covariates.CopyFrom(tensor(future[:, lo : hi + extra]))
        return s

    http, http_id = [], None
    for length in lengths:
        r = requests.post(f"{base_url}/streaming/forecast/quantiles", json=http_body(length, http_id), timeout=120)
        assert r.status_code == 200, r.text
        http_id = r.json()["stream_id"]
        http.append(np.asarray(r.json()["forecast"], dtype=np.float32))
    requests.delete(f"{base_url}/streaming/{http_id}", timeout=30)

    def stream_requests():
        previous = 0
        for i, length in enumerate(lengths):
            request = pb.StreamRequest(observations=series(previous, length), prediction_length=horizon)
            if i == 0 and lead is not None:
                request.future_covariate_lead = lead
            previous = length
            yield request

    responses = list(stub.Stream(stream_requests()))
    assert [r.observations_seen for r in responses] == lengths
    bidi = [array(r.forecast) for r in responses]

    unary, unary_id = [], None
    for i, length in enumerate(lengths):
        request = pb.ForecastRequest(context=series(0, length), prediction_length=horizon)
        if unary_id is not None:
            request.stream_id = unary_id
        if i == 0 and lead is not None:
            request.future_covariate_lead = lead
        response = stub.Forecast(request)
        unary_id = response.stream_id
        unary.append(array(response.forecast))
    stub.Close(pb.CloseRequest(stream_id=unary_id))

    return http, bidi, unary


def assert_same(http, bidi, unary):
    assert len(http) == len(bidi) == len(unary)
    for h, b, u in zip(http, bidi, unary):
        assert h.shape == b.shape == u.shape
        np.testing.assert_allclose(b, h, **TOLERANCE)
        np.testing.assert_allclose(u, h, **TOLERANCE)


def test_univariate(server):
    assert_same(*run_both(*server, make_series(600)))


def test_multivariate_with_past_covariates(server):
    data = make_series(600, variates=4, seed=1)
    assert_same(*run_both(*server, data[:2], past=data[2:]))


def test_future_covariates_with_lead(server):
    lead = 24
    data = make_series(600 + lead, variates=2, seed=2)
    assert_same(*run_both(*server, data[:1, :600], future=data[1:], lead=lead))


def test_mean_output_is_the_median_quantile(server):
    _, stub = server
    target = make_series(300)
    (quantiles,) = stub.Stream(iter([pb.StreamRequest(observations=pb.Series(target=tensor(target)))]))
    (mean,) = stub.Stream(
        iter([pb.StreamRequest(observations=pb.Series(target=tensor(target)), output=pb.OUTPUT_TYPE_MEAN)])
    )
    np.testing.assert_allclose(array(mean.forecast), array(quantiles.forecast)[:, 4, :], **TOLERANCE)


def test_unknown_stream_in_unary_forecast_is_recovered(server):
    _, stub = server
    target = make_series(300)
    response = stub.Forecast(
        pb.ForecastRequest(stream_id="00000000-0000-0000-0000-000000000000", context=pb.Series(target=tensor(target)))
    )
    assert response.stream_id != "00000000-0000-0000-0000-000000000000"
    stub.Close(pb.CloseRequest(stream_id=response.stream_id))
