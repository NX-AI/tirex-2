# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""The gRPC streaming API on a real gRPC server in-process, over a fake streamer (see test_streaming.py)."""

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

grpc = pytest.importorskip("grpc")
streaming = pytest.importorskip("app.streaming")
grpc_server = pytest.importorskip("app.grpc_server")

from app.config import Settings  # noqa: E402
from app.proto import (
    tirex_streaming_pb2 as pb,  # noqa: E402
    tirex_streaming_pb2_grpc as pb_grpc,  # noqa: E402
)
from tests.test_streaming import NUM_QUANTILES, FakeStreamer, expected, fed  # noqa: E402


@pytest.fixture
def fake_streamer(monkeypatch):
    streamer = FakeStreamer()
    monkeypatch.setattr(streaming, "_streamer", streamer)
    monkeypatch.setattr(streaming, "_streams", streaming.OrderedDict())
    monkeypatch.setattr(streaming, "_scenario_states", {})
    return streamer


async def _start(stream_pool):
    server = grpc.aio.server()
    pb_grpc.add_TirexStreamingServicer_to_server(grpc_server.TirexStreamingServicer(stream_pool), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    return server, channel, pb_grpc.TirexStreamingStub(channel)


@pytest.fixture
async def stub(fake_streamer):
    settings = Settings()
    streaming._stream_ttl, streaming._max_streams = settings.stream_ttl_s, settings.max_streams
    server, channel, stub = await _start(streaming.StreamPool(settings, executor=ThreadPoolExecutor(1)))
    yield stub
    await channel.close()
    await server.stop(None)


def tensor(*rows):
    array = np.asarray(rows, dtype=np.float32)
    return pb.Tensor(shape=array.shape, values=array.ravel().tolist())


def series(*values, future_covariates=None):
    return pb.Series(
        target=tensor(values), future_covariates=None if future_covariates is None else tensor(future_covariates)
    )


def array(t: pb.Tensor) -> np.ndarray:
    return np.asarray(t.values, dtype=np.float32).reshape(tuple(t.shape))


async def test_bidi_stream_feeds_only_new_observations(stub, fake_streamer):
    requests = [
        pb.StreamRequest(observations=series(1.0, 2.0, 3.0), prediction_length=4, recut=False),
        pb.StreamRequest(observations=series(5.0), prediction_length=4),
        pb.StreamRequest(observations=series(6.0, 7.0), prediction_length=2, output=pb.OUTPUT_TYPE_MEAN),
    ]
    responses = [r async for r in stub.Stream(iter(requests))]

    stream_id = responses[0].stream_id
    uuid.UUID(stream_id)
    assert {r.stream_id for r in responses} == {stream_id}
    assert [r.observations_seen for r in responses] == [3, 4, 6]
    np.testing.assert_array_equal(array(responses[0].forecast), expected(3.0, 4))
    np.testing.assert_array_equal(array(responses[1].forecast), expected(5.0, 4))
    np.testing.assert_array_equal(array(responses[2].forecast), expected(7.0, 2)[:, 4, :])
    assert [fed(c) for c in fake_streamer.calls] == [[1.0, 2.0, 3.0], [5.0], [6.0, 7.0]]
    assert fake_streamer.calls[0][3] == {"recut": False}
    assert fake_streamer.calls[1][3] == {}  # recut is fixed when the stream starts
    await asyncio.sleep(0.1)
    assert list(streaming._streams) == []  # the state is dropped with the call


async def test_bidi_stream_defaults_the_prediction_length(stub):
    (response,) = [r async for r in stub.Stream(iter([pb.StreamRequest(observations=series(1.0))]))]
    assert list(response.forecast.shape) == [1, NUM_QUANTILES, grpc_server.DEFAULT_PREDICTION_LENGTH]


async def test_bidi_stream_rejects_invalid_input(stub):
    bad = pb.Series(target=pb.Tensor(shape=[1, 3], values=[1.0, 2.0]))
    with pytest.raises(grpc.aio.AioRpcError) as e:
        [r async for r in stub.Stream(iter([pb.StreamRequest(observations=bad)]))]
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    with pytest.raises(grpc.aio.AioRpcError) as e:
        [r async for r in stub.Stream(iter([pb.StreamRequest()]))]
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


async def test_bidi_stream_logs_when_it_opens_and_closes(stub, caplog):
    caplog.set_level("INFO", logger="app.grpc_server")
    requests = [pb.StreamRequest(observations=series(1.0, 2.0)), pb.StreamRequest(observations=series(3.0))]
    responses = [r async for r in stub.Stream(iter(requests))]
    stream_id = responses[0].stream_id
    bad = pb.Series(target=pb.Tensor(shape=[1, 3], values=[1.0, 2.0]))
    with pytest.raises(grpc.aio.AioRpcError):
        [r async for r in stub.Stream(iter([requests[0], pb.StreamRequest(observations=bad)]))]
    await asyncio.sleep(0.1)

    lines = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "app.grpc_server"]
    assert ("INFO", next(m for _, m in lines if m.startswith(f"Stream {stream_id} opened by "))) in lines
    assert any(
        m.startswith(f"Stream {stream_id} closed after 1 updates in ") and m.endswith("ended by the client")
        for _, m in lines
    )
    assert any(level == "WARNING" and "closed after 0 updates" in m and "rejected:" in m for level, m in lines)


async def test_unexpected_errors_are_logged_not_described_to_the_client(stub, fake_streamer, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(fake_streamer, "forecast_stream", fail)
    with pytest.raises(grpc.aio.AioRpcError) as e:
        await stub.Forecast(pb.ForecastRequest(context=series(1.0, 2.0)))
    assert e.value.code() == grpc.StatusCode.INTERNAL
    assert e.value.details() == "Internal server error"
    (record,) = [r for r in caplog.records if r.name == "app.grpc_server" and r.levelname == "ERROR"]
    assert "internal detail" in str(record.exc_info[1])


async def test_bidi_stream_whose_state_was_evicted_fails(stub):
    call = stub.Stream()
    await call.write(pb.StreamRequest(observations=series(1.0, 2.0)))
    response = await call.read()
    streaming._streams.pop(response.stream_id)  # e.g. evicted beyond MAX_STREAMS

    await call.write(pb.StreamRequest(observations=series(3.0)))
    with pytest.raises(grpc.aio.AioRpcError) as e:
        await call.read()
    assert e.value.code() == grpc.StatusCode.NOT_FOUND


@pytest.mark.parametrize(
    "context",
    [
        pb.Series(target=pb.Tensor(shape=[1, 3], values=[1.0, 2.0])),  # rejected by the server
        series(1.0, 2.0, float("nan")),  # rejected by the streamer
    ],
)
async def test_rejected_unary_forecast_ends_the_stream(stub, context):
    started = await stub.Forecast(pb.ForecastRequest(context=series(1.0, 2.0)))

    with pytest.raises(grpc.aio.AioRpcError) as e:
        await stub.Forecast(pb.ForecastRequest(stream_id=started.stream_id, context=context))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert started.stream_id not in streaming._streams


async def test_unary_forecast_matches_the_http_contract(stub, fake_streamer):
    first = await stub.Forecast(pb.ForecastRequest(context=series(1.0, 2.0, 3.0), prediction_length=4))
    second = await stub.Forecast(
        pb.ForecastRequest(
            stream_id=first.stream_id,
            context=series(1.0, 2.0, 3.0, 5.0),
            prediction_length=4,
            output=pb.OUTPUT_TYPE_MEAN,
        )
    )

    assert second.stream_id == first.stream_id
    np.testing.assert_array_equal(array(first.forecast), expected(3.0, 4))
    np.testing.assert_array_equal(array(second.forecast), expected(5.0, 4)[:, 4, :])
    assert fed(fake_streamer.calls[-1]) == [5.0]

    await stub.Close(pb.CloseRequest(stream_id=first.stream_id))
    with pytest.raises(grpc.aio.AioRpcError) as e:
        await stub.Close(pb.CloseRequest(stream_id=first.stream_id))
    assert e.value.code() == grpc.StatusCode.NOT_FOUND


async def test_recut_is_taken_from_the_first_message(stub, fake_streamer):
    requests = [
        pb.StreamRequest(observations=series(1.0, 2.0), recut=False),
        pb.StreamRequest(observations=series(3.0), recut=True),
    ]
    [r async for r in stub.Stream(iter(requests))]
    await stub.Forecast(pb.ForecastRequest(context=series(1.0)))

    assert fake_streamer.calls[0][3] == {"recut": False}
    assert fake_streamer.calls[1][3] == {}
    assert fake_streamer.calls[2][3] == {"recut": None}


async def test_scenarios(stub, fake_streamer):
    started = await stub.Forecast(pb.ForecastRequest(context=series(1.0, 2.0, future_covariates=[0.0, 0.0, 0.0])))
    request = pb.ScenariosRequest(
        stream_id=started.stream_id,
        future_covariates=[tensor([10.0, 10.0]), tensor([20.0, 20.0])],
        prediction_length=3,
    )

    response = await stub.Scenarios(request)
    mean = await stub.Scenarios(pb.ScenariosRequest(**{**_fields(request), "output": pb.OUTPUT_TYPE_MEAN}))

    assert (response.stream_id, response.observations_seen) == (started.stream_id, 2)
    np.testing.assert_array_equal(array(response.forecasts[0]), expected(12.0, 3))
    np.testing.assert_array_equal(array(response.forecasts[1]), expected(22.0, 3))
    np.testing.assert_array_equal(array(mean.forecasts[1]), expected(22.0, 3)[:, 4, :])
    assert fake_streamer.calls[-1][1] == [[[10.0, 10.0]], [[20.0, 20.0]]]


async def test_scenarios_errors(stub):
    started = await stub.Forecast(pb.ForecastRequest(context=series(1.0, 2.0)))
    for request, code in (
        (pb.ScenariosRequest(stream_id="unknown", future_covariates=[tensor([1.0])]), grpc.StatusCode.NOT_FOUND),
        (pb.ScenariosRequest(stream_id=started.stream_id), grpc.StatusCode.INVALID_ARGUMENT),
        (
            pb.ScenariosRequest(stream_id=started.stream_id, future_covariates=[pb.Tensor(shape=[3], values=[1.0])]),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
    ):
        with pytest.raises(grpc.aio.AioRpcError) as e:
            await stub.Scenarios(request)
        assert e.value.code() == code


def _fields(message):
    return {field.name: value for field, value in message.ListFields()}


async def test_without_pro_every_call_is_unimplemented():
    server, channel, stub = await _start(None)
    try:
        for call in (
            lambda: stub.Forecast(pb.ForecastRequest(context=series(1.0))),
            lambda: stub.Close(pb.CloseRequest(stream_id="x")),
            lambda: stub.Scenarios(pb.ScenariosRequest(stream_id="x", future_covariates=[tensor([1.0])])),
        ):
            with pytest.raises(grpc.aio.AioRpcError) as e:
                await call()
            assert e.value.code() == grpc.StatusCode.UNIMPLEMENTED
            assert "TiRex-2 PRO" in e.value.details()
        with pytest.raises(grpc.aio.AioRpcError) as e:
            [r async for r in stub.Stream(iter([pb.StreamRequest(observations=series(1.0))]))]
        assert e.value.code() == grpc.StatusCode.UNIMPLEMENTED
    finally:
        await channel.close()
        await server.stop(None)
