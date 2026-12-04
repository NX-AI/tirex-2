# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

# Needs the server's dependencies, which are not installed when testing against the docker image.
streaming = pytest.importorskip("app.streaming")
torch = pytest.importorskip("torch")

from app.config import Settings  # noqa: E402

from tirex2 import TimeseriesType  # noqa: E402

NUM_QUANTILES = 9


class FakeStreamer:
    """Keeps the number of observations seen as state; forecasts the last observation plus the step index."""

    def __init__(self):
        self.calls = []

    def forecast_stream(self, new_timeseries, prediction_length, stream_state, **kwargs):
        self.calls.append((new_timeseries, prediction_length, stream_state, kwargs))
        (ts,), (state,) = new_timeseries, stream_state
        if torch.isnan(ts.target).any():
            raise ValueError("invalid series")
        seen = (0 if state is None else state["seen"]) + ts.target.shape[-1]
        last = ts.target[:, -1:] if ts.target.shape[-1] else state["last"]
        steps = torch.arange(prediction_length, dtype=torch.float32)
        forecast = (last[:, :, None] + steps).expand(-1, NUM_QUANTILES, -1)
        return [forecast], [{"seen": seen, "last": last}]


@pytest.fixture
def fake_streamer(monkeypatch):
    streamer = FakeStreamer()
    monkeypatch.setattr(streaming, "_streamer", streamer)
    monkeypatch.setattr(streaming, "_streams", streaming.OrderedDict())
    return streamer


def make_pool(**settings):
    settings = Settings(**settings)
    streaming._stream_ttl, streaming._max_streams = settings.stream_ttl_s, settings.max_streams
    return streaming.StreamPool(settings, executor=ThreadPoolExecutor(1))


def context(*values, future_covariates=None):
    """The full context of a univariate stream, optionally with one future covariate."""
    return TimeseriesType(
        target=torch.tensor([values], dtype=torch.float32),
        past_covariates=None,
        future_covariates=None if future_covariates is None else torch.tensor([future_covariates]),
    )


def expected(last_value: float, prediction_length: int):
    return np.broadcast_to(last_value + np.arange(prediction_length), (1, NUM_QUANTILES, prediction_length))


def fed(call):
    """The target values a call passed to the streamer."""
    return call[0][0].target[0].tolist()


async def test_only_the_new_context_runs_through_the_model(fake_streamer):
    pool = make_pool()

    first, stream_id = await pool.forecast(None, context(1.0, 2.0, 3.0), 4, future_covariate_lead=2)
    second, same_id = await pool.forecast(stream_id, context(1.0, 2.0, 3.0, 5.0), 4)
    third, _ = await pool.forecast(stream_id, context(1.0, 2.0, 3.0, 5.0), 2)

    uuid.UUID(stream_id)  # created by the server
    assert same_id == stream_id
    np.testing.assert_array_equal(first, expected(3.0, 4))
    np.testing.assert_array_equal(second, expected(5.0, 4))
    np.testing.assert_array_equal(third, expected(5.0, 2))
    assert [fed(call) for call in fake_streamer.calls] == [[1.0, 2.0, 3.0], [5.0], []]
    assert [call[2][0] and call[2][0]["seen"] for call in fake_streamer.calls] == [None, 3, 4]
    # the lead only applies when a stream is started
    assert fake_streamer.calls[0][3] == {"future_covariate_leads": 2}
    assert fake_streamer.calls[1][3] == {}


async def test_future_covariates_are_aligned_with_the_new_context(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0, future_covariates=[0.0, 1.0, 2.0]), 1)

    await pool.forecast(stream_id, context(1.0, 2.0, 3.0, future_covariates=[0.0, 1.0, 2.0, 3.0]), 1)

    assert fake_streamer.calls[-1][0][0].future_covariates.tolist() == [[2.0, 3.0]]


async def test_each_stream_gets_its_own_id(fake_streamer):
    pool = make_pool()

    _, a = await pool.forecast(None, context(1.0, 2.0), 1)
    _, b = await pool.forecast(None, context(10.0), 1)
    forecast, _ = await pool.forecast(a, context(1.0, 2.0), 1)

    assert a != b
    np.testing.assert_array_equal(forecast, expected(2.0, 1))
    assert fake_streamer.calls[-1][2][0]["seen"] == 2


async def test_unknown_stream_is_recovered_from_its_context(fake_streamer):
    pool = make_pool()

    forecast, stream_id = await pool.forecast("lost-after-restart", context(1.0, 2.0, 3.0), 1, future_covariate_lead=0)

    assert stream_id != "lost-after-restart"
    np.testing.assert_array_equal(forecast, expected(3.0, 1))
    assert fake_streamer.calls[-1][2] == [None]
    assert fed(fake_streamer.calls[-1]) == [1.0, 2.0, 3.0]
    assert fake_streamer.calls[-1][3] == {"future_covariate_leads": 0}
    assert list(streaming._streams) == [stream_id]


async def test_shorter_context_restarts_the_stream(fake_streamer):
    pool = make_pool()
    _, old = await pool.forecast(None, context(1.0, 2.0, 3.0), 1)

    _, new = await pool.forecast(old, context(7.0, 8.0), 1)

    assert new != old
    assert fake_streamer.calls[-1][2] == [None]
    assert fed(fake_streamer.calls[-1]) == [7.0, 8.0]
    assert list(streaming._streams) == [new]


async def test_closed_stream_is_recovered(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0), 1)

    await pool.close(stream_id)
    _, new = await pool.forecast(stream_id, context(1.0, 2.0, 3.0), 1)

    assert new != stream_id
    assert fed(fake_streamer.calls[-1]) == [1.0, 2.0, 3.0]
    with pytest.raises(streaming.StreamNotFoundError):
        await pool.close(stream_id)


async def test_failed_update_keeps_the_previous_state(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0), 1)

    with pytest.raises(ValueError):
        await pool.forecast(stream_id, context(1.0, 2.0, float("nan")), 1)
    await pool.forecast(stream_id, context(1.0, 2.0, 3.0), 1)

    assert fake_streamer.calls[-1][2][0]["seen"] == 2
    assert fed(fake_streamer.calls[-1]) == [3.0]


async def test_least_recently_used_streams_are_evicted(fake_streamer):
    pool = make_pool(max_streams=2)
    _, a = await pool.forecast(None, context(1.0), 1)
    _, b = await pool.forecast(None, context(1.0), 1)
    await pool.forecast(a, context(1.0, 2.0), 1)  # b is now the least recently used

    _, c = await pool.forecast(None, context(1.0), 1)

    assert list(streaming._streams) == [a, c]


async def test_expired_streams_are_evicted(fake_streamer, monkeypatch):
    pool = make_pool(stream_ttl_s=10.0)
    now = [100.0]
    monkeypatch.setattr(streaming.time, "monotonic", lambda: now[0])
    await pool.forecast(None, context(1.0), 1)

    now[0] += 11.0
    _, b = await pool.forecast(None, context(1.0), 1)

    assert list(streaming._streams) == [b]


async def test_rejects_invalid_prediction_length(fake_streamer):
    with pytest.raises(ValueError):
        await make_pool().forecast(None, context(1.0), 0)
    assert fake_streamer.calls == []
