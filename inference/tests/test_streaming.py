# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests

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


def observations(*values):
    return TimeseriesType(
        target=torch.tensor([values], dtype=torch.float32), past_covariates=None, future_covariates=None
    )


def expected(last_value: float, prediction_length: int):
    return np.broadcast_to(last_value + np.arange(prediction_length), (1, NUM_QUANTILES, prediction_length))


async def test_stream_continues_from_its_state(fake_streamer):
    pool = make_pool()

    first = await pool.forecast("a", observations(1.0, 2.0, 3.0), 4, future_covariate_lead=2)
    second = await pool.forecast("a", observations(5.0), 4)
    third = await pool.forecast("a", observations(), 2)

    np.testing.assert_array_equal(first, expected(3.0, 4))
    np.testing.assert_array_equal(second, expected(5.0, 4))
    np.testing.assert_array_equal(third, expected(5.0, 2))
    states = [call[2][0] for call in fake_streamer.calls]
    assert states[0] is None and states[1]["seen"] == 3 and states[2]["seen"] == 4
    # the lead only applies when a stream is started
    assert fake_streamer.calls[0][3] == {"future_covariate_leads": 2}
    assert fake_streamer.calls[1][3] == {}


async def test_streams_are_independent(fake_streamer):
    pool = make_pool()

    await pool.forecast("a", observations(1.0, 2.0), 1)
    await pool.forecast("b", observations(10.0), 1)
    a = await pool.forecast("a", observations(), 1)

    np.testing.assert_array_equal(a, expected(2.0, 1))
    assert fake_streamer.calls[-1][2][0]["seen"] == 2


async def test_closed_stream_starts_over(fake_streamer):
    pool = make_pool()
    await pool.forecast("a", observations(1.0, 2.0), 1)

    await pool.close("a")
    await pool.forecast("a", observations(7.0), 1)

    assert fake_streamer.calls[-1][2] == [None]
    with pytest.raises(streaming.StreamNotFoundError):
        await pool.close("unknown")


async def test_failed_update_keeps_the_previous_state(fake_streamer):
    pool = make_pool()
    await pool.forecast("a", observations(1.0, 2.0), 1)

    with pytest.raises(ValueError):
        await pool.forecast("a", observations(float("nan")), 1)
    await pool.forecast("a", observations(3.0), 1)

    assert fake_streamer.calls[-1][2][0]["seen"] == 2


async def test_least_recently_used_streams_are_evicted(fake_streamer):
    pool = make_pool(max_streams=2)
    for stream_id in ("a", "b"):
        await pool.forecast(stream_id, observations(1.0), 1)
    await pool.forecast("a", observations(2.0), 1)  # "b" is now the least recently used

    await pool.forecast("c", observations(1.0), 1)

    assert list(streaming._streams) == ["a", "c"]


async def test_expired_streams_are_evicted(fake_streamer, monkeypatch):
    pool = make_pool(stream_ttl_s=10.0)
    now = [100.0]
    monkeypatch.setattr(streaming.time, "monotonic", lambda: now[0])
    await pool.forecast("a", observations(1.0), 1)

    now[0] += 11.0
    await pool.forecast("b", observations(1.0), 1)

    assert list(streaming._streams) == ["b"]


async def test_rejects_invalid_prediction_length(fake_streamer):
    with pytest.raises(ValueError):
        await make_pool().forecast("a", observations(1.0), 0)
    assert fake_streamer.calls == []


# --- HTTP -------------------------------------------------------------------- #


def _post(api_server, path, **body):
    return requests.post(f"{api_server}{path}", json=body)


@pytest.mark.skipif(streaming.import_streamer() is not None, reason="TiRex-2 PRO is installed")
def test_streaming_requires_pro(api_server):
    for response in (
        _post(api_server, "/streaming/forecast/mean", stream_id="s", target=[[1.0, 2.0]], prediction_length=2),
        _post(api_server, "/streaming/forecast/quantiles", stream_id="s", target=[[1.0, 2.0]], prediction_length=2),
        requests.delete(f"{api_server}/streaming/s"),
    ):
        assert response.status_code == 501, response.text
        assert "TiRex-2 PRO" in response.json()["error_message"]


@pytest.mark.skipif(streaming.import_streamer() is None, reason="TiRex-2 PRO is not installed")
def test_streaming_forecasts(api_server):
    history = np.sin(np.arange(256, dtype=np.float32) / 8)
    start = _post(
        api_server, "/streaming/forecast/quantiles", stream_id="t", target=[history.tolist()], prediction_length=8
    )
    update = _post(api_server, "/streaming/forecast/mean", stream_id="t", target=[[0.5, 0.6]], prediction_length=8)

    assert start.status_code == 200, start.text
    assert np.asarray(start.json()).shape == (1, NUM_QUANTILES, 8)
    assert update.status_code == 200, update.text
    assert np.asarray(update.json()).shape == (1, 8)
    assert requests.delete(f"{api_server}/streaming/t").status_code == 204
    assert requests.delete(f"{api_server}/streaming/t").status_code == 404
