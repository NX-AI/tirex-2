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

    def forecast_scenarios(self, state, future_covariates, prediction_length):
        """Per scenario, the last observation plus the scenario's first covariate value plus the step index."""
        self.calls.append(("scenarios", [f.tolist() for f in future_covariates], prediction_length, state))
        if any(torch.isnan(f).any() for f in future_covariates):
            raise ValueError("invalid scenario")
        steps = torch.arange(prediction_length, dtype=torch.float32)
        return [(state["last"][:, :, None] + f[0, 0] + steps).expand(-1, NUM_QUANTILES, -1) for f in future_covariates]


@pytest.fixture
def fake_streamer(monkeypatch):
    streamer = FakeStreamer()
    monkeypatch.setattr(streaming, "_streamer", streamer)
    monkeypatch.setattr(streaming, "_streams", streaming.OrderedDict())
    monkeypatch.setattr(streaming, "_scenario_states", {})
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

    first, stream_id = await pool.forecast(None, context(1.0, 2.0, 3.0), 4, recut=False)
    second, same_id = await pool.forecast(stream_id, context(1.0, 2.0, 3.0, 5.0), 4)
    third, _ = await pool.forecast(stream_id, context(1.0, 2.0, 3.0, 5.0), 2)

    uuid.UUID(stream_id)  # created by the server
    assert same_id == stream_id
    np.testing.assert_array_equal(first, expected(3.0, 4))
    np.testing.assert_array_equal(second, expected(5.0, 4))
    np.testing.assert_array_equal(third, expected(5.0, 2))
    assert [fed(call) for call in fake_streamer.calls] == [[1.0, 2.0, 3.0], [5.0], []]
    assert [call[2][0] and call[2][0]["seen"] for call in fake_streamer.calls] == [None, 3, 4]
    # recut only applies when a stream is started
    assert fake_streamer.calls[0][3] == {"recut": False}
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

    forecast, stream_id = await pool.forecast("lost-after-restart", context(1.0, 2.0, 3.0), 1)

    assert stream_id != "lost-after-restart"
    np.testing.assert_array_equal(forecast, expected(3.0, 1))
    assert fake_streamer.calls[-1][2] == [None]
    assert fed(fake_streamer.calls[-1]) == [1.0, 2.0, 3.0]
    assert fake_streamer.calls[-1][3] == {"recut": None}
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


async def test_rejected_update_ends_the_stream(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0), 1)

    with pytest.raises(ValueError, match=f"stream {stream_id} has ended"):
        await pool.forecast(stream_id, context(1.0, 2.0, float("nan")), 1)
    assert stream_id not in streaming._streams

    # the next request starts the stream again from its full context, under a new id
    _, new_id = await pool.forecast(stream_id, context(1.0, 2.0, 3.0), 1)
    assert new_id != stream_id
    assert fake_streamer.calls[-1][2] == [None]
    assert fed(fake_streamer.calls[-1]) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("update", ["forecast", "append"])
async def test_invalid_prediction_length_ends_the_stream(fake_streamer, update):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0), 1)
    n_calls = len(fake_streamer.calls)

    with pytest.raises(ValueError, match="prediction_length"):
        if update == "forecast":
            await pool.forecast(stream_id, context(1.0, 2.0, 3.0), 0)
        else:
            await pool.append(stream_id, context(3.0), 0)
    assert stream_id not in streaming._streams
    assert len(fake_streamer.calls) == n_calls


async def test_rejected_new_stream_is_not_kept(fake_streamer):
    with pytest.raises(ValueError, match="invalid series"):
        await make_pool().forecast(None, context(1.0, float("nan")), 1)
    assert not streaming._streams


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


async def test_recut_only_applies_when_the_stream_starts(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0), 1, recut=False)
    await pool.forecast(stream_id, context(1.0, 2.0, 3.0), 1, recut=True)

    assert fake_streamer.calls[0][3] == {"recut": False}
    assert fake_streamer.calls[1][3] == {}


def scenarios(*first_values, steps=3):
    """Scenarios of one future covariate, each constant at its first value."""
    return [np.full((1, steps), v, dtype=np.float32) for v in first_values]


async def test_scenarios_do_not_change_the_stream(fake_streamer):
    pool = make_pool()
    _, stream_id = await pool.forecast(None, context(1.0, 2.0, future_covariates=[0.0, 0.0, 0.0]), 1)
    state = streaming._streams[stream_id][0]

    forecasts, seen = await pool.scenarios(stream_id, scenarios(10.0, 20.0), 2)

    assert seen == 2
    np.testing.assert_array_equal(forecasts[0], expected(12.0, 2))
    np.testing.assert_array_equal(forecasts[1], expected(22.0, 2))
    assert streaming._streams[stream_id][:2] == (state, 2)
    assert fake_streamer.calls[-1][3] is state
    # the next update continues from the same state
    await pool.forecast(stream_id, context(1.0, 2.0, 3.0, future_covariates=[0.0, 0.0, 0.0, 0.0]), 1)
    assert fake_streamer.calls[-1][2] == [state]


async def test_scenarios_refresh_the_stream(fake_streamer, monkeypatch):
    pool = make_pool(stream_ttl_s=10.0)
    now = [100.0]
    monkeypatch.setattr(streaming.time, "monotonic", lambda: now[0])
    _, stream_id = await pool.forecast(None, context(1.0), 1)

    now[0] += 8.0
    await pool.scenarios(stream_id, scenarios(1.0), 1)
    now[0] += 8.0
    await pool.scenarios(stream_id, scenarios(1.0), 1)

    assert list(streaming._streams) == [stream_id]


async def test_scenarios_of_an_unknown_stream(fake_streamer):
    with pytest.raises(streaming.StreamNotFoundError):
        await make_pool().scenarios("unknown", scenarios(1.0), 1)


async def test_scenarios_run_in_chunks_and_keep_their_order(fake_streamer):
    pool = make_pool(scenario_chunk=2)
    _, stream_id = await pool.forecast(None, context(0.0), 1)

    forecasts, _ = await pool.scenarios(stream_id, scenarios(1.0, 2.0, 3.0, 4.0, 5.0), 1)

    assert [f[0, 0, 0] for f in forecasts] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [len(call[1]) for call in fake_streamer.calls if call[0] == "scenarios"] == [2, 2, 1]
    assert not streaming._scenario_states  # released after the request


async def test_chunks_use_the_state_of_the_stream_when_the_request_started(fake_streamer, monkeypatch):
    pool = make_pool(scenario_chunk=1)
    _, stream_id = await pool.forecast(None, context(0.0), 1)
    state = streaming._streams[stream_id][0]
    original = streaming._scenarios_in_worker

    def update_after_each_chunk(*args):
        result = original(*args)
        streaming._append_in_worker(stream_id, streaming._to_series(context(1.0)), 1)
        return result

    monkeypatch.setattr(streaming, "_scenarios_in_worker", update_after_each_chunk)
    forecasts, seen = await pool.scenarios(stream_id, scenarios(1.0, 2.0), 1)

    assert seen == 1
    assert [call[3] for call in fake_streamer.calls if call[0] == "scenarios"] == [state, state]
    assert [f[0, 0, 0] for f in forecasts] == [1.0, 2.0]
    assert streaming._streams[stream_id][1] == 3  # the updates went through
    assert not streaming._scenario_states


async def test_failed_scenarios_release_their_state(fake_streamer):
    pool = make_pool(scenario_chunk=1)
    _, stream_id = await pool.forecast(None, context(0.0), 1)
    with pytest.raises(ValueError):
        await pool.scenarios(stream_id, [*scenarios(1.0), np.full((1, 3), np.nan, dtype=np.float32)], 1)
    assert not streaming._scenario_states


async def test_rejects_invalid_scenario_requests(fake_streamer):
    pool = make_pool(max_scenarios=2)
    _, stream_id = await pool.forecast(None, context(0.0), 1)
    for invalid in ([], scenarios(1.0, 2.0, 3.0)):
        with pytest.raises(ValueError, match="scenarios"):
            await pool.scenarios(stream_id, invalid, 1)
    with pytest.raises(ValueError, match="prediction_length"):
        await pool.scenarios(stream_id, scenarios(1.0), 0)


def test_worker_settings(monkeypatch):
    created, threads = [], []

    class Streamer(FakeStreamer):
        _device = "cpu"

        def __init__(self, model, recut_patches):
            super().__init__()
            created.append(recut_patches)

    monkeypatch.setattr(streaming, "exit_with_parent", lambda: None)
    monkeypatch.setattr(streaming, "import_streamer", lambda: Streamer)
    monkeypatch.setattr(streaming, "load_model", lambda path, device: None)
    monkeypatch.setattr(streaming.torch, "set_num_threads", threads.append)
    monkeypatch.setattr(streaming, "_streams", streaming.OrderedDict())
    monkeypatch.setattr(streaming, "_streamer", None)

    streaming._init_worker(Settings(stream_recut_patches=3, stream_threads=2, model_device="cpu"))

    assert created == [3]
    assert threads == [2]
    assert not streaming._streams  # the warm-up stream is closed
