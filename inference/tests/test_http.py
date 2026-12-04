# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests

from conftest import (
    FUTURE_COVARIATES,
    MEDIAN_QUANTILE_INDEX,
    MULTITARGET_SERIES,
    MULTIVARIATE_SERIES,
    PREDICTION_LENGTH,
    REFERENCE,
    TARGET,
    assert_forecast_close,
)


def _post(api_server, path, context):
    response = requests.post(
        f"{api_server}{path}",
        json={"context": context, "prediction_length": PREDICTION_LENGTH},
    )
    assert response.status_code == 200, response.text
    return response.json()


# --- Univariate --------------------------------------- #


def test_univariate_mean(api_server):
    # return shape: [series][timestep]. For a single series the reference's
    data = _post(api_server, "/univariate/forecast/mean", [TARGET])
    assert_forecast_close(data, REFERENCE.univariate[:, MEDIAN_QUANTILE_INDEX])


def test_univariate_quantiles(api_server):
    # return shape: [series][quantile][timestep]
    data = _post(api_server, "/univariate/forecast/quantiles", [TARGET])
    assert_forecast_close(data, REFERENCE.univariate)


# --- Multivariate: target + future-known covariates ------------------------- #


def test_multivariate_mean(api_server):
    # return shape: [series][variate][timestep]
    data = _post(api_server, "/multivariate/forecast/mean", [MULTIVARIATE_SERIES])
    assert_forecast_close(data, [REFERENCE.multivariate[:, MEDIAN_QUANTILE_INDEX, :]])


def test_multivariate_quantiles(api_server):
    # return shape: [series][variate][quantile][timestep]
    data = _post(api_server, "/multivariate/forecast/quantiles", [MULTIVARIATE_SERIES])
    assert_forecast_close(data, [REFERENCE.multivariate])


# --- Multi-target -------------------------- #


def test_multitarget_mean(api_server):
    data = _post(api_server, "/multivariate/forecast/mean", [MULTITARGET_SERIES])
    assert_forecast_close(data, [REFERENCE.multitarget[:, MEDIAN_QUANTILE_INDEX, :]])


def test_multitarget_quantiles(api_server):
    data = _post(api_server, "/multivariate/forecast/quantiles", [MULTITARGET_SERIES])
    assert_forecast_close(data, [REFERENCE.multitarget])


# --- Batch --- #


def test_univariate_batch(api_server):
    data = _post(api_server, "/univariate/forecast/mean", [TARGET, TARGET])
    assert_forecast_close(
        data, [REFERENCE.univariate[0, MEDIAN_QUANTILE_INDEX], REFERENCE.univariate[0, MEDIAN_QUANTILE_INDEX]]
    )


def test_multivariate_batch(api_server):
    context = [MULTIVARIATE_SERIES, MULTITARGET_SERIES]
    data = _post(api_server, "/multivariate/forecast/mean", context)
    assert_forecast_close(data[0], REFERENCE.multivariate[:, MEDIAN_QUANTILE_INDEX, :])
    assert_forecast_close(data[1], REFERENCE.multitarget[:, MEDIAN_QUANTILE_INDEX, :])


# --- Requests batched across clients --- #


def _post_raw(api_server, path, payload):
    return requests.post(f"{api_server}{path}", json=payload, timeout=120)


def _mixed_requests():
    covariates = [float(i % 3 == 0) for i in range(len(TARGET) + 64)]
    return (
        [("/univariate/forecast/quantiles", {"context": [TARGET], "prediction_length": h}) for h in (1, 7, 32)]
        + [
            (
                "/multivariate/forecast/quantiles",
                {
                    "context": [{"target": [TARGET], "future_covariates": [covariates[: len(TARGET) + h]]}],
                    "prediction_length": h,
                },
            )
            for h in (5, 64)
        ]
        + [("/multivariate/forecast/mean", {"context": [MULTITARGET_SERIES], "prediction_length": 16})]
    )


def test_concurrent_requests_match_single_requests(api_server):
    cases = _mixed_requests()
    single = [_post_raw(api_server, path, payload).json() for path, payload in cases]
    with ThreadPoolExecutor(len(cases) * 3) as pool:
        concurrent = list(pool.map(lambda case: _post_raw(api_server, *case), cases * 3))

    for i, response in enumerate(concurrent):
        assert response.status_code == 200, response.text
        assert_forecast_close(response.json(), single[i % len(cases)])


def test_invalid_request_does_not_fail_concurrent_requests(api_server):
    valid = ("/univariate/forecast/mean", {"context": [TARGET], "prediction_length": PREDICTION_LENGTH})
    invalid = (
        "/multivariate/forecast/mean",
        {"context": [{"target": [TARGET], "future_covariates": [[1.0, 2.0]]}], "prediction_length": PREDICTION_LENGTH},
    )
    with ThreadPoolExecutor(20) as pool:
        responses = list(pool.map(lambda case: _post_raw(api_server, *case), [valid, invalid] * 10))

    for response in responses[0::2]:
        assert response.status_code == 200, response.text
        assert_forecast_close(response.json(), [REFERENCE.univariate[0, MEDIAN_QUANTILE_INDEX]])
    for response in responses[1::2]:
        assert response.status_code == 422
        assert "Future known covariates" in response.json()["error_message"]


def test_too_many_series_are_rejected(api_server):
    response = _post_raw(
        api_server, "/univariate/forecast/mean", {"context": [[1.0, 2.0, 3.0, 4.0]] * 2049, "prediction_length": 4}
    )
    assert response.status_code == 422
    assert "at most 2048 series" in response.json()["error_message"]


def test_invalid_prediction_length_is_rejected(api_server):
    response = _post_raw(api_server, "/univariate/forecast/mean", {"context": [TARGET], "prediction_length": 0})
    assert response.status_code == 422
    assert "prediction_length must be >= 1" in response.json()["error_message"]


# --- Streaming (TiRex-2 PRO) ------------------------------------------------- #


def _stream(api_server, kind, target, stream_id=None, **body):
    payload = {"stream_id": stream_id, "target": [target], "prediction_length": PREDICTION_LENGTH} | body
    return _post_raw(api_server, f"/streaming/forecast/{kind}", payload)


def test_streaming(api_server):
    """With TiRex-2 PRO, streams start, continue and close; without it, every streaming endpoint answers 501."""
    start = _stream(api_server, "quantiles", TARGET[:-3])
    stream_id = start.json().get("stream_id") if start.status_code == 200 else "unknown"
    update = _stream(api_server, "mean", TARGET, stream_id)
    close = requests.delete(f"{api_server}/streaming/{stream_id}", timeout=120)

    if start.status_code == 501:
        for response in (update, close):
            assert response.status_code == 501, response.text
        for response in (start, update, close):
            assert "TiRex-2 PRO" in response.json()["error_message"]
        return

    assert start.status_code == 200, start.text
    num_quantiles = REFERENCE.univariate.shape[1]
    assert np.asarray(start.json()["forecast"]).shape == (1, num_quantiles, PREDICTION_LENGTH)
    assert update.status_code == 200, update.text
    assert update.json()["stream_id"] == stream_id
    assert np.asarray(update.json()["forecast"]).shape == (1, PREDICTION_LENGTH)
    assert close.status_code == 204
    assert requests.delete(f"{api_server}/streaming/{stream_id}", timeout=120).status_code == 404


def test_streaming_recovers_unknown_streams(api_server):
    """A stream the server does not know is started again from its context, under a new id.

    The recovered stream equals a stream started on the same context. It is close to, but not exactly, the stream it
    replaces: a stream fixes its scaling and differencing on the history it is started with.
    """
    unknown = "00000000-0000-0000-0000-000000000000"
    started = _stream(api_server, "quantiles", TARGET)
    if started.status_code == 501:
        pytest.skip("TiRex-2 PRO is not installed")

    recovered = _stream(api_server, "quantiles", TARGET, unknown)

    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["stream_id"] not in (started.json()["stream_id"], unknown)
    np.testing.assert_allclose(recovered.json()["forecast"], started.json()["forecast"], rtol=1e-5, atol=1e-5)
    for stream_id in (started.json()["stream_id"], recovered.json()["stream_id"]):
        assert requests.delete(f"{api_server}/streaming/{stream_id}", timeout=120).status_code == 204


def test_streaming_with_future_covariates(api_server):
    """Future covariates cover the context plus the lead, which is fixed when the stream starts."""
    covariates = FUTURE_COVARIATES[0]
    lead = len(covariates) - len(TARGET)  # defaults to the future steps supplied at the start
    start_length = len(TARGET) - 6

    def forecast(stream_id, length, n_covariates):
        """Send the first `length` steps with n_covariates steps of future covariates (None: without covariates)."""
        future = None if n_covariates is None else [covariates[:n_covariates]]
        return _stream(api_server, "mean", TARGET[:length], stream_id, future_covariates=future, prediction_length=lead)

    start = _stream(
        api_server,
        "quantiles",
        TARGET[:start_length],
        future_covariates=[covariates[: start_length + lead]],
        prediction_length=lead,
    )
    if start.status_code == 501:
        pytest.skip("TiRex-2 PRO is not installed")
    assert start.status_code == 200, start.text
    stream_id = start.json()["stream_id"]
    assert np.asarray(start.json()["forecast"]).shape == (1, REFERENCE.univariate.shape[1], lead)

    # the context needs length + lead covariate steps; more are ignored, an unchanged context is allowed
    for length, n_covariates in (
        (start_length + 2, start_length + 2 + lead),
        (start_length + 2, start_length + 2 + lead + 3),
    ):
        response = forecast(stream_id, length, n_covariates)
        assert response.status_code == 200, response.text
        assert response.json()["stream_id"] == stream_id
        assert np.asarray(response.json()["forecast"]).shape == (1, lead)

    # too few covariate steps for the lead
    short = forecast(stream_id, start_length + 4, start_length + 4 + lead - 1)
    assert short.status_code == 422
    assert "lead" in short.json()["error_message"]

    # the covariate layout is fixed when the stream starts
    missing = forecast(stream_id, start_length + 4, None)
    assert missing.status_code == 422
    assert "future covariates" in missing.json()["error_message"]

    # a rejected update leaves the stream usable
    assert forecast(stream_id, start_length + 4, start_length + 4 + lead).json()["stream_id"] == stream_id
    assert requests.delete(f"{api_server}/streaming/{stream_id}", timeout=120).status_code == 204
