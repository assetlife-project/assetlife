import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_array_equal, assert_equal

from assetlife.datasets import load_circuit_breaker
from assetlife.lifetime_models import ECDF, KaplanMeier, NelsonAalen


@pytest.fixture
def circuit_breaker_data() -> pl.DataFrame:
    return load_circuit_breaker()


@pytest.fixture
def small_censored_data() -> pl.DataFrame:
    return pl.DataFrame({
        "time": [1.0, 3.0, 5.0, 5.0],
        "event": [True, False, True, True],
        "entry": [0.0, 0.0, 0.0, 0.0],
    })


@pytest.fixture
def small_uncensored_data() -> pl.DataFrame:
    return pl.DataFrame({
        "time": [1.0, 3.0, 5.0, 5.0],
        "event": [True, True, True, True],
        "entry": [0.0, 0.0, 0.0, 0.0],
    })


def test_km_sf_arrays_have_equal_length(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    km_model = KaplanMeier(circuit_breaker_data)
    time, value, se = km_model.sf()

    # assert
    assert len(time) == len(value) == len(se)


def test_km_sf_is_one_at_time_zero(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    km_model = KaplanMeier(circuit_breaker_data)
    time, value, se = km_model.sf()

    # assert
    assert_equal(time[0], 0.0)
    assert_equal(value[0], 1.0)
    assert_equal(se[0], 0.0)


def test_km_sf_is_non_increasing(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    km_model = KaplanMeier(circuit_breaker_data)
    _, value, _ = km_model.sf()

    # assert
    assert np.all(np.diff(value) <= 0)


def test_km_sf_is_between_zero_and_one(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    km_model = KaplanMeier(circuit_breaker_data)
    _, value, _ = km_model.sf()

    # assert
    assert np.all(value >= 0)
    assert np.all(value <= 1)


def test_km_se_is_zero_when_all_at_risk_fail(small_censored_data: pl.DataFrame) -> None:
    # Regression test for #32: all at risk fail at t=5 (n = d = 2),
    # so the Greenwood term d / (n(n - d)) does not produce nan.

    # act
    time, values, se = KaplanMeier(small_censored_data).sf()

    # assert
    assert_equal(time[-1], 5.0)
    assert_equal(values[-1], 0.0)
    assert_equal(se[-1], 0.0)


def test_km_sf_matches_hand_calculation(small_censored_data: pl.DataFrame) -> None:
    # arrange
    expected_time = [0.0, 1.0, 3.0, 5.0]
    expected_values = [1.0, 0.75, 0.75, 0.0]

    # act
    time, values, _ = KaplanMeier(small_censored_data).sf()

    # assert
    assert_array_equal(time, expected_time)
    np.testing.assert_allclose(values, expected_values)


def test_na_chf_arrays_have_equal_length(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    na_model = NelsonAalen(circuit_breaker_data)
    time, value, se = na_model.chf()

    # assert
    assert len(time) == len(value) == len(se)


def test_na_chf_is_zero_at_time_zero(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    na_model = NelsonAalen(circuit_breaker_data)
    time, value, se = na_model.chf()

    # assert
    assert_equal(time[0], 0.0)
    assert_equal(value[0], 0.0)
    assert_equal(se[0], 0.0)


def test_na_chf_is_non_decreasing(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    na_model = NelsonAalen(circuit_breaker_data)
    _, value, _ = na_model.chf()

    # assert
    assert np.all(np.diff(value) >= 0)


def test_na_chf_is_non_negative(circuit_breaker_data: pl.DataFrame) -> None:
    # act
    na_model = NelsonAalen(circuit_breaker_data)
    _, value, _ = na_model.chf()

    # assert
    assert np.all(value >= 0)


def test_na_chf_matches_hand_calculation(small_censored_data: pl.DataFrame) -> None:
    # arrange
    expected_time = [0.0, 1.0, 3.0, 5.0]
    expected_values = [0.0, 0.25, 0.25, 1.25]

    # act
    time, values, _ = NelsonAalen(small_censored_data).chf()

    # assert
    assert_array_equal(time, expected_time)
    np.testing.assert_allclose(values, expected_values)


def test_ecdf_cdf_matches_hand_calculation(small_uncensored_data: pl.DataFrame) -> None:
    # arrange
    expected_time = [0.0, 1.0, 3.0, 5.0]
    expected_values = [0.0, 0.25, 0.5, 1.0]

    # act
    time, values, _ = ECDF(small_uncensored_data).cdf()

    # assert
    assert_array_equal(time, expected_time)
    np.testing.assert_allclose(values, expected_values)


def test_ecdf_sf_plus_cdf_equals_one(small_uncensored_data: pl.DataFrame) -> None:
    # act
    ecdf_model = ECDF(small_uncensored_data)
    sf_time, sf_values, _ = ecdf_model.sf()
    cdf_time, cdf_values, _ = ecdf_model.cdf()

    # assert
    assert_array_equal(sf_time, cdf_time)
    np.testing.assert_allclose(sf_values + cdf_values, 1.0)
