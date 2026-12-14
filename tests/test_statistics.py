"""Tests for the Lambda statistics module and ``lambda_estimator`` pipeline."""

import numpy as np
import pytest
import scipy.stats as scp
from scipy.integrate import quad

import spacetimecorr as stc
from spacetimecorr.statistics import (
    empirical_pvalue,
    lambda_cdf,
    lambda_estimator,
    lambda_estimator_bounded,
    lambda_logsf,
    lambda_pdf,
    lambda_rvs,
    lambda_sf,
    lambda_sigma,
    pvalue_to_sigma,
    sigma_to_pvalue,
)


# -------------------------------------------------------------------------
# Lambda at fixed n: Gamma(n-1, 1)
# -------------------------------------------------------------------------


@pytest.mark.parametrize("n_events", [2, 5, 10, 50])
def test_lambda_pdf_matches_scipy_gamma(n_events):
    x = np.linspace(0.1, 50.0, 10)
    expected = scp.gamma.pdf(x, a=n_events - 1, scale=1.0)
    np.testing.assert_allclose(lambda_pdf(x, n_events), expected)


@pytest.mark.parametrize("n_events", [2, 5, 10])
def test_lambda_cdf_plus_sf_is_one(n_events):
    x = np.linspace(0.5, 20.0, 8)
    total = lambda_cdf(x, n_events) + lambda_sf(x, n_events)
    np.testing.assert_allclose(total, 1.0, atol=1e-12)


@pytest.mark.parametrize("n_events", [2, 5, 10])
def test_lambda_logsf_exp_matches_sf(n_events):
    x = np.linspace(0.5, 20.0, 8)
    np.testing.assert_allclose(
        np.exp(lambda_logsf(x, n_events)),
        lambda_sf(x, n_events),
        rtol=1e-12,
    )


def test_lambda_sigma_monotonic_in_x():
    n_events = 10
    x = np.linspace(1.0, 50.0, 20)
    sigmas = lambda_sigma(x, n_events)
    assert np.all(np.diff(sigmas) >= -1e-9)


def test_lambda_rvs_shape():
    samples = lambda_rvs(n_events=5, size=200, random_state=0)
    assert np.asarray(samples).shape == (200,)


def test_lambda_rvs_nonneg():
    samples = lambda_rvs(n_events=5, size=200, random_state=0)
    assert np.all(np.asarray(samples) >= 0.0)


def test_lambda_rvs_mean_close_to_gamma_mean():
    # E[Gamma(n-1, 1)] = n - 1
    samples = lambda_rvs(n_events=20, size=20_000, random_state=0)
    assert float(np.mean(samples)) == pytest.approx(19.0, rel=0.05)


# -------------------------------------------------------------------------
# p-value <-> sigma utilities
# -------------------------------------------------------------------------


def test_pvalue_to_sigma_round_trip():
    sigmas = np.linspace(0.1, 5.0, 10)
    pvals = sigma_to_pvalue(sigmas)
    np.testing.assert_allclose(pvalue_to_sigma(pvals), sigmas, rtol=1e-9)


def test_pvalue_to_sigma_clips_at_p_zero_and_one():
    # The clip protects against p = 0 and p = 1 (otherwise scipy returns
    # +inf and -inf).
    out = pvalue_to_sigma(np.array([0.0, 1.0]))
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [37.5, -8.2], atol=0.05)


# -------------------------------------------------------------------------
# empirical_pvalue
# -------------------------------------------------------------------------


def test_empirical_pvalue_in_unit_interval():
    rng = np.random.default_rng(0)
    null = rng.normal(size=1000)
    sample = rng.normal(size=200)
    pvals = empirical_pvalue(null, sample)
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))


def test_empirical_pvalue_uniformity_on_null():
    """When estimators come from the same distribution as the null, p ~ Uniform."""
    rng = np.random.default_rng(0)
    null = rng.normal(size=5000)
    sample = rng.normal(size=5000)
    pvals = empirical_pvalue(null, sample)
    assert float(np.mean(pvals)) == pytest.approx(0.5, abs=0.02)


def test_empirical_pvalue_is_upper_tail():
    # Null values 1..100; x = 95 has 6 null values >= it, so p = 7 / 101.
    # x above every null value gives the smallest p, 1 / 101, not 0.
    null = np.arange(1.0, 101.0)
    pvals = empirical_pvalue(null, np.array([95.0, 200.0]))
    np.testing.assert_allclose(pvals, [7.0 / 101.0, 1.0 / 101.0])


def test_empirical_pvalue_empty_null_raises():
    with pytest.raises(ValueError):
        empirical_pvalue(np.array([]), np.array([0.1]))


def test_empirical_pvalue_non_1d_null_raises():
    with pytest.raises(ValueError):
        empirical_pvalue(np.zeros((5, 2)), np.array([0.1]))


def test_empirical_pvalue_nan_raises():
    # A NaN estimator would otherwise get the smallest p-value.
    with pytest.raises(ValueError):
        empirical_pvalue(np.arange(10.0), np.array([np.nan]))


# -------------------------------------------------------------------------
# lambda_estimator (end-to-end)
# -------------------------------------------------------------------------


def test_lambda_estimator_returns_finite(window, exposure_model, t0, tf, rng):
    s = stc.EventSample.in_window(
        window=window, n_total=20_000, exposure_model=exposure_model,
        t0=t0, tf=tf, rng=rng,
    )
    s.assign_cumul_exposure(window, exposure_model)
    assert np.isfinite(lambda_estimator(s))


def test_lambda_estimator_raises_without_exposure(window, exposure_model, t0, tf, rng):
    s = stc.EventSample.in_window(
        window=window, n_total=20_000, exposure_model=exposure_model,
        t0=t0, tf=tf, rng=rng,
    )
    with pytest.raises(RuntimeError):
        lambda_estimator(s)


def test_lambda_estimator_raises_with_nan_exposure(window, exposure_model, t0, tf, rng):
    s = stc.EventSample.in_window(
        window=window, n_total=20_000, exposure_model=exposure_model,
        t0=t0, tf=tf, rng=rng,
    )
    s.assign_cumul_exposure(window, exposure_model)
    s.exposure[0] = np.nan
    with pytest.raises(ValueError):
        lambda_estimator(s)


def test_lambda_estimator_raises_with_duplicate_exposure(window, exposure_model, t0, tf, rng):
    s = stc.EventSample.in_window(
        window=window, n_total=20_000, exposure_model=exposure_model,
        t0=t0, tf=tf, rng=rng,
    )
    s.assign_cumul_exposure(window, exposure_model)
    s.exposure[1] = s.exposure[0]  # force a tie
    with pytest.raises(ValueError):
        lambda_estimator(s)


def test_lambda_estimator_raises_with_too_few_events(exposure_model, t0, tf, rng):
    s = stc.EventSample.full_sky(n_total=1, exposure_model=exposure_model, t0=t0, tf=tf, rng=rng)
    s.exposure = np.array([1.0])  # bypass assign to test n_sample guard
    s.expected_exposure_rate = 1.0
    with pytest.raises(ValueError):
        lambda_estimator(s)


# --------------------------------------------------------------------------------
# lambda_estimator_bounded
# --------------------------------------------------------------------------------

@pytest.mark.parametrize("mu", [0.5, 3.6, 30.0])
def test_bounded_matches_integral_of_pdf(mu):
    x = np.array([0.1, 0.3, 0.5]) * mu  # gaps sum to 0.9 * mu: values fit in L
    numerator = [quad(lambda t: (mu - t) * np.exp(-t), 0.0, xi)[0] for xi in x]
    expected = -np.sum(np.log(np.array(numerator) / (mu - 1.0 + np.exp(-mu))))
    exposure = np.concatenate([[0.0], np.cumsum(x)]) / mu  # rate = mu with E_max = 1
    assert lambda_estimator_bounded(exposure, mu, mu) == pytest.approx(expected)


@pytest.mark.parametrize("mu", [0.5, 3.6, 30.0])
def test_bounded_is_one_at_the_largest_gap(mu):
    # A single gap spanning the whole window has x = mu and F = 1.
    assert lambda_estimator_bounded(np.array([0.0, 1.0]), mu, mu) == pytest.approx(0.0)


@pytest.mark.parametrize("mu, n_windows", [(3.6, 20_000), (30.0, 2_000)])
def test_bounded_of_poisson_gaps_is_uniform(mu, n_windows):
    # Single gaps pooled over Poisson windows: -log F is exponential with mean 1.
    rng = np.random.default_rng(0)
    values = []
    for n in rng.poisson(mu, size=n_windows):
        if n >= 2:
            gaps = np.diff(np.sort(rng.random(n)))
            values += [
                lambda_estimator_bounded(np.array([0.0, g]), mu, mu) for g in gaps
            ]
    assert scp.kstest(values, "expon").pvalue > 0.01


def test_bounded_raises_with_duplicate_exposure():
    with pytest.raises(ValueError):
        lambda_estimator_bounded(np.array([0.0, 0.5, 0.5, 1.0]), 30.0, 30.0)


def test_bounded_raises_with_too_few_values():
    with pytest.raises(ValueError):
        lambda_estimator_bounded(np.array([0.5]), 30.0, 30.0)


def test_bounded_raises_with_nan():
    with pytest.raises(ValueError):
        lambda_estimator_bounded(np.array([0.1, np.nan, 0.9]), 30.0, 30.0)


def test_bounded_raises_when_values_span_more_than_mu_over_rate():
    # rate = mu / L with L = 1, but the values span 1.5.
    with pytest.raises(ValueError):
        lambda_estimator_bounded(np.array([0.0, 1.5]), 30.0, 30.0)
