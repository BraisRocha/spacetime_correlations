"""
Lambda statistic for clustering in a one-dimensional exposure coordinate,
its null distribution, and p-value and significance utilities.

Lambda (see :func:`lambda_estimator`) is a sum over the spacings of n sorted
values; it is large when the spacings are small compared with 1 / r, the
mean spacing of a Poisson process of rate r. Lambda, p-values and
significances are dimensionless.

- :func:`lambda_estimator`: the statistic Lambda.
- ``lambda_pdf``, ``lambda_cdf``, ``lambda_sf``, ``lambda_logsf``,
  ``lambda_sigma``, ``lambda_rvs``: the law ``Gamma(n - 1, 1)`` of Lambda
  at fixed n. When it is exact is stated in :func:`lambda_pdf`.
- :func:`lambda_estimator_bounded`: variant of Lambda built with the
  gap distribution of a Poisson process of mean mu on a bounded interval.
- ``fisher_*``: Fisher's method for combining independent p-values.
- ``poisson_mid_*``: mid-p value and significance of a Poisson count.
- :func:`empirical_pvalue`: p-value from a sample of null values.
- :func:`pvalue_to_sigma`, :func:`sigma_to_pvalue`: conversion between
  one-sided p-values and Gaussian-equivalent significances.

For the Lambda functions the p-value is the upper tail, ``P(Lambda >= x)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.stats as scp
import scipy.special as scs

if TYPE_CHECKING:
    from .event_sample import EventSample

# --------------------------------------------------------------------------------
# Lambda distribution at fixed n | $f_{Lambda}(x|n) = Gamma(n-1,1)$
# --------------------------------------------------------------------------------

def lambda_pdf(x, n_events):
    """
    Probability density of ``Gamma(n - 1, 1)``::

        f(x | n) = x**(n - 2) * exp(-x) / (n - 2)!,    x >= 0.

    This is the law of Lambda (see :func:`lambda_estimator`) at fixed n when
    the n - 1 scaled spacings x_i are independent Exp(1) (each term
    ``-ln(1 - exp(-x_i))`` is then Exp(1)), as for the first n points of a
    homogeneous Poisson process of rate r on [0, inf), with n fixed.

    It is not exact when the n values are independent and uniform on a
    bounded interval [0, L] (a Poisson process on [0, L] given n): the
    spacings then sum to at most L and are not independent. At fixed n the
    p-values stay miscalibrated however large n is.

    Parameters
    ----------
    x : float or array-like
        Value(s) of Lambda, ``x >= 0``.
    n_events : int or array-like of int
        Number of values n (n - 1 spacings), ``>= 2``.

    Returns
    -------
    float or numpy.ndarray
        Density f(x | n).
    """
    x = np.asarray(x)
    n_events = np.asarray(n_events)

    shape = n_events - 1
    return scp.gamma.pdf(x, a=shape, loc=0.0, scale=1.0)

def lambda_cdf(x, n_events):
    """
    Cumulative distribution ``P(Lambda <= x | n)`` of ``Gamma(n - 1, 1)``.
    Parameters as in :func:`lambda_pdf`, where the validity is stated.
    """
    x = np.asarray(x)
    n_events = np.asarray(n_events)

    shape = n_events - 1
    return scp.gamma.cdf(x, a=shape, loc=0.0, scale=1.0)

def lambda_sf(x, n_events):
    """
    Upper-tail probability of ``Gamma(n - 1, 1)``, the one-sided p-value
    of Lambda::

        P(Lambda >= x | n) = Gamma(n - 1, x) / Gamma(n - 1),

    with Gamma(a, x) the upper incomplete gamma function. Parameters as in
    :func:`lambda_pdf`, where the validity is stated. Underflows to 0.0 for
    p below about 1e-310.
    """
    x = np.asarray(x)
    n_events = np.asarray(n_events)

    shape = n_events - 1
    return scp.gamma.sf(x, a=shape, loc=0.0, scale=1.0)

def lambda_logsf(x, n_events):
    """
    Natural logarithm of :func:`lambda_sf`. It has the same range: it is
    -inf where ``lambda_sf`` underflows.
    """
    x = np.asarray(x)
    n_events = np.asarray(n_events)

    shape = n_events - 1
    return scp.gamma.logsf(x, a=shape, loc=0.0, scale=1.0)

def lambda_sigma(x, n_events):
    """
    One-sided Gaussian-equivalent significance of ``p = lambda_sf(x, n)``::

        sigma = Phi^{-1}(1 - p),

    with Phi the standard normal CDF. Returns inf above about 38 sigma,
    where p underflows.
    """
    x = np.asarray(x)
    n_events = np.asarray(n_events)

    p = lambda_sf(x, n_events)
    return scp.norm.isf(p)

def lambda_rvs(n_events, size=1, random_state=None):
    """
    Random draws of Lambda from ``Gamma(n - 1, 1)``; validity as in
    :func:`lambda_pdf`.

    Parameters
    ----------
    n_events : int or array-like of int
        Number of values n, ``>= 2``.
    size : int or tuple of int, optional
        Shape of the output.
    random_state : int, numpy.random.Generator, or None, optional
        Seed or generator for the random stream.
    """
    shape = np.asarray(n_events) - 1
    return scp.gamma.rvs(
        a=shape,
        loc=0.0,
        scale=1.0,
        size=size,
        random_state=random_state,
    )

# --------------------------------------------------------------------------------
# Lambda estimators
# --------------------------------------------------------------------------------

def lambda_estimator(sample: EventSample) -> float:
    """
    Lambda statistic of the spacings of the events' exposure values.

    With E_(1) < ... < E_(n) the sorted exposure values and r the expected
    number of values per unit of E::

        x_i    = r * (E_(i+1) - E_(i)),    i = 1, ..., n - 1,
        Lambda = - sum_i ln(1 - exp(-x_i)).

    E is in any unit and r in its inverse; x_i and Lambda are dimensionless.
    1 - exp(-x_i) is the Exp(1) CDF at x_i, so a term is large when a
    spacing is much smaller than 1 / r. Lambda depends only on the spacings.
    Its law at fixed n is given in :func:`lambda_pdf`.

    Parameters
    ----------
    sample : EventSample
        Uses ``exposure`` (the n values E_i, finite and all different),
        ``expected_exposure_rate`` (r) and ``n_sample`` (n, at least 2).

    Returns
    -------
    float
        Lambda, >= 0. The statistic only, not a p-value.

    Raises
    ------
    RuntimeError
        If the exposure is not set.
    ValueError
        If n < 2, an exposure value is not finite, or two values coincide.
    """

    if not sample.has_exposure:
        raise RuntimeError(
            "Directional exposure not set. Call a method to generate it first."
        )

    if sample.n_sample < 2:
        raise ValueError("Need at least 2 events to compute Delta exposure.")

    # Reject incomplete exposure arrays before doing anything else: NaN
    # comparisons silently evaluate to False, so a partly-filled array
    # would slip through the duplicate check below and produce a NaN
    # statistic. This commonly happens when `inject_flare` is called and
    # the caller forgets the follow-up `assign_cumul_exposure`.
    exposure = np.asarray(sample.exposure, dtype=float)
    if not np.all(np.isfinite(exposure)):
        raise ValueError(
            "lambda_estimator: sample.exposure contains non-finite values."
        )

    # Spacings of sorted exposure values
    delta_exp = np.diff(np.sort(exposure))

    # Duplicate exposure values produce delta_exp == 0, which makes the
    # log term diverge. The spacings model assumes a continuous exposure
    # distribution, so ties indicate a quantisation issue upstream rather
    # than something we should silently regularise away.
    if np.any(delta_exp <= 0.0):
        raise ValueError(
            "lambda_estimator: duplicate (or non-increasing) exposure values "
            "detected. The spacings model requires strictly increasing exposure "
            "values; check the upstream sampling for quantisation."
        )

    # Computation of the Lambda estimator.
    # `-expm1(-x)` rather than `1 - exp(-x)`: the latter underflows to
    # exactly 0.0 once x < 2**-53, sending Lambda to +inf silently, since
    # the duplicate guard above only catches delta_exp <= 0. The two agree
    # to ~1e-12 at ordinary spacings.
    x = delta_exp * sample.expected_exposure_rate
    lambda_stat = float(-np.sum(np.log(-np.expm1(-x))))

    return lambda_stat


def lambda_estimator_bounded(exposure: np.ndarray, rate: float, mu: float) -> float:
    """
    Lambda statistic with the pooled gap CDF of a Poisson process on a
    bounded interval in place of the Exp(1) CDF.

    With E_(1) < ... < E_(n) the sorted values, r the expected number of
    values per unit of E, and x_i = r * (E_(i+1) - E_(i))::

        Lambda = - sum_{i=1}^{n-1} ln F(x_i),

        F(x) = int_0^x (mu - t) exp(-t) dt / (mu - 1 + exp(-mu))
             = [(mu - 1)(1 - exp(-x)) + x exp(-x)] / (mu - 1 + exp(-mu)),
               0 <= x <= mu.

    For a Poisson process of rate r on [0, L], with mu = r * L,
    (mu - t) exp(-t) dt is the expected number of gaps with length in
    [t, t + dt]: a gap of length t can start only in [0, mu - t], which
    suppresses long gaps relative to Exp(1). mu - 1 + exp(-mu) is the
    expected number of gaps, so F is the CDF of the gaps pooled over many
    realisations. At fixed n a gap has CDF 1 - (1 - x / mu)**n and the
    gaps are dependent, so Lambda at fixed n is not Gamma(n - 1, 1).

    Parameters
    ----------
    exposure : array-like of float
        The n values E_i, in [0, L], in any unit; finite and all different.
    rate : float
        r = mu / L, in the inverse unit of E. Then every x_i <= mu; beyond
        mu, F is not a CDF.
    mu : float
        Expected number of values on [0, L], dimensionless, > 0.

    Returns
    -------
    float
        Lambda, >= 0 (dimensionless). The statistic only, not a p-value.

    Raises
    ------
    ValueError
        If fewer than 2 values are given, a value is not finite, two values
        coincide, or the values span more than mu / rate.
    """
    exposure = np.asarray(exposure, dtype=float)
    if exposure.size < 2:
        raise ValueError(
            "lambda_estimator_bounded: need at least 2 exposure values."
        )
    # NaN comparisons evaluate to False, so the tie check below would let a
    # NaN through and return a NaN statistic.
    if not np.all(np.isfinite(exposure)):
        raise ValueError(
            "lambda_estimator_bounded: exposure contains non-finite values."
        )

    exposure = np.sort(exposure)
    gaps = np.diff(exposure)

    # As in lambda_estimator: ties send log F to -inf.
    if np.any(gaps <= 0.0):
        raise ValueError(
            "lambda_estimator_bounded: duplicate (or non-increasing) "
            "exposure values detected."
        )
    # Valid inputs lie in an interval of length mu / rate, so every x_i <= mu,
    # where F(mu) = 1; beyond mu, F is not a CDF. The tolerance absorbs the
    # rounding of rate = mu / L.
    if (exposure[-1] - exposure[0]) * rate > mu * (1.0 + 1e-9):
        raise ValueError(
            "lambda_estimator_bounded: values span more than mu / rate."
        )

    x = gaps * rate
    # -expm1(-x) rather than 1 - exp(-x), as in lambda_estimator.
    cdf = ((mu - 1.0) * -np.expm1(-x) + x * np.exp(-x)) / (mu - 1.0 + np.exp(-mu))
    return float(-np.sum(np.log(cdf)))

# --------------------------------------------------------------------------------
# Fisher's method
# --------------------------------------------------------------------------------

def fisher_statistic(p_values: float | np.ndarray) -> float:
    """
    Fisher's combined test statistic from independent p-values.

        X = -2 * sum_i ln(p_i)

    Under the global null hypothesis (all p-values uniform on [0, 1] and
    mutually independent), ``X`` follows a chi-squared distribution with
    ``2 * k`` degrees of freedom, where ``k`` is the number of p-values.

    Parameters
    ----------
    p_values : float or array-like
        Independent one-sided p-values, each in ``[0, 1]``.

    Returns
    -------
    float
        The combined statistic ``X``.

    Notes
    -----
    A p-value of exactly ``0`` yields ``X = +inf`` (and hence a combined
    significance of infinity).
    """
    p = _validate_p_values(p_values)
    return float(-2.0 * np.sum(np.log(p)))


def fisher_logsf(p_values: float | np.ndarray) -> float:
    """
    Log of the combined upper-tail p-value from Fisher's method.

        log P(X >= X_obs) = chi2.logsf(X_obs, df = 2 * k)

    Working in log space avoids underflow when the combined p-value is tiny,
    which is the regime of interest for a detection. Use :func:`fisher_sf`
    if you need the p-value on a linear scale.
    """
    p = _validate_p_values(p_values)
    X = float(-2.0 * np.sum(np.log(p)))
    return float(scp.chi2.logsf(X, df=2 * p.size))


def fisher_sf(p_values: float | np.ndarray) -> float:
    """
    Combined upper-tail p-value from Fisher's method, ``P(X >= X_obs)``.

    Computed as ``exp(fisher_logsf(...))`` for numerical consistency. This
    underflows to ``0.0`` for very significant combinations; prefer
    :func:`fisher_logsf` or :func:`fisher_sigma` in that regime.
    """
    return float(np.exp(fisher_logsf(p_values)))


def fisher_sigma(p_values: float | np.ndarray) -> float:
    """
    One-sided Gaussian-equivalent significance of Fisher's combined p-value.

    The significance is derived from the log survival function via
    ``scipy.special.ndtri_exp``, so it stays accurate deep into the tail
    (well beyond where ``fisher_sf`` would underflow to zero).
    """
    logp = fisher_logsf(p_values)
    return float(-scs.ndtri_exp(logp))


def fisher_equal_pvalue(sigma: float | np.ndarray, n_trials: int) -> float | np.ndarray:
    """
    Common per-trial p-value that yields a target Fisher significance.

    Inverts :func:`fisher_sigma` for the special case of ``n_trials`` equal
    p-values. Using the Gaussian (large-df) approximation to the chi-squared
    tail, the combined statistic at significance ``sigma`` is

        X = -2 * sum_i ln(p_i) = 2 * n_trials + 2 * sigma * sqrt(n_trials),

    so the product of the p-values is ``exp(-n_trials - sigma*sqrt(n_trials))``.
    Setting all p-values equal (``prod p_i = p**n_trials``) gives

        p = exp(-1 - sigma / sqrt(n_trials)).

    Parameters
    ----------
    sigma : float or array-like
        Target one-sided Gaussian-equivalent significance.
    n_trials : int
        Number of independent experiments (p-values) being combined; >= 1.

    Returns
    -------
    float or numpy.ndarray
        Per-trial p-value reproducing ``sigma`` when shared by all trials.

    Notes
    -----
    This relies on the asymptotic normal approximation of the
    ``chi2(2*n_trials)`` tail and is therefore approximate; it is meant for
    quick sensitivity/threshold estimates rather than exact inversion. For an
    exact common p-value, solve ``fisher_sigma([p]*n_trials) == sigma``
    numerically.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")

    sigma = np.asarray(sigma, dtype=float)
    p = np.exp(-1.0 - sigma / np.sqrt(n_trials))

    return float(p) if p.ndim == 0 else p

def fisher_equal_sigma(sigma: float | np.ndarray, n_trials: int) -> float | np.ndarray:
    """
    Common per-trial significance that yields a target Fisher significance.

    Companion of :func:`fisher_equal_pvalue` expressed in Gaussian-equivalent
    significance instead of p-value: it returns the one-sided significance
    each of ``n_trials`` independent experiments must reach (assuming they all
    share the same value) for their Fisher combination to reach the target
    ``sigma``. It is simply ``pvalue_to_sigma(fisher_equal_pvalue(...))``.

    Parameters
    ----------
    sigma : float or array-like
        Target combined one-sided Gaussian-equivalent significance.
    n_trials : int
        Number of independent experiments (p-values) being combined; >= 1.

    Returns
    -------
    float or numpy.ndarray
        Per-trial significance reproducing the target ``sigma`` when shared by
        all trials.

    Notes
    -----
    Inherits the asymptotic normal approximation of the ``chi2(2*n_trials)``
    tail used by :func:`fisher_equal_pvalue`; see its notes.
    """
    return pvalue_to_sigma(fisher_equal_pvalue(sigma, n_trials))

# --------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------

def _validate_p_values(p_values) -> np.ndarray:
    """
    Validate a set of p-values and return them as a float array.

    The input shape is preserved (scalars become 0-d arrays). Raises if the
    input is empty or holds non-finite values, or if any value falls outside
    the ``[0, 1]`` interval.
    """
    p = np.asarray(p_values, dtype=float)

    if p.size == 0:
        raise ValueError("At least one p-value is required.")
    if not np.all(np.isfinite(p)):
        raise ValueError("p-values must be finite.")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p-values must lie within the [0, 1] interval.")

    return p

def pvalue_to_sigma(p):
    """
    Convert one-sided p-values to Gaussian-equivalent significances.

    Parameters
    ----------
    p : float or array-like
        One-sided p-value(s), in the interval [0, 1].

    Returns
    -------
    sigma : float or ndarray
        Gaussian-equivalent significance/significances. Finite: p = 0 and
        p = 1 are clipped, giving about +37.5 and -8.2.
    """
    p = _validate_p_values(p)

    # Clip so that p = 0 and p = 1 give finite values. The upper bound is
    # the largest double below 1: 1 - tiny would round to 1.
    p = np.clip(p, np.finfo(float).tiny, np.nextafter(1.0, 0.0))

    return scp.norm.isf(p)

def sigma_to_pvalue(sigma):
    """
    Convert one-sided Gaussian-equivalent significances to p-values.

    Parameters
    ----------
    sigma : float or array-like
        Gaussian-equivalent significance/significances.

    Returns
    -------
    p : float or ndarray
        One-sided p-value(s).
    """
    sigma = np.asarray(sigma, dtype=float)
    return scp.norm.sf(sigma)

def poisson_mid_pvalue(n_obs: np.ndarray, mu: float) -> np.ndarray:
    """Right-tail mid-p value from a Poisson counting test.

    p_mid = P(N > n_obs) + 0.5 * P(N = n_obs)  under N ~ Poisson(mu).

    Parameters
    ----------
    n_obs : float or array-like
        Observed count(s).
    mu : float
        Poisson mean parameter under the null hypothesis.

    Returns
    -------
    p_mid : float or ndarray
        Mid-p value(s).
    """
    n_obs = np.asarray(n_obs, dtype=float)
    return scp.poisson.sf(n_obs, mu) + 0.5 * scp.poisson.pmf(n_obs, mu)

def poisson_mid_sigma(n_obs: np.ndarray, mu: float) -> np.ndarray:
    """Gaussian-equivalent significance from a Poisson counting test.

    The p-value is computed using the mid-p prescription for the
    right-tail probability under N ~ Poisson(mu):

        p_mid = P(N > n_obs) + 0.5 * P(N = n_obs)

    This reduces the conservatism of the exact discrete Poisson test
    and yields smoother significance behaviour at low counts.

    Parameters
    ----------
    n_obs : float or array-like
        Observed count(s).
    mu : float
        Poisson mean parameter under the null hypothesis.

    Returns
    -------
    sigma : float or ndarray
        Gaussian-equivalent significance(s).
    """
    return pvalue_to_sigma(poisson_mid_pvalue(n_obs, mu))

# --------------------------------------------------------------------------------
# Empirical (Monte-Carlo based) p-values
# --------------------------------------------------------------------------------

def empirical_pvalue(null_estimators: np.ndarray, estimators: np.ndarray) -> np.ndarray:
    """
    Empirical upper-tail p-values of ``estimators`` against a null sample::

        p(x) = (1 + #{null >= x}) / (1 + N_null)

    Large values are extreme. If x follows the same law as the N_null null
    values and is independent of them, P(p <= alpha) <= alpha for every
    alpha. p is never 0: its smallest value is 1 / (1 + N_null). x must not
    be one of the null values itself, or it is counted twice.

    Parameters
    ----------
    null_estimators : np.ndarray
        1-D array of estimator values obtained under the null hypothesis
        (e.g. isotropy).
    estimators : np.ndarray
        1-D array of estimator values for which p-values are to be computed,
        independent of ``null_estimators``.

    Returns
    -------
    np.ndarray
        Empirical p-values for ``estimators``.
    """
    null_estimators = np.asarray(null_estimators, dtype=float)
    estimators = np.asarray(estimators, dtype=float)

    if null_estimators.ndim != 1:
        raise ValueError("null_estimators must be a 1D array.")
    if estimators.ndim != 1:
        raise ValueError("estimators must be a 1D array.")
    if len(null_estimators) == 0:
        raise ValueError("null_estimators must not be empty.")
    # np.sort puts NaN last, so a NaN estimator would count no null value
    # above it and get the smallest p-value.
    if np.any(np.isnan(null_estimators)) or np.any(np.isnan(estimators)):
        raise ValueError("empirical_pvalue: NaN in the input.")

    null_sorted = np.sort(null_estimators)

    # Number of null values >= each estimator
    counts = len(null_sorted) - np.searchsorted(null_sorted, estimators, side="left")

    return (1.0 + counts) / (1.0 + len(null_sorted))
