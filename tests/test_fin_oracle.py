"""
Cross-verification against numpy and scipy — INDEPENDENT implementations.

Why this file exists
--------------------
REFERENCES.md section 5 names the structural weakness of this project's testing:
most estimator formulas were written from recall and pinned by tests written by
the same author at the same time. A formula and a test built from the same
misremembering agree with each other and are both wrong.

That is not hypothetical. It happened. `skewness` and `kurtosis` standardized by
the Bessel-corrected (n-1) standard deviation, but higher standardized moments are
DEFINED on population central moments. Kurtosis was ~14% off at n=100, Jarque-Bera
~29% off, and the whole suite passed — because the hand-written Gaussian tolerance
(0.05) was wider than the bias (0.06), and the numpy cross-check reproduced the
same wrong convention in its own reference.

An oracle from a different codebase, written by different people, does not share
the misremembering. That is the only thing that catches this class of error.

Why these are skipped rather than required
------------------------------------------
`fin/` is stdlib-only by design, and that is a real property worth keeping: the
guarantee should not rest on a numerical library's version-dependent behaviour.
So numpy and scipy are DEV dependencies used as oracles, not runtime ones. These
tests skip cleanly where they are absent and run in any environment that has them.

Tolerances are deliberately tight (1e-9 relative or better). A loose tolerance in
an oracle test defeats its purpose: the bug this file was written in response to
survived a 0.05 tolerance for its entire life.
"""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy", reason="numpy is a dev-only oracle dependency")
sps = pytest.importorskip("scipy.stats", reason="scipy is a dev-only oracle dependency")

from fin import implied as I  # noqa: E402
from fin import linalg as LA  # noqa: E402
from fin import stats as S  # noqa: E402

RTOL = 1e-9


def _close(a: float, b: float, rtol: float = RTOL) -> bool:
    return abs(a - b) <= rtol * max(1.0, abs(b))


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(12345)
    return rng.normal(0.001, 0.02, 500)


@pytest.fixture(scope="module")
def sample2():
    rng = np.random.default_rng(54321)
    return rng.normal(0.0008, 0.015, 500)


# ---------------------------------------------------------------------------
# First and second moments
# ---------------------------------------------------------------------------


def test_mean_matches_numpy(sample):
    assert _close(S.arithmetic_mean(list(sample)), float(np.mean(sample)))


def test_sample_variance_matches_numpy_ddof1(sample):
    assert _close(S.sample_variance(list(sample)), float(np.var(sample, ddof=1)))


def test_population_variance_matches_numpy_ddof0(sample):
    assert _close(S.population_variance(list(sample)), float(np.var(sample, ddof=0)))


def test_sample_std_matches_numpy(sample):
    assert _close(S.sample_std(list(sample)), float(np.std(sample, ddof=1)))


def test_median_matches_numpy(sample):
    assert _close(S.median(list(sample)), float(np.median(sample)))


def test_covariance_matches_numpy(sample, sample2):
    ref = float(np.cov(sample, sample2, ddof=1)[0, 1])
    assert _close(S.covariance(list(sample), list(sample2)), ref)


def test_correlation_matches_numpy(sample, sample2):
    ref = float(np.corrcoef(sample, sample2)[0, 1])
    assert _close(S.pearson_correlation(list(sample), list(sample2)), ref)


def test_mean_absolute_deviation_matches_numpy(sample):
    ref = float(np.mean(np.abs(sample - np.mean(sample))))
    assert _close(S.mean_absolute_deviation(list(sample)), ref)


# ---------------------------------------------------------------------------
# Quantiles -- the definition matters most in the tail, which is where VaR lives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
def test_quantile_matches_numpy_type7(sample, q):
    """
    Nine quantile definitions are in common use and they disagree in the tail.
    This pins ours to numpy's default (type 7), which is what the docstring claims.
    """
    assert _close(S._quantile(list(sample), q), float(np.quantile(sample, q)))


def test_iqr_matches_numpy(sample):
    ref = float(np.quantile(sample, 0.75) - np.quantile(sample, 0.25))
    assert _close(S.interquartile_range(list(sample)), ref)


# ---------------------------------------------------------------------------
# Higher moments -- the family that was wrong
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [100, 800, 5000])
@pytest.mark.parametrize("dist", ["normal", "t3", "lognormal", "uniform"])
def test_skewness_raw_matches_scipy(n, dist):
    """
    g1 = m3 / m2^(3/2) on POPULATION central moments.

    Standardizing by the n-1 standard deviation instead inflates this by
    (n/(n-1))^(3/2). Small, but it propagates into Jarque-Bera and Cornish-Fisher.
    """
    d = _draw(dist, n)
    assert _close(S.skewness(list(d), adjusted=False), float(sps.skew(d)))


@pytest.mark.parametrize("n", [100, 800, 5000])
@pytest.mark.parametrize("dist", ["normal", "t3", "lognormal", "uniform"])
def test_skewness_adjusted_matches_scipy(n, dist):
    """G1 = sqrt(n(n-1))/(n-2) * g1 -- Excel's SKEW and scipy's bias=False."""
    d = _draw(dist, n)
    assert _close(S.skewness(list(d)), float(sps.skew(d, bias=False)))


@pytest.mark.parametrize("n", [100, 800, 5000])
@pytest.mark.parametrize("dist", ["normal", "t3", "lognormal", "uniform"])
def test_excess_kurtosis_matches_scipy(n, dist):
    """
    The one that was most wrong: ~14% off at n=100, and the suite passed anyway
    because the Gaussian tolerance (0.05) exceeded the bias (0.06).
    """
    d = _draw(dist, n)
    assert _close(S.kurtosis(list(d)), float(sps.kurtosis(d)))


@pytest.mark.parametrize("n", [100, 800, 5000])
@pytest.mark.parametrize("dist", ["normal", "t3", "lognormal"])
def test_adjusted_kurtosis_matches_scipy(n, dist):
    d = _draw(dist, n)
    assert _close(S.kurtosis(list(d), adjusted=True), float(sps.kurtosis(d, bias=False)))


def test_non_excess_kurtosis_is_excess_plus_three(sample):
    dl = list(sample)
    assert _close(S.kurtosis(dl, excess=False), S.kurtosis(dl, excess=True) + 3.0, 1e-12)


@pytest.mark.parametrize("n", [100, 800, 5000])
@pytest.mark.parametrize("dist", ["normal", "t3", "lognormal", "uniform"])
def test_jarque_bera_matches_scipy(n, dist):
    """
    JB = n/6 (g1^2 + g2^2/4) on RAW population moments. Feeding bias-corrected or
    n-1-standardized moments in inflates the statistic and over-rejects normality.
    """
    d = _draw(dist, n)
    assert _close(S.jarque_bera(list(d)), float(sps.jarque_bera(d).statistic))


def _draw(dist: str, n: int):
    rng = np.random.default_rng(hash((dist, n)) % (2**32))
    return {
        "normal": lambda: rng.normal(0, 1, n),
        "t3": lambda: rng.standard_t(3, n),
        "lognormal": lambda: rng.lognormal(0, 0.5, n),
        "uniform": lambda: rng.uniform(-1, 1, n),
    }[dist]()


# ---------------------------------------------------------------------------
# Rank correlation and regression
# ---------------------------------------------------------------------------


def test_spearman_matches_scipy(sample, sample2):
    ref = float(sps.spearmanr(sample, sample2).statistic)
    assert _close(S.spearman_correlation(list(sample), list(sample2)), ref)


def test_kendall_tau_matches_scipy(sample, sample2):
    a, b = list(sample[:120]), list(sample2[:120])
    assert _close(S.kendall_tau(a, b), float(sps.kendalltau(a, b).statistic))


def test_beta_matches_numpy(sample, sample2):
    ref = float(np.cov(sample, sample2, ddof=1)[0, 1] / np.var(sample2, ddof=1))
    assert _close(S.beta_ols(list(sample), list(sample2)), ref)


def test_autocorrelation_matches_manual_numpy(sample):
    x = sample
    m = x.mean()
    ref = float(np.sum((x[1:] - m) * (x[:-1] - m)) / np.sum((x - m) ** 2))
    assert _close(S.autocorrelation(list(x), 1), ref)


def test_ols_matches_numpy_lstsq():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(200, 3))
    y = 3.0 + X @ np.array([1.5, -2.0, 0.5]) + rng.normal(0, 0.1, 200)
    fit = LA.ols(X.tolist(), y.tolist())
    D = np.hstack([np.ones((200, 1)), X])
    ref, *_ = np.linalg.lstsq(D, y, rcond=None)
    assert _close(fit.intercept, float(ref[0]))
    for j in range(3):
        assert _close(fit.coefficients[j], float(ref[j + 1]))


def test_ols_r_squared_matches_numpy():
    rng = np.random.default_rng(101)
    X = rng.normal(size=(150, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + rng.normal(0, 0.5, 150)
    fit = LA.ols(X.tolist(), y.tolist())
    D = np.hstack([np.ones((150, 1)), X])
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    ss_res = float(np.sum((y - D @ beta) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    assert _close(fit.r_squared, 1 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# Eigendecomposition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5, 8, 12])
def test_eigenvalues_match_numpy(n):
    rng = np.random.default_rng(n * 17)
    M = rng.normal(size=(n, n))
    M = (M + M.T) / 2
    mine, _ = LA.jacobi_eigen(M.tolist())
    ref = sorted(np.linalg.eigvalsh(M).tolist(), reverse=True)
    for a, b in zip(mine, ref):
        assert abs(a - b) < 1e-9


def test_eigenvectors_match_numpy_up_to_sign():
    rng = np.random.default_rng(5)
    M = rng.normal(size=(6, 6))
    M = (M + M.T) / 2
    vals, vecs = LA.jacobi_eigen(M.tolist())
    ref_vals, ref_vecs = np.linalg.eigh(M)
    order = np.argsort(ref_vals)[::-1]
    for k in range(6):
        mine = np.array([vecs[i][k] for i in range(6)])
        ref = ref_vecs[:, order[k]]
        # Eigenvector sign is arbitrary; compare |cos| between the directions.
        assert abs(abs(float(mine @ ref)) - 1.0) < 1e-8


def test_condition_number_matches_numpy():
    rng = np.random.default_rng(21)
    M = rng.normal(size=(5, 5))
    M = M @ M.T + 0.5 * np.eye(5)  # symmetric positive definite
    ref = float(np.linalg.cond(M))
    assert abs(LA.condition_number(M.tolist()) - ref) < 1e-6 * ref


# ---------------------------------------------------------------------------
# Distributions and option pricing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [0.001, 0.01, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.99, 0.999])
def test_norm_ppf_matches_scipy(p):
    """Acklam's approximation claims ~1.15e-9 relative accuracy. Verify that."""
    assert abs(S._norm_ppf(p) - float(sps.norm.ppf(p))) < 1e-8


@pytest.mark.parametrize("x", [-4.0, -3.0, -1.96, -1.0, 0.0, 1.0, 1.96, 3.0, 4.0])
def test_norm_cdf_matches_scipy(x):
    assert _close(I.norm_cdf(x), float(sps.norm.cdf(x)), 1e-14)


@pytest.mark.parametrize("x", [-3.0, -1.0, 0.0, 1.0, 3.0])
def test_norm_pdf_matches_scipy(x):
    assert _close(I.norm_pdf(x), float(sps.norm.pdf(x)), 1e-14)


def _bs_ref(S_, K, T, r, sig, call=True, q=0.0):
    d1 = (math.log(S_ / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if call:
        return S_ * math.exp(-q * T) * sps.norm.cdf(d1) - K * math.exp(-r * T) * sps.norm.cdf(d2)
    return K * math.exp(-r * T) * sps.norm.cdf(-d2) - S_ * math.exp(-q * T) * sps.norm.cdf(-d1)


@pytest.mark.parametrize(
    "S_,K,T,r,sig,call",
    [
        (42, 40, 0.5, 0.10, 0.20, True),
        (42, 40, 0.5, 0.10, 0.20, False),
        (100, 100, 1.0, 0.05, 0.20, True),
        (100, 120, 2.0, 0.03, 0.40, True),
        (80, 100, 0.25, 0.01, 0.60, False),
        (150, 100, 1.0, 0.05, 0.25, True),
    ],
)
def test_black_scholes_matches_scipy(S_, K, T, r, sig, call):
    mine = I.bs_price(S_, K, T, r, sig, is_call=call)
    assert _close(mine, float(_bs_ref(S_, K, T, r, sig, call)), 1e-12)


def test_hull_textbook_values_are_confirmed_by_scipy():
    """
    These were `[STANDARD]` in REFERENCES.md -- recalled, not looked up, and used as
    a test fixture. An independent implementation now confirms them, so they can be
    promoted out of the audit-target list.
    """
    assert abs(float(_bs_ref(42, 40, 0.5, 0.10, 0.20, True)) - 4.7594) < 1e-4
    assert abs(float(_bs_ref(42, 40, 0.5, 0.10, 0.20, False)) - 0.8086) < 1e-4


@pytest.mark.parametrize(
    "S_,K,T,r,sig",
    [(100, 100, 1.0, 0.05, 0.20), (100, 80, 0.5, 0.03, 0.35), (100, 130, 2.0, 0.02, 0.25)],
)
def test_implied_vol_matches_scipy_brentq(S_, K, T, r, sig):
    """Our Newton+bisection hybrid vs a completely different root finder."""
    from scipy.optimize import brentq

    px = _bs_ref(S_, K, T, r, sig, True)
    ref = brentq(lambda v: _bs_ref(S_, K, T, r, v, True) - px, 1e-9, 5.0, xtol=1e-14)
    assert abs(I.implied_volatility(px, S_, K, T, r).sigma - float(ref)) < 1e-7


def test_gaussian_cvar_matches_scipy_closed_form():
    """ES for N(0,1) at confidence c is phi(z_c)/(1-c)."""
    rng = np.random.default_rng(3)
    d = list(rng.normal(0, 1, 200_000))
    for c in (0.90, 0.95, 0.99):
        z = float(sps.norm.ppf(c))
        expected = float(sps.norm.pdf(z)) / (1 - c)
        assert abs(S.cvar_historical(d, c) - expected) < 0.02
