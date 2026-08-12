"""
Closed-form and independent-algorithm verification for estimators no library implements.

Why this file exists
--------------------
`tests/test_fin_oracle.py` checks everything numpy and scipy can express. That left
a set with no external oracle at all: the drawdown family, EWMA, the KDE mode, the
Hill tail index, model-free implied variance, the Breeden-Litzenberger density, and
the lower-partial-moment family. Those were pinned only by tests I wrote from the
same understanding that produced the code — exactly the evidence class that failed
on the moment standardization bug.

Three substitutes for a missing oracle, in descending order of strength:

  1. **Closed-form population values.** Derive the true answer analytically for a
     distribution with known moments and check convergence. Independent because the
     derivation does not reuse the implementation.
  2. **A different algorithm for the same quantity.** Max drawdown computed by an
     O(n^2) scan over all (peak, trough) pairs is a genuinely separate route to the
     same number than the O(n) running-peak version.
  3. **Convergence to a known limit.** Model-free implied variance must approach
     sigma^2 as the strike strip densifies, because a constant-volatility world is
     a special case any model-free measure has to reproduce.

The Gaussian closed forms used below, derived rather than recalled:

    LPM_2(tau) = E[((tau - X)^+)^2]
               = ((tau-mu)^2 + s^2) * Phi(d) + (tau-mu) * s * phi(d),  d = (tau-mu)/s

    E[(X - tau)^+] = (mu-tau) Phi((mu-tau)/s) + s phi((mu-tau)/s)
    E[(tau - X)^+] = (tau-mu) Phi((tau-mu)/s) + s phi((tau-mu)/s)

At tau = mu = 0 the first reduces to s^2/2, which is the "semivariance is half the
variance for symmetric data" identity already tested elsewhere -- a useful
consistency check on the derivation itself.
"""

from __future__ import annotations

import math

import pytest

from fin import implied as I
from fin import stats as S

# ---------------------------------------------------------------------------
# Deterministic sampling: exact quantiles of the target distribution.
# No RNG, so these tests cannot flake, and the "sample" moments converge to the
# population values far faster than random draws would.
# ---------------------------------------------------------------------------


def _normal(n: int, mu: float = 0.0, sd: float = 1.0) -> list[float]:
    return [mu + sd * S._norm_ppf((i + 0.5) / n) for i in range(n)]


def _lcg(seed: int, n: int) -> list[float]:
    out, s = [], seed
    for _ in range(n):
        s = (1103515245 * s + 12345) % (2**31)
        out.append(s / (2**31) - 0.5)
    return out


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _lpm2_closed(mu: float, sd: float, tau: float) -> float:
    m = tau - mu
    d = m / sd
    return (m * m + sd * sd) * _Phi(d) + m * sd * _phi(d)


def _call_expectation(mu: float, sd: float, tau: float) -> float:
    d = (mu - tau) / sd
    return (mu - tau) * _Phi(d) + sd * _phi(d)


def _put_expectation(mu: float, sd: float, tau: float) -> float:
    d = (tau - mu) / sd
    return (tau - mu) * _Phi(d) + sd * _phi(d)


# ---------------------------------------------------------------------------
# Lower partial moments -- the Sortino / semivariance family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mu,sd,tau",
    [(0.0, 1.0, 0.0), (0.01, 0.02, 0.0), (0.0, 1.0, 0.5), (-0.005, 0.03, 0.01)],
)
def test_lpm2_matches_gaussian_closed_form(mu, sd, tau):
    x = _normal(400_000, mu, sd)
    assert abs(S.lower_partial_moment(x, tau, 2) - _lpm2_closed(mu, sd, tau)) < 5e-3 * max(
        1.0, abs(_lpm2_closed(mu, sd, tau))
    )


def test_lpm2_closed_form_reduces_to_half_variance_at_the_mean():
    """Sanity check on the DERIVATION, not the implementation."""
    assert abs(_lpm2_closed(0.0, 1.0, 0.0) - 0.5) < 1e-15
    assert abs(_lpm2_closed(0.03, 2.0, 0.03) - 2.0) < 1e-15  # s^2/2 = 2


def test_downside_deviation_matches_closed_form():
    mu, sd, tau = 0.01, 0.02, 0.0
    x = _normal(400_000, mu, sd)
    ref = math.sqrt(_lpm2_closed(mu, sd, tau))
    assert abs(S.downside_deviation(x, tau) - ref) < 5e-3 * ref


def test_sortino_matches_closed_form():
    mu, sd, tau = 0.01, 0.02, 0.0
    x = _normal(400_000, mu, sd)
    ref = (mu - tau) / math.sqrt(_lpm2_closed(mu, sd, tau))
    assert abs(S.sortino_ratio(x, tau) - ref) < 5e-3 * ref


@pytest.mark.parametrize("mu,tau", [(0.01, 0.0), (0.0, 0.0), (0.005, 0.01)])
def test_omega_matches_gaussian_closed_form(mu, tau):
    sd = 0.02 if mu else 1.0
    x = _normal(200_000, mu, sd)
    ref = _call_expectation(mu, sd, tau) / _put_expectation(mu, sd, tau)
    assert abs(S.omega_ratio(x, tau) - ref) < 5e-3 * max(1.0, ref)


def test_omega_is_one_at_the_median_of_symmetric_data():
    assert abs(S.omega_ratio(_normal(200_000), 0.0) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Drawdown family -- verified by a different algorithm
# ---------------------------------------------------------------------------


def _drawdown_series_bruteforce(r: list[float]) -> list[float]:
    """
    O(n^2): for each t, rescan the whole prefix for the running peak.

    Deliberately not the O(n) incremental form the implementation uses. If both
    were written the same way, agreement would prove nothing.
    """
    cum, c = [], 1.0
    for v in r:
        c *= 1.0 + v
        cum.append(c)
    out = []
    for j in range(len(cum)):
        peak = max([1.0] + cum[: j + 1])
        out.append((peak - cum[j]) / peak)
    return out


@pytest.mark.parametrize("seed", [11, 23, 47, 101])
def test_max_drawdown_matches_bruteforce(seed):
    r = [0.0005 + 0.02 * v for v in _lcg(seed, 220)]
    assert abs(S.max_drawdown(r) - max(_drawdown_series_bruteforce(r))) < 1e-12


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_ulcer_index_matches_bruteforce(seed):
    r = [0.0003 + 0.018 * v for v in _lcg(seed, 300)]
    dd = _drawdown_series_bruteforce(r)
    ref = math.sqrt(sum(d * d for d in dd) / len(dd))
    assert abs(S.ulcer_index(r) - ref) < 1e-12


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_pain_index_matches_bruteforce(seed):
    r = [0.0003 + 0.018 * v for v in _lcg(seed, 300)]
    dd = _drawdown_series_bruteforce(r)
    assert abs(S.pain_index(r) - sum(dd) / len(dd)) < 1e-12


def test_max_drawdown_exact_two_step_case():
    """+50% then -40%: peak 1.5, trough 0.9, drawdown = 0.6/1.5 = 40%."""
    assert abs(S.max_drawdown([0.5, -0.4]) - 0.4) < 1e-15


def test_calmar_is_the_composition_of_its_parts():
    r = [0.0005 + 0.02 * v for v in _lcg(7, 260)]
    ref = S.geometric_mean(r) * 252.0 / S.max_drawdown(r)
    assert abs(S.calmar_ratio(r, 252.0) - ref) < 1e-12


# ---------------------------------------------------------------------------
# EWMA -- recursion vs the fully expanded weighted sum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lam", [0.90, 0.94, 0.97])
def test_ewma_recursion_equals_expanded_weighted_sum(lam):
    """
    sigma^2_n = lambda^n * sigma^2_0 + (1-lambda) * sum_i lambda^(n-1-i) r_i^2.

    A closed form for what the recursion accumulates, so an off-by-one in the
    weighting or a misplaced (1-lambda) shows up immediately.
    """
    r = [0.015 * v for v in _lcg(5, 500)]
    n = len(r)
    var0 = S.sample_variance(r)
    expanded = lam**n * var0 + (1 - lam) * sum(lam ** (n - 1 - i) * r[i] ** 2 for i in range(n))
    assert abs(S.ewma_variance(r, lam) - expanded) < 1e-12 * max(1.0, expanded)


def test_ewma_weights_sum_to_one_in_the_limit():
    """(1-lambda) * sum_{i=0}^inf lambda^i = 1, so a constant series is a fixed point."""
    r = [0.01] * 5000
    assert abs(S.ewma_variance(r, 0.94) - 0.0001) < 1e-9


# ---------------------------------------------------------------------------
# Hill tail index -- exact Pareto quantiles have a known alpha
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [2.0, 3.0, 4.0, 5.0])
def test_hill_recovers_the_pareto_tail_index(alpha):
    """
    Losses drawn from the exact inverse CDF of Pareto(alpha), so the true tail
    index is known by construction rather than estimated.
    """
    n = 20_000
    losses = [-((1.0 - (i + 0.5) / n) ** (-1.0 / alpha)) for i in range(n)]
    assert abs(S.hill_tail_index(losses, k=2000) - alpha) < 0.05 * alpha


def test_hill_is_insensitive_to_k_on_exact_pareto_data():
    """
    Worth pinning because it corrects a natural misreading of the docstring. Hill is
    documented as "notoriously sensitive to k" -- but on data that is Pareto
    *everywhere*, every choice of k sits in the tail, so every choice is right. The
    sensitivity is a property of real data, not of the estimator in isolation.
    """
    n = 20_000
    losses = [-((1.0 - (i + 0.5) / n) ** (-1.0 / 3.0)) for i in range(n)]
    for k in (200, 1000, 4000, 8000):
        assert abs(S.hill_tail_index(losses, k=k) - 3.0) < 0.05


def test_hill_is_sensitive_to_k_when_only_the_tail_is_pareto():
    """
    The documented weakness, demonstrated on data shaped like real returns: a
    Gaussian body with a Pareto tail grafted on.

    A small k stays inside the genuine power-law region and recovers alpha. A large
    k reaches down into the Gaussian body, which has no power-law tail at all, and
    the estimate degrades badly. That is the practical hazard -- the analyst picks
    k, and the answer moves.
    """
    n, alpha, tail_frac = 20_000, 3.0, 0.05
    n_tail = int(n * tail_frac)
    body = [-abs(S._norm_ppf((i + 0.5) / (n - n_tail))) for i in range(n - n_tail)]
    tail = [-((1.0 - (i + 0.5) / n_tail) ** (-1.0 / alpha)) - 2.0 for i in range(n_tail)]
    losses = body + tail

    in_tail = S.hill_tail_index(losses, k=int(n_tail * 0.5))
    past_tail = S.hill_tail_index(losses, k=int(n * 0.5))
    assert abs(in_tail - past_tail) > 0.5, (
        f"k inside the tail gave {in_tail:.3f}, k reaching into the body gave "
        f"{past_tail:.3f} -- these should differ materially"
    )


# ---------------------------------------------------------------------------
# Breeden-Litzenberger -- moments against the exact lognormal
# ---------------------------------------------------------------------------


def _bs_strip(S0=100.0, T=1.0, r=0.05, sig=0.25, lo=1.0, hi=600.0, step=0.5):
    ks = [lo + i * step for i in range(int((hi - lo) / step) + 1)]
    return ks, [I.bs_price(S0, k, T, r, sig) for k in ks]


def test_rnd_integrates_to_one():
    ks, px = _bs_strip()
    assert abs(I.breeden_litzenberger(ks, px, 1.0, 0.05).integral() - 1.0) < 5e-3


def test_rnd_mean_is_the_forward():
    """Under Q the expected terminal price is S e^{rT}, by no-arbitrage."""
    S0, T, r = 100.0, 1.0, 0.05
    ks, px = _bs_strip(S0, T, r)
    rnd = I.breeden_litzenberger(ks, px, T, r)
    assert abs(rnd.implied_mean() - S0 * math.exp(r * T)) < 5e-3 * S0 * math.exp(r * T)


def test_rnd_variance_matches_the_exact_lognormal():
    """
    Var[S_T] = (S e^{rT})^2 (e^{sigma^2 T} - 1) under Q.

    Tolerance is looser than the mean because the second moment weights the tails
    more heavily, and the strike strip is necessarily truncated.
    """
    S0, T, r, sig = 100.0, 1.0, 0.05, 0.25
    ks, px = _bs_strip(S0, T, r, sig)
    rnd = I.breeden_litzenberger(ks, px, T, r)
    exact = (S0 * math.exp(r * T)) ** 2 * (math.exp(sig * sig * T) - 1)
    assert abs(rnd.implied_variance() - exact) < 2e-2 * exact


# ---------------------------------------------------------------------------
# Model-free implied variance -- convergence to a known limit
# ---------------------------------------------------------------------------


def test_mfiv_converges_to_sigma_squared_as_the_strip_densifies():
    """
    A constant-volatility world is a special case any model-free variance measure
    must reproduce. Convergence is the check: a formula with a wrong coefficient
    would sit at a stable but wrong value rather than tightening.
    """
    S0, T, r, sig = 100.0, 1.0, 0.05, 0.25
    F = S0 * math.exp(r * T)
    errors = []
    for step, lo, hi in [(2.0, 20.0, 300.0), (1.0, 10.0, 400.0), (0.5, 5.0, 500.0)]:
        ks = [lo + i * step for i in range(int((hi - lo) / step) + 1)]
        otm = [I.bs_price(S0, k, T, r, sig, is_call=(k >= F)) for k in ks]
        mfiv = I.model_free_implied_variance(F, ks, otm, T, r)
        errors.append(abs(mfiv - sig * sig) / (sig * sig))
    assert errors[-1] < 1e-3, f"did not converge: {errors}"
    assert errors[-1] < errors[0], f"error did not shrink with the strip: {errors}"


# ---------------------------------------------------------------------------
# Cornish-Fisher -- must degenerate to Gaussian
# ---------------------------------------------------------------------------


def test_cornish_fisher_reduces_to_gaussian_when_skew_and_kurtosis_vanish():
    """
    Every correction term carries a factor of S or K, so on symmetric mesokurtic
    data the expansion must return the plain Gaussian quantile. A sign error in any
    term would show up here.
    """
    g = _normal(200_000)
    assert abs(S.var_cornish_fisher(g, 0.99) - S.var_parametric(g, 0.99)) < 2e-3


def test_cornish_fisher_widens_the_tail_on_negative_skew():
    g = _normal(20_000)
    skewed = [v * 3.0 if v < -1.5 else v for v in g]
    assert S.var_cornish_fisher(skewed, 0.99) > S.var_parametric(skewed, 0.99)


# ---------------------------------------------------------------------------
# Newey-West -- explicit Bartlett sum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0, 1, 3, 5, 10])
def test_newey_west_matches_explicit_bartlett_sum(q):
    r = [0.01 * v for v in _lcg(13, 400)]
    n = len(r)
    m = sum(r) / n
    g = [sum((r[t] - m) * (r[t - L] - m) for t in range(L, n)) / n for L in range(q + 1)]
    ref = (g[0] + 2 * sum((1 - L / (q + 1)) * g[L] for L in range(1, q + 1))) * n / (n - 1)
    assert abs(S.newey_west_variance(r, q) - ref) < 1e-12 * max(1.0, abs(ref))


def test_newey_west_at_zero_lags_is_the_sample_variance():
    r = [0.01 * v for v in _lcg(17, 300)]
    assert abs(S.newey_west_variance(r, 0) - S.sample_variance(r)) < 1e-9


# ---------------------------------------------------------------------------
# Shrinkage -- exact convex combination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [0.0, 0.25, 0.5, 1.0])
def test_shrinkage_is_an_exact_convex_combination(delta):
    """Sigma* = delta F + (1-delta) S, verified entry by entry against the target."""
    cov = [[0.04, 0.018, 0.004], [0.018, 0.09, 0.012], [0.004, 0.012, 0.01]]
    out = S.ledoit_wolf_shrinkage(cov, delta)
    # Reconstruct the constant-correlation target independently.
    var = [cov[i][i] for i in range(3)]
    corrs = [
        cov[i][j] / math.sqrt(var[i] * var[j]) for i in range(3) for j in range(i + 1, 3)
    ]
    rbar = sum(corrs) / len(corrs)
    for i in range(3):
        for j in range(3):
            target = var[i] if i == j else rbar * math.sqrt(var[i] * var[j])
            assert abs(out[i][j] - (delta * target + (1 - delta) * cov[i][j])) < 1e-14
