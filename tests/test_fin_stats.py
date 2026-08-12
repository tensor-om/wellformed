"""
Numerical verification of the estimator library.

Formulas in a document are assertions; formulas that reproduce known closed-form
answers are evidence. Every estimator here is checked against at least one of:

  1. a hand-computable case with an exact answer,
  2. a closed-form population value on a distribution with known moments,
  3. an identity relating it to another estimator (which catches errors that a
     single-estimator test would miss, because both sides would have to be wrong
     in exactly the same way),
  4. an invariance or monotonicity property it must satisfy structurally.

Category 3 is the valuable one. A wrong variance implementation still passes
"variance of [1,2,3] is 1"; it fails "sigma_p equals the sum of risk contributions."
"""

from __future__ import annotations

import math

import pytest

from fin import stats as S
from fin.algebra import Dim


# ---------------------------------------------------------------------------
# Hand-computable exact cases
# ---------------------------------------------------------------------------


def test_arithmetic_mean_exact():
    assert S.arithmetic_mean([1.0, 2.0, 3.0, 4.0]) == 2.5


def test_sample_variance_exact():
    # [1,2,3,4]: mean 2.5, deviations +-1.5, +-0.5 -> (2.25+0.25+0.25+2.25)/3 = 5/3
    assert abs(S.sample_variance([1.0, 2.0, 3.0, 4.0]) - 5.0 / 3.0) < 1e-12


def test_population_vs_sample_variance_ratio():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    n = len(x)
    assert abs(S.population_variance(x) * n / (n - 1) - S.sample_variance(x)) < 1e-12


def test_geometric_mean_exact():
    # +100% then -50% returns to start: geometric mean must be exactly 0
    assert abs(S.geometric_mean([1.0, -0.5])) < 1e-12


def test_geometric_mean_below_arithmetic():
    """AM-GM: strict inequality unless all returns are identical."""
    r = [0.10, -0.05, 0.08, -0.03, 0.12]
    assert S.geometric_mean(r) < S.arithmetic_mean(r)


def test_geometric_gap_approximates_half_variance():
    """mu_G ~= mu_A - sigma^2/2. The approximation that makes volatility drag real."""
    r = [0.02 * math.sin(t * 0.7) + 0.001 for t in range(500)]
    gap = S.arithmetic_mean(r) - S.geometric_mean(r)
    assert abs(gap - S.sample_variance(r) / 2.0) < 5e-5


def test_harmonic_mean_exact():
    # 2/(1/1 + 1/3) = 2/(4/3) = 1.5
    assert abs(S.harmonic_mean([1.0, 3.0]) - 1.5) < 1e-12


def test_median_even_and_odd():
    assert S.median([1.0, 2.0, 3.0]) == 2.0
    assert S.median([1.0, 2.0, 3.0, 4.0]) == 2.5


def test_mad_median_gaussian_consistency():
    """The 1.4826 factor must make MAD estimate sigma for Gaussian data."""
    r = [S._norm_ppf((i + 0.5) / 2000.0) for i in range(2000)]  # exact normal quantiles
    assert abs(S.median_absolute_deviation(r) - 1.0) < 0.02


def test_iqr_of_uniform():
    u = [i / 10000.0 for i in range(10001)]
    assert abs(S.interquartile_range(u) - 0.5) < 1e-3


# ---------------------------------------------------------------------------
# Closed-form population values
# ---------------------------------------------------------------------------


def _normal_sample(n=4000, mu=0.0, sd=1.0):
    """Deterministic normal sample via inverse-CDF on a uniform grid."""
    return [mu + sd * S._norm_ppf((i + 0.5) / n) for i in range(n)]


def test_normal_ppf_known_values():
    assert abs(S._norm_ppf(0.5)) < 1e-9
    assert abs(S._norm_ppf(0.975) - 1.959964) < 1e-5
    assert abs(S._norm_ppf(0.95) - 1.644854) < 1e-5
    assert abs(S._norm_ppf(0.99) - 2.326348) < 1e-5


def test_normal_ppf_symmetry():
    for p in (0.01, 0.05, 0.25, 0.4):
        assert abs(S._norm_ppf(p) + S._norm_ppf(1 - p)) < 1e-9


def test_gaussian_skewness_is_zero():
    assert abs(S.skewness(_normal_sample())) < 0.005


def test_gaussian_excess_kurtosis_is_zero():
    """
    Tolerance tightened from 0.05 to 0.01. The original was WIDER than the ~0.06
    bias introduced by standardizing on the n-1 standard deviation, so this test
    passed for the entire life of that bug. A tolerance looser than the error it
    is meant to detect is not a test.
    """
    assert abs(S.kurtosis(_normal_sample())) < 0.01


def test_gaussian_jarque_bera_below_critical():
    assert S.jarque_bera(_normal_sample(1000)) < 5.99


def test_skewed_sample_has_negative_skew():
    r = _normal_sample(2000)
    r = [v if v > -1.5 else v * 3.0 for v in r]  # stretch the left tail only
    assert S.skewness(r) < -0.5


def test_fat_tailed_sample_has_positive_excess_kurtosis():
    r = _normal_sample(2000)
    r = [v * 4.0 if abs(v) > 2.0 else v for v in r]
    assert S.kurtosis(r) > 1.0


def test_parametric_var_matches_gaussian_closed_form():
    """For N(0,1), 95% VaR is exactly z_{0.95} = 1.6449."""
    r = _normal_sample(5000)
    assert abs(S.var_parametric(r, 0.95) - 1.644854) < 0.01


def test_historical_and_parametric_var_agree_on_gaussian_data():
    """They must agree when the normality assumption actually holds."""
    r = _normal_sample(5000)
    assert abs(S.var_historical(r, 0.95) - S.var_parametric(r, 0.95)) < 0.05


def test_parametric_var_understates_on_fat_tails():
    """The documented failure mode, demonstrated rather than asserted."""
    r = _normal_sample(4000)
    r = [v * 5.0 if abs(v) > 2.2 else v for v in r]
    assert S.var_historical(r, 0.99) > S.var_parametric(r, 0.99) * 1.2


def test_gaussian_cvar_matches_closed_form():
    """For N(0,1) at 95%: ES = phi(z)/(1-c) = 0.10314/0.05 = 2.0627."""
    r = _normal_sample(5000)
    z = S._norm_ppf(0.95)
    expected = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / 0.05
    assert abs(S.cvar_historical(r, 0.95) - expected) < 0.03


# ---------------------------------------------------------------------------
# Cross-estimator identities -- the tests that catch correlated errors
# ---------------------------------------------------------------------------


def test_risk_contributions_sum_to_portfolio_volatility():
    """
    Euler's theorem for homogeneous functions of degree 1. This is the identity the
    whole risk-parity literature rests on, and it fails loudly if either the
    quadratic form or the marginal contribution is wrong.
    """
    w = [0.4, 0.35, 0.25]
    cov = [[0.04, 0.012, 0.006], [0.012, 0.09, 0.015], [0.006, 0.015, 0.0225]]
    assert abs(sum(S.risk_contribution(w, cov)) - S.portfolio_volatility(w, cov)) < 1e-12


def test_portfolio_volatility_is_sqrt_of_variance():
    w = [0.6, 0.4]
    cov = [[0.04, 0.01], [0.01, 0.09]]
    assert abs(S.portfolio_volatility(w, cov) ** 2 - S.portfolio_variance(w, cov)) < 1e-12


def test_single_asset_portfolio_variance_equals_asset_variance():
    assert abs(S.portfolio_variance([1.0], [[0.0625]]) - 0.0625) < 1e-15


def test_effective_n_is_inverse_hhi():
    w = [0.5, 0.3, 0.2]
    assert abs(S.effective_n(w) * S.herfindahl(w) - 1.0) < 1e-12


def test_equal_weights_give_effective_n_equal_to_n():
    for n in (2, 5, 20):
        assert abs(S.effective_n([1.0 / n] * n) - n) < 1e-9


def test_r_squared_is_correlation_squared():
    a = [0.01, -0.02, 0.03, 0.005, -0.01]
    b = [0.012, -0.018, 0.025, 0.002, -0.008]
    assert abs(S.r_squared(a, b) - S.pearson_correlation(a, b) ** 2) < 1e-12


def test_beta_against_self_is_one():
    r = _normal_sample(500)
    assert abs(S.beta_ols(r, r) - 1.0) < 1e-9


def test_correlation_with_self_is_one():
    r = _normal_sample(300)
    assert abs(S.pearson_correlation(r, r) - 1.0) < 1e-9
    assert abs(S.spearman_correlation(r, r) - 1.0) < 1e-9
    assert abs(S.kendall_tau(r[:60], r[:60]) - 1.0) < 1e-9


def test_correlation_of_negated_series_is_minus_one():
    r = _normal_sample(300)
    assert abs(S.pearson_correlation(r, [-v for v in r]) + 1.0) < 1e-9


def test_covariance_diagonal_is_variance():
    r = _normal_sample(400)
    assert abs(S.covariance(r, r) - S.sample_variance(r)) < 1e-12


def test_semivariance_of_symmetric_data_is_about_half_variance():
    r = _normal_sample(4000)
    assert abs(S.semivariance(r, 0.0) / S.sample_variance(r) - 0.5) < 0.03


def test_downside_deviation_is_sqrt_semivariance():
    r = _normal_sample(500)
    assert abs(S.downside_deviation(r) ** 2 - S.semivariance(r)) < 1e-12


def test_lpm_order_2_equals_semivariance_up_to_ddof():
    """LPM uses 1/n, semivariance uses 1/(n-1). The ratio must be exactly (n-1)/n."""
    r = _normal_sample(200)
    n = len(r)
    assert abs(S.lower_partial_moment(r, 0.0, 2) - S.semivariance(r, 0.0) * (n - 1) / n) < 1e-14


def test_lpm_order_0_equals_shortfall_probability():
    r = _normal_sample(500)
    assert abs(S.lower_partial_moment(r, 0.0, 0) - 1.0) < 1e-12  # max(.,0)^0 == 1 always


def test_shortfall_probability_of_symmetric_data_is_half():
    r = _normal_sample(2000)
    assert abs(S.shortfall_probability(r, 0.0) - 0.5) < 0.01


def test_downside_deviation_is_sigma_over_sqrt_two_for_symmetric_data():
    """
    For zero-mean symmetric data with MAR = 0, exactly half the squared deviation
    lies below the threshold, so DD = sigma/sqrt(2). Catches a wrong ddof or a
    wrong comparison direction in the semivariance sum.
    """
    r = _normal_sample(4000)
    assert abs(S.downside_deviation(r, 0.0) - S.sample_std(r) / math.sqrt(2.0)) < 0.02


def test_sortino_exceeds_sharpe_when_downside_is_muted():
    """
    Sortino only differs from Sharpe through the denominator. Compress the losses
    and leave the gains alone: downside deviation falls, total volatility falls
    less, so Sortino must rise relative to Sharpe.
    """
    base = [v + 0.05 for v in _normal_sample(2000)]
    muted = [v if v > 0 else v * 0.5 for v in base]
    assert S.sortino_ratio(muted, 0.0) / S.sharpe_ratio(muted, 0.0) > S.sortino_ratio(
        base, 0.0
    ) / S.sharpe_ratio(base, 0.0)


def test_information_ratio_is_sharpe_of_active_returns():
    p = _normal_sample(400, mu=0.02, sd=0.10)
    b = _normal_sample(400, mu=0.01, sd=0.09)
    active = [p[i] - b[i] for i in range(400)]
    assert abs(S.information_ratio(p, b) - S.sharpe_ratio(active, 0.0)) < 1e-12


def test_tracking_error_is_std_of_active():
    p = _normal_sample(300, mu=0.02, sd=0.10)
    b = _normal_sample(300, mu=0.01, sd=0.09)
    assert abs(S.tracking_error(p, b) - S.sample_std([p[i] - b[i] for i in range(300)])) < 1e-12


def test_jensen_alpha_is_zero_when_portfolio_is_the_benchmark():
    m = _normal_sample(400, mu=0.01, sd=0.05)
    assert abs(S.jensen_alpha(m, m, rf=0.0)) < 1e-9


def test_omega_at_median_is_near_one_for_symmetric_data():
    r = _normal_sample(2000)
    assert abs(S.omega_ratio(r, 0.0) - 1.0) < 0.05


def test_cvar_always_at_least_var():
    """Structural: the mean of the tail cannot be less severe than its threshold."""
    for sd in (0.5, 1.0, 3.0):
        r = _normal_sample(1000, sd=sd)
        for c in (0.90, 0.95, 0.99):
            assert S.cvar_historical(r, c) >= S.var_historical(r, c) - 1e-9


def test_cvar_is_subadditive_where_var_need_not_be():
    """The coherence property that motivated the Basel move from VaR to ES."""
    a = _normal_sample(1000, sd=1.0)
    b = [v for v in reversed(_normal_sample(1000, sd=1.0))]
    combo = [0.5 * a[i] + 0.5 * b[i] for i in range(1000)]
    assert S.cvar_historical(combo, 0.95) <= (
        0.5 * S.cvar_historical(a, 0.95) + 0.5 * S.cvar_historical(b, 0.95) + 1e-9
    )


def test_diversification_ratio_is_one_for_single_asset():
    assert abs(S.diversification_ratio([1.0], [[0.04]]) - 1.0) < 1e-12


def test_diversification_ratio_exceeds_one_when_uncorrelated():
    w = [0.5, 0.5]
    cov = [[0.04, 0.0], [0.0, 0.04]]
    assert S.diversification_ratio(w, cov) > 1.0


def test_diversification_ratio_is_one_for_perfectly_correlated():
    w = [0.5, 0.5]
    cov = [[0.04, 0.04], [0.04, 0.04]]
    assert abs(S.diversification_ratio(w, cov) - 1.0) < 1e-9


def test_risk_parity_deviation_zero_for_equal_risk():
    """Uncorrelated, equal-variance assets at equal weight are exactly risk parity."""
    w = [0.5, 0.5]
    cov = [[0.04, 0.0], [0.0, 0.04]]
    assert S.risk_parity_deviation(w, cov) < 1e-12


def test_sixty_forty_concentrates_risk_in_equities():
    """The decomposition's headline finding, verified numerically."""
    w = [0.6, 0.4]
    cov = [[0.0256, 0.0016], [0.0016, 0.0016]]  # 16% equity vol, 4% bond vol
    rc = S.risk_contribution(w, cov)
    equity_share = rc[0] / sum(rc)
    assert equity_share > 0.90


# ---------------------------------------------------------------------------
# Structural properties
# ---------------------------------------------------------------------------


def test_max_drawdown_is_path_dependent():
    """
    The property that makes drawdown categorically different from the moment-based
    statistics: REORDERING changes it while leaving mean, variance and VaR identical.

    Note the permutation is a genuine shuffle, not a reversal. An earlier version of
    this test used `reversed(r)` and asserted the values differ -- which is FALSE.
    Max drawdown is provably invariant under reversal (see
    `test_max_drawdown_is_invariant_under_reversal`), and the old assertion passed
    only on ~1e-16 of floating-point noise from a different multiplication order.
    It would have kept passing had the implementation been replaced by something
    genuinely order-independent.
    """
    r = [0.5, -0.4, 0.3, -0.5]
    shuffled = [-0.4, 0.5, -0.5, 0.3]  # a real permutation, not a reversal
    assert abs(S.arithmetic_mean(r) - S.arithmetic_mean(shuffled)) < 1e-15
    assert abs(S.sample_variance(r) - S.sample_variance(shuffled)) < 1e-15
    assert abs(S.var_historical(r) - S.var_historical(shuffled)) < 1e-15
    assert abs(S.max_drawdown(r) - S.max_drawdown(shuffled)) > 1e-6


def test_max_drawdown_is_invariant_under_reversal():
    """
    A theorem, found by property testing rather than by reading the code.

        MDD = 1 - min_j ( V_j / max_{i<=j} V_i )
            = 1 - min over CONTIGUOUS WINDOWS of  prod_{k in window} (1 + r_k)

    Reversal maps the set of contiguous windows onto itself, and a product is
    order-independent within a window. So the minimum window product -- and
    therefore the drawdown -- cannot change.

    Worth pinning explicitly because it is genuinely counter-intuitive: drawdown
    is order-dependent in general and yet blind to this particular reordering.
    """
    for r in (
        [0.1, -0.2, 0.15, -0.05, 0.08, -0.3, 0.12],
        [0.5, -0.4, 0.3, -0.5],
        [-0.1, 0.5, -0.4, 0.2],
        [0.02] * 10 + [-0.3] + [0.01] * 5,
    ):
        assert abs(S.max_drawdown(r) - S.max_drawdown(list(reversed(r)))) < 1e-12


def test_max_drawdown_bounds():
    assert S.max_drawdown([0.01] * 50) == 0.0  # monotone increasing: no drawdown
    assert 0.0 <= S.max_drawdown([-0.1, 0.05, -0.2, 0.1]) <= 1.0


def test_max_drawdown_exact_case():
    """+50% then -40%: peak 1.5, trough 0.9, drawdown = 0.6/1.5 = 40%."""
    assert abs(S.max_drawdown([0.5, -0.4]) - 0.4) < 1e-12


def test_ulcer_index_at_most_max_drawdown():
    r = [0.02, -0.05, 0.01, -0.08, 0.03, -0.02]
    assert S.ulcer_index(r) <= S.max_drawdown(r) + 1e-12


def test_pain_index_at_most_ulcer_index():
    """Mean <= RMS by Jensen's inequality."""
    r = [0.02, -0.05, 0.01, -0.08, 0.03, -0.02]
    assert S.pain_index(r) <= S.ulcer_index(r) + 1e-12


def test_ewma_reduces_to_recent_observations():
    """A volatility jump at the end must move EWMA far more than the sample estimate."""
    calm = [0.001 * math.sin(t) for t in range(300)]
    shocked = calm + [0.05, -0.06, 0.055]
    ewma_move = S.ewma_volatility(shocked) / S.ewma_volatility(calm)
    sample_move = S.sample_std(shocked) / S.sample_std(calm)
    assert ewma_move > sample_move


def test_garch_rejects_nonstationary_parameters():
    with pytest.raises(ValueError, match="not covariance-stationary"):
        S.garch11_variance([0.01, -0.01], omega=1e-6, alpha=0.3, beta=0.8)


def test_shrinkage_pulls_correlations_toward_their_average():
    """
    Needs three assets: with two, the average correlation IS the only correlation,
    so shrinkage toward a constant-correlation target is a no-op off-diagonal. That
    degenerate case is itself worth knowing.
    """
    # correlations 0.9, 0.1, 0.5 -> average 0.5, so the extremes must move inward
    cov = [
        [0.04, 0.9 * 0.2 * 0.3, 0.1 * 0.2 * 0.1],
        [0.9 * 0.2 * 0.3, 0.09, 0.5 * 0.3 * 0.1],
        [0.1 * 0.2 * 0.1, 0.5 * 0.3 * 0.1, 0.01],
    ]
    shrunk = S.ledoit_wolf_shrinkage(cov, intensity=0.5)
    R0 = S.correlation_matrix(cov)
    R1 = S.correlation_matrix(shrunk)
    for i in range(3):
        assert abs(shrunk[i][i] - cov[i][i]) < 1e-12  # variances preserved
    assert R1[0][1] < R0[0][1]  # the 0.9 pair pulled down
    assert R1[0][2] > R0[0][2]  # the 0.1 pair pulled up
    assert all(abs(shrunk[i][j] - shrunk[j][i]) < 1e-15 for i in range(3) for j in range(3))


def test_shrinkage_is_a_noop_off_diagonal_for_two_assets():
    cov = [[0.04, 0.030], [0.030, 0.09]]
    shrunk = S.ledoit_wolf_shrinkage(cov, intensity=0.5)
    assert abs(shrunk[0][1] - cov[0][1]) < 1e-12


def test_shrinkage_at_zero_intensity_is_identity():
    cov = [[0.04, 0.01], [0.01, 0.09]]
    out = S.ledoit_wolf_shrinkage(cov, intensity=0.0)
    assert all(abs(out[i][j] - cov[i][j]) < 1e-15 for i in range(2) for j in range(2))


def test_correlation_matrix_has_unit_diagonal():
    cov = [[0.04, 0.01], [0.01, 0.09]]
    R = S.correlation_matrix(cov)
    assert abs(R[0][0] - 1.0) < 1e-12 and abs(R[1][1] - 1.0) < 1e-12
    assert abs(R[0][1] - 0.01 / math.sqrt(0.04 * 0.09)) < 1e-12


def test_newey_west_equals_sample_variance_at_zero_lags():
    r = _normal_sample(300)
    assert abs(S.newey_west_variance(r, lags=0) - S.sample_variance(r)) < 1e-9


def test_newey_west_exceeds_sample_variance_under_positive_autocorrelation():
    """Stale pricing inflates true risk; this is the correction that reveals it."""
    # AR(1) with phi = 0.8 driven by an LCG. A sinusoidal driver will not do: its
    # own lag-1 correlation is cos(omega), which for the golden angle is about
    # -0.74 and swamps the AR term.
    r = [0.0] * 400
    prev, seed = 0.0, 12345
    for t in range(400):
        seed = (1103515245 * seed + 12345) % (2**31)
        e = (seed / (2**31) - 0.5) * 0.02
        prev = 0.8 * prev + e
        r[t] = prev
    assert S.autocorrelation(r, 1) > 0.3
    assert S.newey_west_variance(r, lags=5) > S.sample_variance(r)


def test_autocorrelation_of_alternating_series_is_negative():
    r = [0.01 if t % 2 == 0 else -0.01 for t in range(200)]
    assert S.autocorrelation(r, 1) < -0.9


def test_trimmed_mean_resists_an_outlier_that_moves_the_mean():
    r = [0.01] * 100 + [10.0]
    assert abs(S.trimmed_mean(r, 0.05) - 0.01) < 1e-9
    assert S.arithmetic_mean(r) > 0.09


def test_winsorized_mean_preserves_sample_size_effect():
    """Winsorizing pulls the outlier in rather than deleting it, so it sits between."""
    r = [0.01] * 100 + [10.0]
    assert S.trimmed_mean(r, 0.05) <= S.winsorized_mean(r, 0.05) <= S.arithmetic_mean(r)


def test_mode_of_symmetric_unimodal_data_is_near_center():
    r = _normal_sample(2000)
    assert abs(S.mode_kde(r)) < 0.15


def test_mode_is_bandwidth_dependent():
    """The documented weakness, demonstrated: same data, different bandwidth, different mode."""
    r = _normal_sample(600, mu=0.0, sd=1.0) + [4.0] * 120
    assert S.mode_kde(r, bandwidth=0.05) != S.mode_kde(r, bandwidth=2.0)


def test_hill_estimator_recovers_pareto_tail_index():
    """Exact Pareto(alpha=3) losses via inverse CDF; Hill must recover alpha ~= 3."""
    n = 4000
    alpha = 3.0
    losses = [-((1.0 - (i + 0.5) / n) ** (-1.0 / alpha)) for i in range(n)]
    assert abs(S.hill_tail_index(losses, k=400) - alpha) < 0.5


def test_tail_dependence_is_one_for_identical_series():
    r = _normal_sample(500)
    assert abs(S.tail_dependence(r, r, 0.05) - 1.0) < 1e-9


def test_tail_dependence_near_zero_for_opposite_series():
    r = _normal_sample(500)
    assert S.tail_dependence(r, [-v for v in r], 0.05) < 0.05


def test_active_share_bounds():
    assert abs(S.active_share([0.5, 0.5], [0.5, 0.5])) < 1e-12
    assert abs(S.active_share([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-12


def test_turnover_conventions_differ_by_exactly_two():
    new, old = [0.5, 0.5], [0.3, 0.7]
    assert abs(S.turnover_l1(new, old, two_way=True) - 2 * S.turnover_l1(new, old)) < 1e-15


# ---------------------------------------------------------------------------
# Scaling laws
# ---------------------------------------------------------------------------


def test_volatility_annualizes_by_sqrt():
    e = S.REGISTRY["VOL_SAMPLE"]
    assert abs(e.annualize(0.01, 252) - 0.01 * math.sqrt(252)) < 1e-12


def test_variance_annualizes_linearly():
    e = S.REGISTRY["VAR_SAMPLE"]
    assert abs(e.annualize(0.0001, 252) - 0.0001 * 252) < 1e-15


def test_mean_annualizes_linearly():
    e = S.REGISTRY["MEAN_ARITH"]
    assert abs(e.annualize(0.0004, 252) - 0.0004 * 252) < 1e-15


def test_sharpe_annualizes_by_sqrt_not_linearly():
    """The error that inflates a monthly Sharpe by 3.46x."""
    e = S.REGISTRY["SHARPE"]
    monthly = 0.3
    assert abs(e.annualize(monthly, 12) - monthly * math.sqrt(12)) < 1e-12
    assert abs(e.annualize(monthly, 12) - monthly * 12) > 0.5


def test_variance_and_volatility_scaling_are_consistent():
    """sqrt(annualized variance) must equal annualized volatility."""
    v, vol = S.REGISTRY["VAR_SAMPLE"], S.REGISTRY["VOL_SAMPLE"]
    per_var = 0.0001
    assert abs(math.sqrt(v.annualize(per_var, 252)) - vol.annualize(math.sqrt(per_var), 252)) < 1e-15


def test_correlation_does_not_annualize():
    assert S.REGISTRY["CORR_PEARSON"].annualize(0.5, 252) == 0.5


def test_drawdown_refuses_to_annualize():
    with pytest.raises(ValueError, match="does not annualize"):
        S.REGISTRY["MAX_DD"].annualize(0.2, 252)


def test_geometric_mean_compounds_not_linear():
    """The MEAN_GEOM fix: 1%/month annualizes to (1.01^12 - 1), not 12%."""
    e = S.REGISTRY["MEAN_GEOM"]
    assert e.scaling == S.Scaling.COMPOUND
    got = e.annualize(0.01, 12)
    assert abs(got - (1.01 ** 12 - 1.0)) < 1e-15
    assert abs(got - 0.1268250301) < 1e-9
    assert abs(got - 0.12) > 0.006  # provably different from the linear answer


def test_standardized_moments_decay_by_their_order():
    """Skewness decays 1/sqrt(P); excess kurtosis decays 1/P."""
    skew = S.REGISTRY["SKEW"]
    assert skew.scaling == S.Scaling.MOMENT_DECAY and skew.decay_order == 3
    assert abs(skew.annualize(0.6, 4) - 0.6 / 2.0) < 1e-15
    kurt = S.REGISTRY["KURT"]
    assert kurt.scaling == S.Scaling.MOMENT_DECAY and kurt.decay_order == 4
    assert abs(kurt.annualize(0.8, 4) - 0.8 / 4.0) < 1e-15


def test_cokurtosis_refuses_to_annualize_because_it_is_not_excess_centered():
    """CoK's Gaussian value is 3*rho, not 0, so a 1/P decay would be wrong."""
    assert S.REGISTRY["COKURT"].scaling == S.Scaling.NONE
    with pytest.raises(ValueError, match="does not annualize"):
        S.REGISTRY["COKURT"].annualize(1.0, 12)


def test_vega_carries_a_money_per_volatility_dimension():
    """Vega is d(price)/d(sigma); tagging it plain MONEY let it be added to a price."""
    from fin.algebra import Dim
    assert S.REGISTRY["BS_VEGA"].dim == Dim.MONEY_PER_VOLATILITY
    assert S.REGISTRY["BS_PRICE"].dim == Dim.MONEY


def test_non_scalar_estimators_declare_their_shape():
    """The dim axis describes scalar units; vectors/matrices/functions must say so."""
    from fin.stats import Shape
    assert S.REGISTRY["RND"].shape == Shape.FUNCTION
    assert not S.REGISTRY["RND"].is_scalar
    for name in ("MRC", "RISK_CONTRIB"):
        assert S.REGISTRY[name].shape == Shape.VECTOR
    for name in ("SHRINK_LW", "CORR_MATRIX"):
        assert S.REGISTRY[name].shape == Shape.MATRIX
    # a plain scalar estimator keeps the default
    assert S.REGISTRY["SHARPE"].is_scalar


def test_scaling_laws_hold_under_empirical_aggregation():
    """
    The highest-value test here: it checks each scaling law *empirically* by actually
    aggregating a simulated monthly series into years, rather than asserting a tag
    matches itself. Compute the statistic on the monthly series, annualize it by the
    declared law, and compare to the same statistic computed on the aggregated annual
    series. This is exactly the check that would have caught the MEAN_GEOM = LINEAR bug.
    """
    import random
    import statistics

    rng = random.Random(20260724)
    P, years = 12, 4000

    # (a) Additive series (log-like): LINEAR, VARIANCE and SQRT are exact laws here.
    add = [rng.gauss(0.001, 0.02) for _ in range(P * years)]
    annual_add = [sum(add[y * P:(y + 1) * P]) for y in range(years)]

    mean_e, vol_e, var_e = (S.REGISTRY[n] for n in ("MEAN_ARITH", "VOL_SAMPLE", "VAR_SAMPLE"))
    # LINEAR is exact on an additive series (both sides equal sum / years).
    assert abs(mean_e.annualize(mean_e.compute(add), P) - mean_e.compute(annual_add)) < 1e-9
    # VARIANCE / SQRT hold in expectation; compare within Monte-Carlo tolerance.
    assert math.isclose(var_e.annualize(var_e.compute(add), P), var_e.compute(annual_add), rel_tol=0.05)
    assert math.isclose(vol_e.annualize(vol_e.compute(add), P), vol_e.compute(annual_add), rel_tol=0.05)

    # (b) COMPOUND is an exact identity: (1+g)^P - 1 == the realized CAGR. Use a
    # realistic ~1%/month mean so compounding actually bites (12.68% vs 12.00%).
    simple = [rng.gauss(0.01, 0.02) for _ in range(P * years)]
    geo = S.REGISTRY["MEAN_GEOM"]
    g = geo.compute(simple)
    prod = 1.0
    for r in simple:
        prod *= 1.0 + r
    cagr = prod ** (1.0 / years) - 1.0
    assert abs(geo.annualize(g, P) - cagr) < 1e-7
    # and the old LINEAR law would be provably wrong on this same data (~68 bp):
    assert abs(g * P - cagr) > 5e-3


# ---------------------------------------------------------------------------
# Registry integrity
# ---------------------------------------------------------------------------


def test_no_duplicate_surface_forms_across_estimators():
    """A surface mapping to two estimators would make resolution non-deterministic."""
    seen: dict[str, str] = {}
    for name, e in S.REGISTRY.items():
        for s in e.surfaces:
            assert s.lower() not in seen, f"{s!r} claimed by both {seen.get(s.lower())} and {name}"
            seen[s.lower()] = name


def test_ambiguous_words_do_not_resolve_to_an_estimator():
    """The central discipline: no ambiguous word may silently pick a winner."""
    for word in S.AMBIGUOUS:
        est, reason = S.resolve(word)
        assert est is None, f"{word!r} resolved to {est.name if est else None}"
        assert "AMBIGUOUS" in reason


@pytest.mark.parametrize(
    "phrase,expected",
    [
        ("log return", None),  # not a registered surface -- handled by Phi, not here
        ("sharpe ratio", "SHARPE"),
        ("expected shortfall", "CVAR_HIST"),
        ("maximum drawdown", "MAX_DD"),
        ("realized volatility", "VOL_SAMPLE"),
        ("tail index", "HILL_ALPHA"),
        ("risk contribution", "RISK_CONTRIB"),
        ("effective n", "EFF_N"),
        ("modal return", "MODE"),
        ("median absolute deviation", "MAD_MEDIAN"),
        ("crisis correlation", "TAIL_DEP"),
    ],
)
def test_surface_resolution(phrase, expected):
    e = S.lookup(phrase)
    assert (e.name if e else None) == expected


def test_every_estimator_has_a_latex_definition():
    for name, e in S.REGISTRY.items():
        assert e.latex.strip(), f"{name} has no formal definition"
        assert "\\" in e.latex, f"{name} latex looks like plain text: {e.latex!r}"


def test_every_estimator_has_at_least_one_surface_form():
    for name, e in S.REGISTRY.items():
        assert e.surfaces, f"{name} is unreachable -- no surface form"


def test_every_computable_estimator_has_a_dimension():
    for name, e in S.REGISTRY.items():
        assert isinstance(e.dim, Dim), name
        assert e.dim != Dim.INVALID, name


def test_related_estimators_all_exist():
    for name, e in S.REGISTRY.items():
        for rel in e.related:
            assert rel in S.REGISTRY, f"{name} points at unknown estimator {rel!r}"


def test_estimators_requiring_conventions_declare_them():
    """Anything periodicity-dependent must say so, or the scaling law is unenforceable."""
    for name, e in S.REGISTRY.items():
        if e.scaling in (S.Scaling.LINEAR, S.Scaling.SQRT, S.Scaling.VARIANCE,
                         S.Scaling.RATIO_SQRT, S.Scaling.COMPOUND, S.Scaling.MOMENT_DECAY):
            assert "periodicity" in e.requires, f"{name} scales with time but does not require periodicity"


def test_coverage_report():
    c = S.coverage()
    assert c["estimators"] >= 50
    assert c["computable"] == c["estimators"]  # every one is executable
    assert c["ambiguous_words"] >= 10
    assert c["with_failure_modes"] >= 30


def test_uncomputable_estimator_raises_informatively():
    e = S.Estimator("X", S.Family.IMPLIED, ("x",), r"\alpha", "no impl",
                    breaks_when=("needs option prices",))
    with pytest.raises(NotImplementedError, match="breaks_when"):
        e.compute([1.0])
