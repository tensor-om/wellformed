"""
Property-based tests over the estimator library.

Why this file exists
--------------------
Every other test in this project checks a *specific input* against a *specific
expected answer*. That family of test can only find errors on inputs I thought to
write down, and the moment-standardization bug proves the limit of that: I wrote
the test and the code from the same understanding, so both encoded the same
mistake.

Property tests invert the relationship. Instead of asserting what an estimator
returns, they assert what must be *true of it for every input* — and let Hypothesis
search for a counterexample. A property is far harder to state wrongly than a
value, because it usually follows from the definition rather than from a
remembered formula:

  * volatility scales linearly under scaling and is invariant under shifts;
  * skewness flips sign under negation, kurtosis does not;
  * mean/variance/quantiles are permutation-invariant, drawdown is NOT;
  * CVaR >= VaR always, and both increase with confidence;
  * effective_n lies in [1, n] for any weight vector.

These hold by definition, so an implementation violating one is wrong regardless
of what any reference says.

Hypothesis is a dev-only dependency. It `importorskip`s, so a stdlib-only
environment still runs the rest of the suite.
"""

from __future__ import annotations

import math

import pytest

hyp = pytest.importorskip("hypothesis", reason="hypothesis is a dev-only dependency")

from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from fin import stats as S  # noqa: E402

SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)

# Returns: finite, bounded well away from -100% so compounding stays defined.
returns = st.lists(
    st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    min_size=30,
    max_size=200,
)
scales = st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False)
shifts = st.floats(min_value=-0.1, max_value=0.1, allow_nan=False, allow_infinity=False)
weights = st.lists(
    st.floats(min_value=0.001, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_size=2,
    max_size=25,
)


def _spread(r: list[float]) -> bool:
    """Guard against degenerate constant series, where several ratios are 0/0."""
    return S.sample_std(r) > 1e-8


# ---------------------------------------------------------------------------
# Scale equivariance -- how each estimator responds to r -> c*r
# ---------------------------------------------------------------------------


@given(returns, scales)
@SETTINGS
def test_volatility_scales_linearly(r, c):
    assume(_spread(r))
    assert abs(S.sample_std([c * v for v in r]) - c * S.sample_std(r)) < 1e-9 * max(
        1.0, c * S.sample_std(r)
    )


@given(returns, scales)
@SETTINGS
def test_variance_scales_quadratically(r, c):
    assume(_spread(r))
    ref = c * c * S.sample_variance(r)
    assert abs(S.sample_variance([c * v for v in r]) - ref) < 1e-9 * max(1.0, ref)


@given(returns, scales)
@SETTINGS
def test_mean_scales_linearly(r, c):
    ref = c * S.arithmetic_mean(r)
    assert abs(S.arithmetic_mean([c * v for v in r]) - ref) < 1e-9 * max(1.0, abs(ref))


@given(returns, scales)
@SETTINGS
def test_skewness_is_scale_invariant(r, c):
    """Standardized moments are dimensionless, so a positive rescale cannot move them."""
    assume(_spread(r))
    assert abs(S.skewness([c * v for v in r]) - S.skewness(r)) < 1e-6


@given(returns, scales)
@SETTINGS
def test_kurtosis_is_scale_invariant(r, c):
    assume(_spread(r))
    assert abs(S.kurtosis([c * v for v in r]) - S.kurtosis(r)) < 1e-6


@given(returns, scales)
@SETTINGS
def test_var_and_cvar_scale_linearly(r, c):
    assume(_spread(r))
    for fn in (S.var_historical, S.cvar_historical):
        ref = c * fn(r, 0.95)
        assert abs(fn([c * v for v in r], 0.95) - ref) < 1e-9 * max(1.0, abs(ref))


# ---------------------------------------------------------------------------
# Shift behaviour -- r -> r + k
# ---------------------------------------------------------------------------


@given(returns, shifts)
@SETTINGS
def test_volatility_is_shift_invariant(r, k):
    assume(_spread(r))
    assert abs(S.sample_std([v + k for v in r]) - S.sample_std(r)) < 1e-9


@given(returns, shifts)
@SETTINGS
def test_mean_shifts_by_the_offset(r, k):
    ref = S.arithmetic_mean(r) + k
    assert abs(S.arithmetic_mean([v + k for v in r]) - ref) < 1e-9 * max(1.0, abs(ref))


@given(returns, shifts)
@SETTINGS
def test_higher_moments_are_shift_invariant(r, k):
    assume(_spread(r))
    assert abs(S.skewness([v + k for v in r]) - S.skewness(r)) < 1e-5
    assert abs(S.kurtosis([v + k for v in r]) - S.kurtosis(r)) < 1e-5


# ---------------------------------------------------------------------------
# Sign behaviour -- r -> -r
# ---------------------------------------------------------------------------


@given(returns)
@SETTINGS
def test_skewness_flips_sign_under_negation(r):
    assume(_spread(r))
    assert abs(S.skewness([-v for v in r]) + S.skewness(r)) < 1e-6


@given(returns)
@SETTINGS
def test_kurtosis_is_invariant_under_negation(r):
    """Even moment: the fourth power kills the sign."""
    assume(_spread(r))
    assert abs(S.kurtosis([-v for v in r]) - S.kurtosis(r)) < 1e-6


@given(returns)
@SETTINGS
def test_correlation_flips_sign_under_negation(r):
    assume(_spread(r))
    other = list(reversed(r))
    assume(_spread(other))
    a = S.pearson_correlation(r, other)
    b = S.pearson_correlation(r, [-v for v in other])
    assert abs(a + b) < 1e-9


# ---------------------------------------------------------------------------
# Permutation -- what depends on ORDER and what does not
# ---------------------------------------------------------------------------


@given(returns, st.randoms(use_true_random=False))
@SETTINGS
def test_moment_estimators_are_permutation_invariant(r, rnd):
    shuffled = list(r)
    rnd.shuffle(shuffled)
    assume(_spread(r))
    for fn in (S.arithmetic_mean, S.sample_variance, S.sample_std, S.median):
        assert abs(fn(r) - fn(shuffled)) < 1e-9 * max(1.0, abs(fn(r)))
    assert abs(S.skewness(r) - S.skewness(shuffled)) < 1e-6
    assert abs(S.var_historical(r) - S.var_historical(shuffled)) < 1e-9


@given(returns, st.randoms(use_true_random=False))
@SETTINGS
def test_descending_order_maximizes_drawdown(r, rnd):
    """
    A provable property, and the strongest statement available about drawdown's
    order-dependence.

    Sorting descending puts every gain first and every loss after, which produces
    the highest attainable peak followed by the lowest attainable subsequent value.
    No permutation can beat it. So:

        max_drawdown(sorted descending) >= max_drawdown(any permutation)

    This is a better test than "some shuffle differs", which Hypothesis correctly
    refuted: a series with a single non-zero return has the SAME drawdown under
    every permutation, so order-dependence is not universal. Maximality is.
    """
    ordered = sorted(r, reverse=True)
    best = S.max_drawdown(ordered)
    for _ in range(10):
        shuffled = list(r)
        rnd.shuffle(shuffled)
        assert S.max_drawdown(shuffled) <= best + 1e-9


def test_drawdown_does_depend_on_order_under_a_genuine_permutation():
    """
    The order-dependence itself. Note the permutation is a real shuffle, NOT a
    reversal -- max drawdown is provably invariant under reversal, which cost this
    test two wrong versions before the theorem became clear:

        MDD = 1 - min over contiguous windows of prod (1 + r_k)

    and reversal permutes the set of contiguous windows onto itself.

    All 24 permutations of the series below yield only four distinct drawdowns
    (0.50, 0.55, 0.61, 0.70), and reversal always lands on the same one as the
    original -- which is exactly why a reversal-based test looked fine and proved
    nothing.
    """
    r = [0.5, -0.4, 0.3, -0.5]
    assert abs(S.max_drawdown(r) - S.max_drawdown([-0.4, 0.5, -0.5, 0.3])) > 1e-6


def test_reversal_invariance_holds_for_every_generated_series():
    """The theorem itself, over Hypothesis-generated input rather than fixed cases."""

    @given(returns)
    @SETTINGS
    def inner(r):
        assert abs(S.max_drawdown(r) - S.max_drawdown(list(reversed(r)))) < 1e-12

    inner()


@given(returns)
@SETTINGS
def test_moment_estimators_are_unchanged_by_the_ordering_drawdown_cares_about(r):
    """
    The counterpart: sorting changes the drawdown but must leave every
    distributional statistic exactly alone. This is what makes drawdown a statistic
    of one particular path rather than of the return distribution.
    """
    assume(_spread(r))
    ordered = sorted(r, reverse=True)
    for fn in (S.arithmetic_mean, S.sample_variance, S.median, S.var_historical):
        assert abs(fn(r) - fn(ordered)) < 1e-9 * max(1.0, abs(fn(r)))
    assert abs(S.skewness(r) - S.skewness(ordered)) < 1e-6


# ---------------------------------------------------------------------------
# Structural inequalities that hold for every input
# ---------------------------------------------------------------------------


@given(returns)
@SETTINGS
def test_cvar_is_never_less_severe_than_var(r):
    """The mean of the tail cannot be milder than its own threshold."""
    for c in (0.90, 0.95, 0.99):
        assert S.cvar_historical(r, c) >= S.var_historical(r, c) - 1e-12


@given(returns)
@SETTINGS
def test_var_increases_with_confidence(r):
    assume(_spread(r))
    a, b, c = (S.var_historical(r, x) for x in (0.90, 0.95, 0.99))
    # Separate comparisons: a chained `a <= b+eps <= c+eps` cancels the tolerance
    # on the second leg (it becomes b <= c exactly), which fails on one-ULP ties.
    assert a <= b + 1e-12
    assert b <= c + 1e-12


@given(returns)
@SETTINGS
def test_drawdown_is_bounded_in_the_unit_interval(r):
    assert 0.0 <= S.max_drawdown(r) <= 1.0 + 1e-12


@given(returns)
@SETTINGS
def test_pain_index_never_exceeds_ulcer_index(r):
    """Mean <= RMS, by Jensen's inequality."""
    assert S.pain_index(r) <= S.ulcer_index(r) + 1e-12


@given(returns)
@SETTINGS
def test_ulcer_index_never_exceeds_max_drawdown(r):
    """RMS of a series bounded by its own maximum."""
    assert S.ulcer_index(r) <= S.max_drawdown(r) + 1e-12


@given(returns)
@SETTINGS
def test_downside_deviation_never_exceeds_total_volatility(r):
    """Half the squared deviation cannot exceed all of it."""
    assume(_spread(r))
    m = S.arithmetic_mean(r)
    assert S.downside_deviation(r, m) <= S.sample_std(r) * (1 + 1e-9)


@given(returns)
@SETTINGS
def test_geometric_mean_never_exceeds_arithmetic_mean(r):
    """AM-GM."""
    assume(all(v > -0.999 for v in r))
    assert S.geometric_mean(r) <= S.arithmetic_mean(r) + 1e-12


@given(returns)
@SETTINGS
def test_correlation_is_bounded(r):
    assume(_spread(r))
    other = list(reversed(r))
    assume(_spread(other))
    c = S.pearson_correlation(r, other)
    assert -1.0 - 1e-9 <= c <= 1.0 + 1e-9


@given(returns)
@SETTINGS
def test_kurtosis_respects_its_lower_bound(r):
    """
    Excess kurtosis >= -2 for any distribution, attained only by a two-point
    distribution. A standardization error would break this before anything else.
    """
    assume(_spread(r))
    assert S.kurtosis(r) >= -2.0 - 1e-9


@given(returns)
@SETTINGS
def test_shortfall_probability_is_a_probability(r):
    assert 0.0 <= S.shortfall_probability(r, 0.0) <= 1.0


@given(returns)
@SETTINGS
def test_jarque_bera_is_non_negative(r):
    """A sum of squares cannot be negative."""
    assume(_spread(r))
    assert S.jarque_bera(r) >= -1e-12


@given(returns)
@SETTINGS
def test_autocorrelation_is_bounded(r):
    assume(_spread(r))
    assert -1.0 - 1e-9 <= S.autocorrelation(r, 1) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Weight-vector properties
# ---------------------------------------------------------------------------


@given(weights)
@SETTINGS
def test_effective_n_lies_between_one_and_n(w):
    """
    1 <= N_eff <= n for any weight vector: concentrated in one name gives 1, equal
    weights give n. A normalization slip would push it outside.
    """
    total = sum(w)
    nw = [x / total for x in w]
    assert 1.0 - 1e-9 <= S.effective_n(nw) <= len(w) + 1e-9


@given(weights)
@SETTINGS
def test_hhi_lies_between_inverse_n_and_one(w):
    total = sum(w)
    nw = [x / total for x in w]
    assert 1.0 / len(w) - 1e-9 <= S.herfindahl(nw) <= 1.0 + 1e-9


@given(weights)
@SETTINGS
def test_effective_n_is_exactly_inverse_hhi(w):
    total = sum(w)
    nw = [x / total for x in w]
    assert abs(S.effective_n(nw) * S.herfindahl(nw) - 1.0) < 1e-9


@given(weights)
@SETTINGS
def test_entropy_is_maximized_by_equal_weights(w):
    """Shannon entropy of n outcomes is at most ln(n), attained at uniform."""
    total = sum(w)
    nw = [x / total for x in w]
    assert S.weight_entropy(nw) <= math.log(len(w)) + 1e-9


@given(weights)
@SETTINGS
def test_turnover_from_a_vector_to_itself_is_zero(w):
    assert abs(S.turnover_l1(w, w)) < 1e-12


@given(weights)
@SETTINGS
def test_two_way_turnover_is_exactly_twice_one_way(w):
    other = list(reversed(w))
    assert abs(S.turnover_l1(w, other, two_way=True) - 2 * S.turnover_l1(w, other)) < 1e-12


# ---------------------------------------------------------------------------
# Identity cases -- an estimator against itself
# ---------------------------------------------------------------------------


@given(returns)
@SETTINGS
def test_beta_and_correlation_against_self(r):
    assume(_spread(r))
    assert abs(S.beta_ols(r, r) - 1.0) < 1e-9
    assert abs(S.pearson_correlation(r, r) - 1.0) < 1e-9
    assert abs(S.spearman_correlation(r, r) - 1.0) < 1e-9


@given(returns)
@SETTINGS
def test_tracking_error_against_self_is_zero(r):
    assert abs(S.tracking_error(r, r)) < 1e-12


@given(returns)
@SETTINGS
def test_covariance_with_self_is_the_variance(r):
    assume(_spread(r))
    assert abs(S.covariance(r, r) - S.sample_variance(r)) < 1e-9 * max(
        1.0, S.sample_variance(r)
    )


@given(returns)
@SETTINGS
def test_ewma_of_a_constant_series_converges_to_that_constant(r):
    """A fixed point: constant squared returns must give that squared value."""
    c = 0.02
    assert abs(S.ewma_variance([c] * 3000, 0.94) - c * c) < 1e-9
