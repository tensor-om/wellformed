"""
Verification of the forward-looking layer.

Reference values below are standard textbook Black-Scholes cases. The most-cited
is Hull's: S=42, K=40, r=10%, sigma=20%, T=0.5 gives a call of 4.76 and a put of
0.81. Beyond fixed values, the tests check structural properties that must hold
for ANY parameters -- put-call parity, monotonicity in each input, no-arbitrage
bounds, and round-trip inversion of implied volatility -- because those catch
errors that a single memorized number cannot.

Breeden-Litzenberger is checked by generating call prices FROM Black-Scholes at a
known sigma and confirming the recovered density matches the lognormal density
that Black-Scholes assumes. That is a genuine round trip through two independent
pieces of mathematics.
"""

from __future__ import annotations

import math

import pytest

from fin import implied as I


# ---------------------------------------------------------------------------
# Normal distribution helpers
# ---------------------------------------------------------------------------


def test_norm_cdf_known_values():
    assert abs(I.norm_cdf(0.0) - 0.5) < 1e-15
    assert abs(I.norm_cdf(1.0) - 0.8413447461) < 1e-9
    assert abs(I.norm_cdf(1.96) - 0.9750021049) < 1e-9
    assert abs(I.norm_cdf(-1.96) - 0.0249978951) < 1e-9
    assert abs(I.norm_cdf(2.5758) - 0.99500) < 1e-5


def test_norm_cdf_symmetry():
    for x in (0.5, 1.0, 2.0, 3.0):
        assert abs(I.norm_cdf(x) + I.norm_cdf(-x) - 1.0) < 1e-15


def test_norm_pdf_known_values():
    assert abs(I.norm_pdf(0.0) - 0.3989422804) < 1e-9  # 1/sqrt(2pi)
    assert abs(I.norm_pdf(1.0) - 0.2419707245) < 1e-9


# ---------------------------------------------------------------------------
# Black-Scholes against textbook values
# ---------------------------------------------------------------------------


def test_hull_textbook_call():
    """Hull: S=42, K=40, r=0.10, sigma=0.20, T=0.5 -> call = 4.76."""
    c = I.bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=True)
    assert abs(c - 4.7594) < 1e-3


def test_hull_textbook_put():
    """Same parameters -> put = 0.81."""
    p = I.bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=False)
    assert abs(p - 0.8086) < 1e-3


def test_atm_zero_rate_call():
    """S=K=100, r=0, sigma=20%, T=1: C = S(2N(sigma/2) - 1) = 7.9656."""
    c = I.bs_price(100.0, 100.0, 1.0, 0.0, 0.20, is_call=True)
    expected = 100.0 * (2.0 * I.norm_cdf(0.10) - 1.0)
    assert abs(c - expected) < 1e-10
    assert abs(c - 7.9656) < 1e-3


def test_put_call_parity_holds_exactly():
    """C - P = S e^{-qT} - K e^{-rT} must hold to machine precision."""
    for S, K, T, r, sigma, q in [
        (100.0, 100.0, 1.0, 0.05, 0.2, 0.0),
        (42.0, 40.0, 0.5, 0.10, 0.2, 0.0),
        (80.0, 100.0, 2.0, 0.03, 0.4, 0.02),
        (150.0, 100.0, 0.25, 0.01, 0.6, 0.05),
    ]:
        c = I.bs_price(S, K, T, r, sigma, is_call=True, q=q)
        p = I.bs_price(S, K, T, r, sigma, is_call=False, q=q)
        assert abs(I.put_call_parity_gap(c, p, S, K, T, r, q)) < 1e-10


def test_call_price_is_monotone_in_volatility():
    prev = -1.0
    for sigma in (0.05, 0.10, 0.20, 0.40, 0.80):
        c = I.bs_price(100.0, 100.0, 1.0, 0.05, sigma)
        assert c > prev
        prev = c


def test_call_price_is_monotone_in_spot():
    prev = -1.0
    for S in (80.0, 90.0, 100.0, 110.0, 120.0):
        c = I.bs_price(S, 100.0, 1.0, 0.05, 0.2)
        assert c > prev
        prev = c


def test_call_price_decreases_in_strike():
    prev = 1e9
    for K in (80.0, 90.0, 100.0, 110.0, 120.0):
        c = I.bs_price(100.0, K, 1.0, 0.05, 0.2)
        assert c < prev
        prev = c


def test_call_respects_no_arbitrage_bounds():
    """max(S e^{-qT} - K e^{-rT}, 0) <= C <= S e^{-qT}."""
    for S, K, T, r, sigma in [
        (100.0, 100.0, 1.0, 0.05, 0.2),
        (120.0, 80.0, 0.5, 0.03, 0.5),
        (60.0, 100.0, 2.0, 0.02, 0.3),
    ]:
        c = I.bs_price(S, K, T, r, sigma)
        lower = max(S - K * math.exp(-r * T), 0.0)
        assert lower - 1e-12 <= c <= S + 1e-12


def test_deep_itm_call_approaches_discounted_intrinsic():
    c = I.bs_price(1000.0, 10.0, 1.0, 0.05, 0.2)
    assert abs(c - (1000.0 - 10.0 * math.exp(-0.05))) < 1e-6


def test_deep_otm_call_approaches_zero():
    assert I.bs_price(10.0, 1000.0, 0.1, 0.05, 0.2) < 1e-10


def test_expired_option_returns_intrinsic():
    assert I.bs_price(110.0, 100.0, 0.0, 0.05, 0.2, is_call=True) == 10.0
    assert I.bs_price(90.0, 100.0, 0.0, 0.05, 0.2, is_call=False) == 10.0
    assert I.bs_price(90.0, 100.0, 0.0, 0.05, 0.2, is_call=True) == 0.0


def test_zero_volatility_returns_intrinsic():
    assert I.bs_price(110.0, 100.0, 1.0, 0.0, 0.0, is_call=True) == 10.0


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------


def test_vega_matches_numerical_derivative():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    h = 1e-6
    numeric = (I.bs_price(S, K, T, r, sigma + h) - I.bs_price(S, K, T, r, sigma - h)) / (2 * h)
    assert abs(I.bs_vega(S, K, T, r, sigma) - numeric) < 1e-4


def test_vega_is_identical_for_calls_and_puts():
    """Follows from put-call parity: the parity terms do not depend on sigma."""
    S, K, T, r, sigma, h = 100.0, 95.0, 1.0, 0.05, 0.25, 1e-6
    dc = (I.bs_price(S, K, T, r, sigma + h, is_call=True)
          - I.bs_price(S, K, T, r, sigma - h, is_call=True)) / (2 * h)
    dp = (I.bs_price(S, K, T, r, sigma + h, is_call=False)
          - I.bs_price(S, K, T, r, sigma - h, is_call=False)) / (2 * h)
    assert abs(dc - dp) < 1e-4


def test_vega_collapses_deep_out_of_the_money():
    """The documented reason Newton-Raphson fails there."""
    atm = I.bs_vega(100.0, 100.0, 1.0, 0.05, 0.2)
    otm = I.bs_vega(100.0, 400.0, 0.05, 0.05, 0.2)
    assert otm < atm * 1e-6


def test_delta_matches_numerical_derivative():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    h = 1e-5
    numeric = (I.bs_price(S + h, K, T, r, sigma) - I.bs_price(S - h, K, T, r, sigma)) / (2 * h)
    assert abs(I.bs_delta(S, K, T, r, sigma) - numeric) < 1e-6


def test_call_and_put_delta_differ_by_one():
    """N(d1) - (N(d1) - 1) = 1, with no dividend."""
    dc = I.bs_delta(100.0, 95.0, 1.0, 0.05, 0.25, is_call=True)
    dp = I.bs_delta(100.0, 95.0, 1.0, 0.05, 0.25, is_call=False)
    assert abs(dc - dp - 1.0) < 1e-12


def test_delta_bounds():
    for K in (50.0, 100.0, 200.0):
        d = I.bs_delta(100.0, K, 1.0, 0.05, 0.3, is_call=True)
        assert 0.0 <= d <= 1.0


def test_gamma_matches_second_derivative():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    h = 0.01
    numeric = (
        I.bs_price(S + h, K, T, r, sigma)
        - 2 * I.bs_price(S, K, T, r, sigma)
        + I.bs_price(S - h, K, T, r, sigma)
    ) / (h * h)
    assert abs(I.bs_gamma(S, K, T, r, sigma) - numeric) < 1e-5


def test_gamma_is_positive():
    assert I.bs_gamma(100.0, 100.0, 1.0, 0.05, 0.2) > 0


# ---------------------------------------------------------------------------
# Implied volatility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "S,K,T,r,sigma",
    [
        (100.0, 100.0, 1.0, 0.05, 0.20),
        (100.0, 100.0, 1.0, 0.05, 0.50),
        (100.0, 80.0, 0.5, 0.03, 0.35),
        (100.0, 130.0, 2.0, 0.02, 0.25),
        (42.0, 40.0, 0.5, 0.10, 0.20),
        (100.0, 100.0, 0.08, 0.01, 0.15),
    ],
)
def test_implied_vol_round_trips(S, K, T, r, sigma):
    """Price at a known sigma, invert, recover the same sigma."""
    price = I.bs_price(S, K, T, r, sigma)
    res = I.implied_volatility(price, S, K, T, r)
    assert res.converged
    assert abs(res.sigma - sigma) < 1e-6


@pytest.mark.parametrize("sigma", [0.05, 0.15, 0.30, 0.75, 1.50])
def test_implied_vol_round_trips_for_puts(sigma):
    S, K, T, r = 100.0, 105.0, 1.0, 0.04
    price = I.bs_price(S, K, T, r, sigma, is_call=False)
    res = I.implied_volatility(price, S, K, T, r, is_call=False)
    assert res.converged and abs(res.sigma - sigma) < 1e-6


def test_implied_vol_deep_otm_still_recovers_where_price_survives():
    """
    Far out of the money with a tiny but representable price (vega ~ 0.1). Newton
    may stall here; the bisection fallback must still land on the right answer.
    """
    S, K, T, r, sigma = 100.0, 150.0, 0.1, 0.02, 0.40
    price = I.bs_price(S, K, T, r, sigma)
    assert price > 0.0
    res = I.implied_volatility(price, S, K, T, r)
    assert res.converged
    assert abs(res.sigma - sigma) < 1e-4


def test_implied_vol_reports_unidentified_when_price_underflows():
    """
    A 100/250 call with five days to expiry prices to exactly 0.0 in double
    precision at every plausible volatility. The volatility is then UNIDENTIFIED,
    not zero -- reporting 0.0 would assert a certainty the data cannot support.
    """
    S, K, T, r = 100.0, 250.0, 0.05, 0.02
    price = I.bs_price(S, K, T, r, 0.40)
    assert price == 0.0  # the premise: the price has underflowed
    res = I.implied_volatility(price, S, K, T, r)
    assert not res.converged
    assert math.isnan(res.sigma)
    assert "unidentified" in res.note


def test_unidentified_result_is_nan_never_a_fabricated_zero():
    """
    The failure this guards against: returning 0.0 for an unidentified quote would
    put a confident, wrong number into a risk system. NaN forces the caller to
    handle it.
    """
    res = I.implied_volatility(0.0, 100.0, 250.0, 0.05, 0.02)
    assert math.isnan(res.sigma)
    assert res.sigma != 0.0 or math.isnan(res.sigma)


def test_implied_vol_rejects_price_below_intrinsic():
    """Not a hard-to-find volatility -- no volatility exists. Returning one invents data."""
    res = I.implied_volatility(1.0, 150.0, 100.0, 1.0, 0.05)
    assert not res.converged
    assert math.isnan(res.sigma)
    assert "intrinsic" in res.note


def test_implied_vol_rejects_price_above_upper_bound():
    res = I.implied_volatility(200.0, 100.0, 100.0, 1.0, 0.05)
    assert not res.converged
    assert "upper bound" in res.note


def test_price_at_intrinsic_identifies_an_interval_not_a_point():
    """
    A quote exactly at intrinsic value never pins volatility to a point. It is
    consistent with EVERY volatility in [0, sigma_max], because below sigma_max the
    time value is smaller than double precision can represent. The naive answer
    "sigma = 0" asserts a certainty the data does not contain.
    """
    S, K, T, r = 150.0, 100.0, 1.0, 0.05
    intrinsic = S - K * math.exp(-r * T)
    res = I.implied_volatility(intrinsic, S, K, T, r)
    assert not res.identified
    assert res.sigma_upper_bound is not None and res.sigma_upper_bound > 0
    # Every volatility inside the reported interval must reproduce the same price.
    for frac in (0.1, 0.5, 0.9):
        s = res.sigma_upper_bound * frac
        assert abs(I.bs_price(S, K, T, r, s) - intrinsic) < 1e-13


def test_unidentified_interval_is_wider_when_the_option_is_further_otm():
    """
    The interval width is the diagnostic. A far-OTM near-expiry call is consistent
    with a much wider band of volatilities than a deep-ITM one, because its time
    value underflows over a much larger range.
    """
    otm = I.implied_volatility(0.0, 100.0, 250.0, 0.05, 0.02)
    itm_intrinsic = 150.0 - 100.0 * math.exp(-0.05)
    itm = I.implied_volatility(itm_intrinsic, 150.0, 100.0, 1.0, 0.05)
    assert otm.sigma_upper_bound > itm.sigma_upper_bound


def test_identified_property_is_true_for_a_normal_quote():
    price = I.bs_price(100.0, 100.0, 1.0, 0.05, 0.25)
    res = I.implied_volatility(price, 100.0, 100.0, 1.0, 0.05)
    assert res.identified and res.sigma_upper_bound is None


def test_implied_vol_of_expired_option():
    res = I.implied_volatility(5.0, 100.0, 100.0, 0.0, 0.05)
    assert not res.converged and "expired" in res.note


def test_brenner_subrahmanyam_is_accurate_at_the_money():
    """The approximation it is designed for: exact ATM forward, r = 0."""
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.0, 0.25
    price = I.bs_price(S, K, T, r, sigma)
    approx = I.brenner_subrahmanyam(price, S, T)
    assert abs(approx - sigma) / sigma < 0.01  # within 1%


def test_brenner_subrahmanyam_degrades_away_from_the_money():
    """The documented weakness, demonstrated rather than asserted."""
    S, T, r, sigma = 100.0, 1.0, 0.0, 0.25
    atm_err = abs(I.brenner_subrahmanyam(I.bs_price(S, 100.0, T, r, sigma), S, T) - sigma)
    otm_err = abs(I.brenner_subrahmanyam(I.bs_price(S, 150.0, T, r, sigma), S, T) - sigma)
    assert otm_err > atm_err * 5


def test_implied_vol_is_monotone_in_price():
    S, K, T, r = 100.0, 100.0, 1.0, 0.05
    prev = -1.0
    for price in (5.0, 8.0, 12.0, 20.0, 30.0):
        res = I.implied_volatility(price, S, K, T, r)
        assert res.converged and res.sigma > prev
        prev = res.sigma


# ---------------------------------------------------------------------------
# Breeden-Litzenberger
# ---------------------------------------------------------------------------


def _bs_call_grid(S, T, r, sigma, lo=20.0, hi=250.0, step=0.5):
    strikes = [lo + i * step for i in range(int((hi - lo) / step) + 1)]
    prices = [I.bs_price(S, k, T, r, sigma) for k in strikes]
    return strikes, prices


def test_rnd_recovers_lognormal_density():
    """
    Round trip through two independent pieces of mathematics: generate call prices
    from Black-Scholes at a known sigma, then extract the density by the
    Breeden-Litzenberger second difference, and confirm it matches the lognormal
    density Black-Scholes assumes.
    """
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)

    def lognormal_pdf(K):
        m = math.log(S) + (r - 0.5 * sigma**2) * T
        s = sigma * math.sqrt(T)
        return math.exp(-((math.log(K) - m) ** 2) / (2 * s * s)) / (K * s * math.sqrt(2 * math.pi))

    for i, K in enumerate(rnd.strikes):
        if 60.0 <= K <= 180.0:
            assert abs(rnd.density[i] - lognormal_pdf(K)) < 1e-4, f"at K={K}"


def test_rnd_integrates_to_one():
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma, lo=1.0, hi=500.0, step=0.5)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    assert abs(rnd.integral() - 1.0) < 0.01


def test_rnd_implied_mean_equals_the_forward():
    """Under Q the expected terminal price is the forward S e^{rT}."""
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma, lo=1.0, hi=600.0, step=0.5)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    assert abs(rnd.implied_mean() - S * math.exp(r * T)) / (S * math.exp(r * T)) < 0.01


def test_rnd_is_nonnegative_for_arbitrage_free_prices():
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    assert all(d >= -1e-9 for d in rnd.density)


def test_rnd_flags_arbitrage_in_non_convex_prices():
    """
    A negative density is a real finding, not noise to clip: it means the call
    prices are not convex in strike, which is a butterfly arbitrage.
    """
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    prices = [12.0, 8.0, 6.5, 2.0, 1.0]  # deliberately non-convex at 100
    rnd = I.breeden_litzenberger(strikes, prices, 1.0, 0.05)
    assert any("negative density" in w for w in rnd.warnings)
    assert any(d < 0 for d in rnd.density)


def test_rnd_warns_on_truncated_strike_range():
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma, lo=95.0, hi=105.0, step=1.0)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    assert any("integrates to" in w for w in rnd.warnings)


def test_rnd_tail_probability_matches_black_scholes():
    """
    Risk-neutral P(S_T < K) equals N(-d2), which is the probability the call
    expires worthless. Two independent routes to the same number.
    """
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes, prices = _bs_call_grid(S, T, r, sigma, lo=1.0, hi=500.0, step=0.5)
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    K = 80.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    assert abs(rnd.tail_probability(K) - I.norm_cdf(-d2)) < 0.01


def test_rnd_requires_three_strikes():
    with pytest.raises(ValueError, match="three strikes"):
        I.breeden_litzenberger([100.0, 105.0], [5.0, 3.0], 1.0, 0.05)


def test_rnd_requires_increasing_strikes():
    with pytest.raises(ValueError, match="increasing"):
        I.breeden_litzenberger([100.0, 95.0, 105.0], [5.0, 8.0, 3.0], 1.0, 0.05)


def test_rnd_handles_nonuniform_strike_spacing():
    """Real option chains are not uniformly spaced; the formula must handle it."""
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.25
    strikes = [70.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 140.0]
    prices = [I.bs_price(S, k, T, r, sigma) for k in strikes]
    rnd = I.breeden_litzenberger(strikes, prices, T, r)
    assert all(d > 0 for d in rnd.density)


# ---------------------------------------------------------------------------
# Model-free implied variance
# ---------------------------------------------------------------------------


def test_mfiv_approximates_black_scholes_variance():
    """
    On a dense OTM strip generated from Black-Scholes at a constant sigma, the VIX
    construction must recover sigma^2 -- it is model-free, so a constant-vol world
    is a special case it has to reproduce.
    """
    S, T, r, sigma = 100.0, 1.0, 0.02, 0.20
    F = S * math.exp(r * T)
    strikes = [20.0 + i * 1.0 for i in range(int((300.0 - 20.0) / 1.0) + 1)]
    otm = [
        I.bs_price(S, k, T, r, sigma, is_call=(k >= F)) * math.exp(r * T) / math.exp(r * T)
        for k in strikes
    ]
    mfiv = I.model_free_implied_variance(F, strikes, otm, T, r)
    assert abs(mfiv - sigma**2) / sigma**2 < 0.05


def test_mfiv_rises_with_volatility():
    S, T, r = 100.0, 1.0, 0.02
    F = S * math.exp(r * T)
    strikes = [20.0 + i * 2.0 for i in range(140)]
    prev = -1.0
    for sigma in (0.10, 0.20, 0.40):
        otm = [I.bs_price(S, k, T, r, sigma, is_call=(k >= F)) for k in strikes]
        v = I.model_free_implied_variance(F, strikes, otm, T, r)
        assert v > prev
        prev = v


def test_mfiv_degenerate_inputs_return_zero():
    assert I.model_free_implied_variance(100.0, [100.0], [1.0], 1.0, 0.02) == 0.0
    assert I.model_free_implied_variance(100.0, [90.0, 110.0], [1.0, 1.0], 0.0, 0.02) == 0.0


# ---------------------------------------------------------------------------
# Derived measures
# ---------------------------------------------------------------------------


def test_variance_risk_premium_sign():
    assert I.variance_risk_premium(0.04, 0.025) > 0
    assert I.variance_risk_premium(0.02, 0.03) < 0


def test_iv_skew_positive_for_equity_shaped_smile():
    """Downside puts richer than upside calls -- the post-1987 equity pattern."""
    S = 100.0
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    ivs = [0.30, 0.26, 0.22, 0.20, 0.19]
    assert I.implied_vol_skew(S, 1.0, 0.02, strikes, ivs) > 0


def test_iv_skew_zero_for_flat_surface():
    S = 100.0
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    assert abs(I.implied_vol_skew(S, 1.0, 0.02, strikes, [0.22] * 5)) < 1e-12


def test_iv_skew_interpolates_between_strikes():
    S = 100.0
    strikes = [85.0, 95.0, 105.0, 115.0]
    ivs = [0.30, 0.25, 0.21, 0.19]
    skew = I.implied_vol_skew(S, 1.0, 0.02, strikes, ivs)
    assert 0.0 < skew < 0.11


def test_iv_skew_handles_degenerate_input():
    assert I.implied_vol_skew(100.0, 1.0, 0.02, [100.0], [0.2]) == 0.0


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------


def test_forward_looking_family_is_populated():
    from fin.stats import Family, by_family

    assert len(by_family(Family.IMPLIED)) >= 8


def test_factor_family_is_populated():
    from fin.stats import Family, by_family

    assert len(by_family(Family.FACTOR)) >= 6


def test_bare_implied_volatility_remains_ambiguous():
    """
    'implied volatility' must NOT resolve: it is model-dependent, strike-dependent
    and expiry-dependent. Only the qualified form reaches an estimator.
    """
    from fin.stats import lookup, resolve

    est, reason = resolve("implied volatility")
    assert est is None and "AMBIGUOUS" in reason
    assert lookup("black-scholes implied volatility") is not None


def test_implied_estimators_do_not_annualize():
    """
    They are already stated for a specific expiry, so applying a periodicity scaling
    would double-count the time dimension.
    """
    from fin.stats import REGISTRY, Scaling

    for name in ("IMPLIED_VOL", "MFIV", "RND", "BS_PRICE", "VRP"):
        assert REGISTRY[name].scaling == Scaling.NONE


def test_registry_estimators_are_callable_through_compute():
    from fin.stats import REGISTRY

    assert abs(REGISTRY["BS_PRICE"].compute(42.0, 40.0, 0.5, 0.10, 0.20) - 4.7594) < 1e-3
    iv = REGISTRY["IMPLIED_VOL"].compute(4.7594, 42.0, 40.0, 0.5, 0.10)
    assert abs(iv - 0.20) < 1e-4
