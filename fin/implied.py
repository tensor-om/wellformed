"""
Forward-looking measures -- the other family that was empty.

Everything else in this library estimates a property of a REALIZED return sample.
This module is categorically different: it extracts the market's forward-looking
view from option prices. That difference is not cosmetic and governs how these
numbers may be used.

Three things follow from it, and they are the reason `implied volatility` is
marked AMBIGUOUS in the vocabulary rather than mapped to an estimator:

1. **Implied volatility is model-dependent.** It is not a measurement; it is the
   number you must put into Black-Scholes to recover the observed price. Change the
   model and the number changes. Quoting "the" implied volatility without naming
   the model is quoting a parameter of an unnamed equation.

2. **It is not a single number.** Real markets show a volatility SURFACE -- implied
   vol varies by strike (the smile/skew) and by expiry (the term structure).
   "Implied vol is 18%" is a projection of a two-dimensional object onto a point,
   and which point is a convention.

3. **It is risk-neutral, not real-world.** The risk-neutral density extracted from
   option prices is the physical density reweighted by investors' marginal utility.
   Implied volatility exceeds subsequent realized volatility on average -- the
   variance risk premium -- so treating implied vol as a forecast is a systematic
   bias, not noise.

Consequently nothing here composes with the historical covariance matrix. You
cannot put implied vols on the diagonal of a sample Sigma and call the result a
risk model; the objects live in different measures.

Formulas: Black-Scholes-Merton; Newton-Raphson on vega with a bisection fallback
(Newton alone fails where vega is small -- deep in/out-of-the-money and near
expiry); Brenner-Subrahmanyam for the initial guess; Breeden-Litzenberger for the
risk-neutral density. See DESIGN_FINANCE.md for sources.

Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function. Exact to double precision."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


# ===========================================================================
# Black-Scholes-Merton
# ===========================================================================


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> tuple[float, float]:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        raise ValueError("S, K, T and sigma must all be strictly positive")
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    return d1, d1 - v


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, *, is_call: bool = True, q: float = 0.0
) -> float:
    """
    Black-Scholes-Merton price with continuous dividend yield q.

        C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
        P = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
        d1 = [ln(S/K) + (r - q + sigma^2/2)T] / (sigma sqrt(T))
        d2 = d1 - sigma sqrt(T)

    At T = 0 or sigma = 0 the formula degenerates; intrinsic value is returned so
    callers at expiry get the right answer rather than an exception.
    """
    if T <= 0 or sigma <= 0:
        intrinsic = (S - K) if is_call else (K - S)
        return max(intrinsic, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if is_call:
        return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)


def bs_vega(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """
    dPrice/dSigma = S e^{-qT} phi(d1) sqrt(T). Identical for calls and puts.

    Vega collapses toward zero for deep in- and out-of-the-money options and as
    T -> 0, which is exactly where Newton-Raphson on implied vol breaks down.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return S * math.exp(-q * T) * norm_pdf(d1) * math.sqrt(T)


def bs_delta(
    S: float, K: float, T: float, r: float, sigma: float, *, is_call: bool = True, q: float = 0.0
) -> float:
    if T <= 0 or sigma <= 0:
        if is_call:
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return math.exp(-q * T) * (norm_cdf(d1) if is_call else norm_cdf(d1) - 1.0)


def bs_gamma(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return math.exp(-q * T) * norm_pdf(d1) / (S * sigma * math.sqrt(T))


def put_call_parity_gap(
    call: float, put: float, S: float, K: float, T: float, r: float, q: float = 0.0
) -> float:
    """
    C - P - (S e^{-qT} - K e^{-rT}).

    Model-free: it holds by static arbitrage regardless of any pricing model. A
    non-zero gap on real quotes means stale data, a wrong rate or dividend
    assumption, or a genuine arbitrage -- almost always one of the first two.
    Checking it before extracting implied vols catches bad option data early.
    """
    return call - put - (S * math.exp(-q * T) - K * math.exp(-r * T))


# ===========================================================================
# Implied volatility
# ===========================================================================


def brenner_subrahmanyam(price: float, S: float, T: float) -> float:
    """
    At-the-money implied volatility approximation:

        sigma ~= sqrt(2 pi / T) * C / S

    Follows from the ATM Black-Scholes price being approximately 0.3989*S*sigma*sqrt(T),
    since 1/sqrt(2 pi) = 0.3989. Accurate at the money and degrading as the option
    moves away from it, which makes it an excellent Newton starting point and a poor
    final answer.
    """
    if S <= 0 or T <= 0:
        return 0.0
    return math.sqrt(2.0 * math.pi / T) * price / S


@dataclass
class ImpliedVolResult:
    """
    Outcome of a Black-Scholes inversion.

    `sigma_upper_bound` is populated only in the unidentified case, where the quote
    is consistent with every volatility in [0, sigma_upper_bound]. Exposing it as a
    field rather than only in the prose note lets a caller act on it -- for example
    by discarding the quote, or by carrying the interval through as a bound rather
    than a point estimate.
    """

    sigma: float
    converged: bool
    iterations: int
    method: str
    price_error: float
    note: str = ""
    sigma_upper_bound: Optional[float] = None

    @property
    def identified(self) -> bool:
        """True when the quote pins volatility to a point."""
        return self.converged and self.sigma_upper_bound is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma": self.sigma,
            "converged": self.converged,
            "identified": self.identified,
            "iterations": self.iterations,
            "method": self.method,
            "price_error": self.price_error,
            "sigma_upper_bound": self.sigma_upper_bound,
            "note": self.note,
        }


def implied_volatility(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    *,
    is_call: bool = True,
    q: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> ImpliedVolResult:
    """
    Invert Black-Scholes for sigma: Newton-Raphson on vega, with bisection fallback.

    Newton converges quadratically but fails where vega is small -- deep in- or
    out-of-the-money, or near expiry -- because the update divides by it. The hybrid
    used here starts from the Brenner-Subrahmanyam guess, runs Newton while the
    step is well-behaved, and falls back to bisection on a bracketed interval
    otherwise. Bisection cannot fail on a bracketed monotone function, and the
    Black-Scholes price is strictly increasing in sigma, so the bracket is
    guaranteed.

    No-arbitrage bounds are checked first. A price below intrinsic value or above
    the underlying has NO implied volatility -- not a hard-to-find one. Returning a
    number there would be inventing data.
    """
    disc_k = K * math.exp(-r * T)
    fwd_s = S * math.exp(-q * T)
    intrinsic = max(fwd_s - disc_k, 0.0) if is_call else max(disc_k - fwd_s, 0.0)
    upper = fwd_s if is_call else disc_k

    if T <= 0:
        return ImpliedVolResult(0.0, False, 0, "none", 0.0, "option has expired")
    if price < intrinsic - 1e-12:
        return ImpliedVolResult(
            math.nan, False, 0, "none", price - intrinsic,
            f"price {price:.6f} is below intrinsic value {intrinsic:.6f}: this violates "
            f"no-arbitrage and has no implied volatility",
        )
    if price > upper + 1e-12:
        return ImpliedVolResult(
            math.nan, False, 0, "none", price - upper,
            f"price {price:.6f} exceeds the no-arbitrage upper bound {upper:.6f}",
        )
    if abs(price - intrinsic) < 1e-14:
        # Two very different situations produce a price equal to intrinsic value, and
        # collapsing them is a silent data-fabrication bug.
        #
        #   (a) The option genuinely has no time value, so sigma = 0.
        #   (b) The option is so far out of the money, or so close to expiry, that its
        #       price UNDERFLOWS to intrinsic in double precision. A 100/250 call with
        #       five days left prices to exactly 0.0 at every volatility below ~100%.
        #       Volatility is then unidentified, not zero -- reporting 0.0 would assert
        #       a certainty the data cannot support.
        #
        # Distinguish them by finding the LARGEST sigma that still prices to intrinsic
        # within double precision. Every sigma in [0, sigma_max] is observationally
        # equivalent given this quote, so the honest answer is that interval, not a
        # point. When sigma_max is negligible the option genuinely has no time value;
        # when it is material the volatility is unidentified.
        lo_s, hi_s = 0.0, 10.0
        for _ in range(200):
            mid_s = 0.5 * (lo_s + hi_s)
            if abs(bs_price(S, K, T, r, mid_s, is_call=is_call, q=q) - intrinsic) < 1e-14:
                lo_s = mid_s
            else:
                hi_s = mid_s
            if hi_s - lo_s < 1e-12:
                break
        sigma_max = lo_s
        if sigma_max > 1e-6:
            return ImpliedVolResult(
                math.nan, False, 0, "boundary", 0.0,
                f"price is numerically indistinguishable from intrinsic value for every "
                f"volatility in [0, {sigma_max:.4f}] (vega = "
                f"{bs_vega(S, K, T, r, max(sigma_max, 1e-6), q):.3g}); implied volatility "
                f"is unidentified over that interval, not zero",
                sigma_upper_bound=sigma_max,
            )
        return ImpliedVolResult(
            0.0, True, 0, "boundary", 0.0,
            "price equals intrinsic value, so implied volatility is zero",
        )

    # --- Newton-Raphson from the Brenner-Subrahmanyam guess -------------------
    sigma = max(min(brenner_subrahmanyam(price, S, T), 5.0), 1e-3)
    for i in range(max_iter):
        diff = bs_price(S, K, T, r, sigma, is_call=is_call, q=q) - price
        if abs(diff) < tol:
            return ImpliedVolResult(sigma, True, i + 1, "newton", diff)
        v = bs_vega(S, K, T, r, sigma, q)
        if v < 1e-10:
            break  # vega too small for a reliable step; hand over to bisection
        step = diff / v
        new_sigma = sigma - step
        if new_sigma <= 0 or new_sigma > 10.0 or not math.isfinite(new_sigma):
            break
        sigma = new_sigma

    # --- bisection fallback on a guaranteed bracket ---------------------------
    lo, hi = 1e-9, 10.0
    if bs_price(S, K, T, r, hi, is_call=is_call, q=q) < price:
        return ImpliedVolResult(
            math.nan, False, max_iter, "bisection", math.nan,
            "price is not attainable below 1000% volatility; the quote is likely bad",
        )
    for i in range(max_iter):
        mid = 0.5 * (lo + hi)
        pm = bs_price(S, K, T, r, mid, is_call=is_call, q=q)
        if abs(pm - price) < tol or (hi - lo) < 1e-12:
            return ImpliedVolResult(
                mid, True, i + 1, "bisection", pm - price,
                "Newton stalled (small vega); resolved by bisection",
            )
        if pm < price:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return ImpliedVolResult(
        mid, False, max_iter, "bisection",
        bs_price(S, K, T, r, mid, is_call=is_call, q=q) - price, "did not converge",
    )


# ===========================================================================
# Risk-neutral density -- Breeden-Litzenberger
# ===========================================================================


@dataclass
class RiskNeutralDensity:
    strikes: list[float]
    density: list[float]
    expiry: float
    rate: float
    warnings: list[str] = field(default_factory=list)

    def integral(self) -> float:
        """Trapezoidal integral. A valid density integrates to 1."""
        if len(self.strikes) < 2:
            return 0.0
        tot = 0.0
        for i in range(len(self.strikes) - 1):
            dk = self.strikes[i + 1] - self.strikes[i]
            tot += 0.5 * (self.density[i] + self.density[i + 1]) * dk
        return tot

    def moment(self, order: int = 1) -> float:
        if len(self.strikes) < 2:
            return 0.0
        tot = 0.0
        for i in range(len(self.strikes) - 1):
            dk = self.strikes[i + 1] - self.strikes[i]
            a = self.density[i] * self.strikes[i] ** order
            b = self.density[i + 1] * self.strikes[i + 1] ** order
            tot += 0.5 * (a + b) * dk
        return tot

    def implied_mean(self) -> float:
        z = self.integral()
        return self.moment(1) / z if z > 0 else 0.0

    def implied_variance(self) -> float:
        z = self.integral()
        if z <= 0:
            return 0.0
        m1 = self.moment(1) / z
        m2 = self.moment(2) / z
        return max(m2 - m1 * m1, 0.0)

    def tail_probability(self, below: float) -> float:
        """Risk-neutral P(S_T < below) -- the market-implied crash probability."""
        z = self.integral()
        if z <= 0:
            return 0.0
        tot = 0.0
        for i in range(len(self.strikes) - 1):
            if self.strikes[i + 1] > below:
                break
            dk = self.strikes[i + 1] - self.strikes[i]
            tot += 0.5 * (self.density[i] + self.density[i + 1]) * dk
        return tot / z

    def to_dict(self) -> dict[str, Any]:
        return {
            "strikes": self.strikes,
            "density": self.density,
            "expiry": self.expiry,
            "rate": self.rate,
            "integral": self.integral(),
            "implied_mean": self.implied_mean(),
            "implied_variance": self.implied_variance(),
            "warnings": self.warnings,
        }


def breeden_litzenberger(
    strikes: Sequence[float], call_prices: Sequence[float], T: float, r: float
) -> RiskNeutralDensity:
    """
    Extract the risk-neutral density from call prices:

        f(K) = e^{rT} * d^2C/dK^2

    approximated by the central second difference over three consecutive strikes,

        f(K) = e^{rT} [C(K+dK) - 2C(K) + C(K-dK)] / dK^2

    which is exactly the payoff of a butterfly spread -- the result is model-free
    and holds in any arbitrage-free market.

    Two practical hazards, both reported rather than smoothed away:

      * The second difference amplifies noise. Bid-ask bounce of a few cents on
        adjacent strikes produces large density oscillations, and negative values.
      * A negative density is a genuine finding: it means the call prices violate
        convexity in strike, i.e. a butterfly arbitrage exists in the quotes. That
        is almost always stale data, and it is reported as a warning instead of
        being clipped to zero, because clipping hides bad input.
    """
    n = len(strikes)
    if n < 3:
        raise ValueError("need at least three strikes for a second difference")
    if n != len(call_prices):
        raise ValueError("strikes and call_prices must have equal length")

    ks: list[float] = []
    dens: list[float] = []
    warnings: list[str] = []
    disc = math.exp(r * T)

    for i in range(1, n - 1):
        h1 = strikes[i] - strikes[i - 1]
        h2 = strikes[i + 1] - strikes[i]
        if h1 <= 0 or h2 <= 0:
            raise ValueError("strikes must be strictly increasing")
        # Non-uniform-grid second derivative; reduces to the standard form when h1 == h2.
        d2 = 2.0 * (
            h2 * call_prices[i - 1] - (h1 + h2) * call_prices[i] + h1 * call_prices[i + 1]
        ) / (h1 * h2 * (h1 + h2))
        f = disc * d2
        ks.append(float(strikes[i]))
        dens.append(f)
        if f < 0:
            warnings.append(
                f"negative density {f:.6g} at strike {strikes[i]:g}: the call prices are "
                f"not convex in strike there, which is a butterfly arbitrage and almost "
                f"always indicates stale or crossed quotes"
            )

    rnd = RiskNeutralDensity(ks, dens, T, r, warnings)
    z = rnd.integral()
    if abs(z - 1.0) > 0.15:
        rnd.warnings.append(
            f"density integrates to {z:.4f} rather than 1.0; the strike range is likely "
            f"truncated, so tail mass is missing and moments are biased"
        )
    return rnd


def model_free_implied_variance(
    forward: float,
    strikes: Sequence[float],
    otm_prices: Sequence[float],
    T: float,
    r: float,
    k0: Optional[float] = None,
) -> float:
    """
    Model-free implied variance -- the VIX construction:

        sigma^2 = (2 e^{rT}/T) * sum_i (dK_i / K_i^2) Q(K_i) - (1/T)(F/K_0 - 1)^2

    where Q(K_i) is the out-of-the-money option price at strike K_i (puts below the
    forward, calls above) and K_0 is the largest strike at or below the forward.

    "Model-free" means it assumes no dynamics for the underlying -- unlike
    Black-Scholes implied volatility, which is the inverse of a specific model. It
    is still risk-neutral, so it still carries the variance risk premium and still
    is not a forecast of realized volatility.
    """
    if T <= 0 or forward <= 0 or len(strikes) < 2:
        return 0.0
    if k0 is None:
        below = [k for k in strikes if k <= forward]
        k0 = max(below) if below else min(strikes)

    total = 0.0
    n = len(strikes)
    for i, K in enumerate(strikes):
        if K <= 0:
            continue
        if i == 0:
            dK = strikes[1] - strikes[0]
        elif i == n - 1:
            dK = strikes[-1] - strikes[-2]
        else:
            dK = 0.5 * (strikes[i + 1] - strikes[i - 1])
        total += (dK / (K * K)) * otm_prices[i]

    return (2.0 * math.exp(r * T) / T) * total - (1.0 / T) * (forward / k0 - 1.0) ** 2


def variance_risk_premium(implied_var: float, realized_var: float) -> float:
    """
    Implied minus realized variance.

    Reliably positive on equity indices: implied volatility exceeds subsequent
    realized volatility on average, because option sellers demand compensation for
    bearing crash risk. It is the reason implied volatility should never be treated
    as an unbiased forecast, and the reason short-volatility strategies show
    attractive Sharpe ratios until they do not.
    """
    return implied_var - realized_var


def implied_vol_skew(
    S: float, T: float, r: float, strikes: Sequence[float], ivs: Sequence[float],
    *, lower_moneyness: float = 0.90, upper_moneyness: float = 1.10,
) -> float:
    """
    Skew as IV(90% moneyness) - IV(110% moneyness), by linear interpolation.

    Positive for equity indices: downside puts are systematically more expensive
    than upside calls in implied-volatility terms. A flat skew would mean the market
    prices the two tails symmetrically, which for equities it has not done since
    1987.
    """
    if len(strikes) < 2 or len(strikes) != len(ivs):
        return 0.0
    pairs = sorted(zip((k / S for k in strikes), ivs))
    ms = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]

    def interp(m: float) -> float:
        if m <= ms[0]:
            return vs[0]
        if m >= ms[-1]:
            return vs[-1]
        for i in range(len(ms) - 1):
            if ms[i] <= m <= ms[i + 1]:
                span = ms[i + 1] - ms[i]
                if span <= 0:
                    return vs[i]
                t = (m - ms[i]) / span
                return vs[i] * (1 - t) + vs[i + 1] * t
        return vs[-1]

    return interp(lower_moneyness) - interp(upper_moneyness)
