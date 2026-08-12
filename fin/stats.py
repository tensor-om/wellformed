"""
The estimator library -- statistical methodology of portfolio composition,
converted to formal mathematics.

This is the conversion layer. Every concept a portfolio manager uses to describe
composition and risk becomes an `Estimator`: a named object carrying

    * the words practitioners use for it        (surfaces)
    * its formal definition                     (latex)
    * a computable implementation               (fn)
    * its dimension                             (dim)
    * what must be stated for it to be defined  (requires)
    * what it assumes about the world           (assumptions)
    * where it silently fails                   (breaks_when)
    * how it scales across time periods         (scaling)

The last three fields are the ones that make this different from a formula sheet.
A formula sheet tells you skewness is the third standardized moment. It does not
tell you that the sample estimator has a bias of order 1/n, that it needs roughly
four times the data of a variance estimate to reach the same precision, or that on
a 36-month track record it is mostly noise. Those facts determine whether the
number belongs in an optimizer, and they are attached to the estimator here.

Design rule inherited from the rest of the pipeline: **ambiguous words do not
resolve**. "Volatility" maps to no estimator. "Realized volatility, daily,
arithmetic" maps to exactly one. The registry below contains both qualified
estimators and a separate ambiguity table naming the words that must be qualified
before anything downstream will accept them.

Stdlib only. Every formula is implemented directly rather than delegated, so the
definition and the computation cannot drift apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Optional, Sequence

from fin.algebra import Dim, Measure

Series = Sequence[float]


class Family(Enum):
    CENTRAL = "central_tendency"
    DISPERSION = "dispersion"
    SHAPE = "shape"
    TAIL = "tail_risk"
    DEPENDENCE = "dependence"
    RISK_ADJUSTED = "risk_adjusted"
    ESTIMATION = "estimation_method"
    FACTOR = "factor_structure"
    STRUCTURE = "portfolio_structure"
    IMPLIED = "forward_looking"


class Scaling(Enum):
    """
    How an estimator converts between periodicities.

    Getting this wrong is one of the most common quantitative errors in the
    industry, and it is entirely mechanical to prevent. Multiplying a Sharpe ratio
    by 12 instead of sqrt(12) inflates it by a factor of 3.46; the resulting number
    is wrong and looks plausible, which is the worst combination.
    """

    LINEAR = "linear"  # x_annual = x_period * P          (means, drift)
    SQRT = "sqrt"  # x_annual = x_period * sqrt(P)    (volatility, tracking error)
    VARIANCE = "variance"  # x_annual = x_period * P          (variance -- linear in P)
    RATIO_SQRT = "ratio_sqrt"  # x_annual = x_period * sqrt(P)    (Sharpe, Sortino, IR)
    COMPOUND = "compound"  # x_annual = (1+x)^P - 1          (geometric/compound return)
    MOMENT_DECAY = "moment_decay"  # standardized moments decay under i.i.d. aggregation
    INVARIANT = "invariant"  # unchanged                        (correlation, weights)
    NONE = "none"  # does not annualize meaningfully   (drawdown, mode)


class Shape(Enum):
    """
    What kind of object an estimator returns.

    The `dim` axis describes the *units* of a scalar quantity. It cannot describe a
    vector, a matrix, or a function -- assigning one of those a scalar dim is a
    category error (a risk-neutral density is a function, not a number). This axis
    keeps those objects out of scalar algebraic composition.
    """

    SCALAR = "scalar"
    VECTOR = "vector"      # RISK_CONTRIB, MRC -- one entry per asset
    MATRIX = "matrix"      # SHRINK_LW, CORR_MATRIX
    FUNCTION = "function"  # RND -- a density over strike; not a scalar at all


@dataclass(frozen=True)
class Estimator:
    """One statistical method, fully specified."""

    name: str
    family: Family
    surfaces: tuple[str, ...]
    latex: str
    description: str
    dim: Dim = Dim.SCALAR
    scaling: Scaling = Scaling.INVARIANT
    # Order of the standardized moment, for Scaling.MOMENT_DECAY only. Under i.i.d.
    # temporal aggregation a mean-zero standardized moment of order n decays by
    # P^{-(n-2)/2}: skewness (n=3) by 1/sqrt(P), excess kurtosis (n=4) by 1/P.
    decay_order: int = 0
    requires: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    breaks_when: tuple[str, ...] = ()
    # Most estimators return a scalar, but a few return a vector (RISK_CONTRIB,
    # MRC) or a matrix (SHRINK_LW, CORR_MATRIX). Typing this as Callable[..., float]
    # was a lie that mypy caught: callers of those four were silently working with
    # a list annotated as a float.
    fn: Optional[Callable[..., Any]] = None
    related: tuple[str, ...] = ()
    measure: Measure = Measure.PHYSICAL
    # What the estimator returns. Default SCALAR; the few non-scalar objects declare it
    # so a caller can refuse to drop them into scalar-dimensioned algebra.
    shape: Shape = Shape.SCALAR
    # For a pricing FUNCTION whose output measure depends on the measure of its
    # volatility input (Black-Scholes is a Q formula; feed it a physical vol and the
    # output is a P/Q hybrid). None means the output measure is the constant `measure`.
    measure_fn: Optional[Callable[[Measure], Measure]] = None

    @property
    def is_scalar(self) -> bool:
        """A scalar-valued quantity whose `dim` fully describes it."""
        return self.shape == Shape.SCALAR

    def output_measure(self, sigma_measure: Optional[Measure] = None) -> Measure:
        """
        The measure of this estimator's OUTPUT.

        For most estimators this is the constant `self.measure`. But a pricing function
        does not *have* a fixed measure -- it inherits one from its inputs. Black-Scholes
        is a risk-neutral formula: fed an implied (Q) vol it yields a Q price, but fed a
        historical (P) vol -- the normal way a pricer is used inside a portfolio tool --
        it yields a P/Q hybrid (MIXED). Tagging that output RISK_NEUTRAL unconditionally
        launders a physical input into a risk-neutral-labelled result, and every
        downstream measure check then passes. `measure_fn` closes that hole.
        """
        if self.measure_fn is None or sigma_measure is None:
            return self.measure
        return self.measure_fn(sigma_measure)

    def composes_with(self, other: "Estimator") -> bool:
        """
        Whether two estimators may appear in the same expression.

        NEUTRAL composes with everything; two quantities under the same measure
        compose; physical and risk-neutral do not. This is the estimator-level
        counterpart of the MEASURE gate in fin/verifier.py, exposed so that a
        caller can check BEFORE building an expression rather than after.
        """
        from fin.algebra import combine_measures

        return combine_measures(self.measure, other.measure) != Measure.INVALID

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        """
        Evaluate the estimator. Returns a float for most, a list for the vector-
        valued ones (RISK_CONTRIB, MRC) and a matrix for SHRINK_LW / CORR_MATRIX.
        """
        if self.fn is None:
            raise NotImplementedError(
                f"{self.name} has a formal definition but no closed-form estimator over a "
                f"return sample (see 'breaks_when')"
            )
        return self.fn(*args, **kwargs)

    def annualize(self, value: float, periods_per_year: float) -> float:
        """Convert a per-period estimate to annual, by this estimator's own law."""
        P = periods_per_year
        if self.scaling == Scaling.LINEAR:
            return value * P
        if self.scaling == Scaling.VARIANCE:
            return value * P
        if self.scaling in (Scaling.SQRT, Scaling.RATIO_SQRT):
            return value * math.sqrt(P)
        if self.scaling == Scaling.COMPOUND:
            # geometric/compound return: (1+g)^P - 1, NOT g*P. The linear form is only
            # correct for the arithmetic mean or the mean LOG return. math.pow (not **)
            # so the return type is float, not Any; it also correctly rejects a
            # sub-(-100%) per-period return, which cannot be compounded.
            return math.pow(1.0 + value, P) - 1.0
        if self.scaling == Scaling.MOMENT_DECAY:
            # a mean-zero standardized moment of order n decays by P^{-(n-2)/2} under
            # i.i.d. aggregation: skewness (3) by 1/sqrt(P), excess kurtosis (4) by 1/P.
            if self.decay_order == 3:
                return value / math.sqrt(P)
            if self.decay_order == 4:
                return value / P
            raise ValueError(
                f"{self.name}: MOMENT_DECAY needs decay_order 3 or 4, got {self.decay_order}"
            )
        if self.scaling == Scaling.INVARIANT:
            return value
        raise ValueError(
            f"{self.name} does not annualize. {self.breaks_when[0] if self.breaks_when else ''}"
        )


# ===========================================================================
# Numerical primitives
# ===========================================================================


def _mean(x: Series) -> float:
    return sum(x) / len(x)


def _var(x: Series, ddof: int = 1) -> float:
    n = len(x)
    if n <= ddof:
        return 0.0
    m = _mean(x)
    return sum((v - m) ** 2 for v in x) / (n - ddof)


def _std(x: Series, ddof: int = 1) -> float:
    return math.sqrt(max(_var(x, ddof), 0.0))


def _quantile(x: Series, q: float) -> float:
    """
    Linear-interpolation quantile (the 'type 7' definition, R/numpy default).

    The definition is stated because there are nine of them in common use and they
    disagree in the tails -- exactly where VaR lives. Two desks reporting "95% VaR"
    from identical data can differ purely on this choice.
    """
    if not x:
        return 0.0
    s = sorted(x)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (n - 1) * min(max(q, 0.0), 1.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[int(pos)]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def _norm_ppf(p: float) -> float:
    """
    Inverse standard normal CDF, Acklam's rational approximation.

    Accurate to ~1.15e-9 in relative error over the full range, which is far beyond
    what any return sample justifies. Implemented directly so that parametric VaR
    does not depend on an external library's tail conventions.
    """
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


def _ranks(x: Series) -> list[float]:
    """Average ranks, ties shared -- required for Spearman to be correct on ties."""
    n = len(x)
    order = sorted(range(n), key=lambda i: x[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


# ===========================================================================
# CENTRAL TENDENCY
# ===========================================================================


def arithmetic_mean(r: Series) -> float:
    return _mean(r)


def geometric_mean(r: Series) -> float:
    """
    Compound growth rate. This is what an investor actually earns; the arithmetic
    mean is what a single-period optimizer uses. They differ by roughly sigma^2/2,
    and the gap widens with volatility -- which is why a high-volatility strategy
    can have an attractive arithmetic mean and destroy capital.
    """
    prod = 1.0
    for v in r:
        if v <= -1.0:
            return -1.0  # total loss; geometric mean is undefined below -100%
        prod *= 1.0 + v
    # math.pow rather than ** because a negative base with a fractional exponent is
    # complex, so `**` is typed as returning Any. The guard above makes prod strictly
    # positive, but the type checker cannot see that -- and the guard is the reason
    # the operation is safe, so it is worth being explicit about.
    return math.pow(prod, 1.0 / len(r)) - 1.0


def harmonic_mean(x: Series) -> float:
    """Correct average for ratios quoted per-unit, e.g. P/E across a portfolio."""
    vals = [v for v in x if v != 0]
    if not vals:
        return 0.0
    return len(vals) / sum(1.0 / v for v in vals)


def median(r: Series) -> float:
    return _quantile(r, 0.5)


def mode_kde(r: Series, bandwidth: Optional[float] = None) -> float:
    """
    Modal return via Gaussian kernel density estimate, evaluated on a grid.

    Returns are continuous, so the elementary 'most frequent value' definition of
    mode does not apply -- every observation occurs once. The mode must be defined
    through a density estimate, which makes it **bandwidth-dependent**: a different
    smoothing parameter gives a different mode from identical data.

    Silverman's rule is used by default. This is the reason `mode` carries a
    PARTIAL confidence and requires `bandwidth` to be stated for reproducibility.
    """
    n = len(r)
    if n == 0:
        return 0.0
    s = _std(r)
    if bandwidth is None:
        iqr = _quantile(r, 0.75) - _quantile(r, 0.25)
        sigma_hat = min(s, iqr / 1.349) if iqr > 0 else s
        bandwidth = 0.9 * sigma_hat * n ** (-0.2) if sigma_hat > 0 else 1e-6
    if bandwidth <= 0:
        return median(r)
    lo, hi = min(r), max(r)
    grid = [lo + (hi - lo) * i / 512.0 for i in range(513)] if hi > lo else [lo]
    best_x, best_d = grid[0], -1.0
    for gx in grid:
        d = sum(math.exp(-0.5 * ((gx - v) / bandwidth) ** 2) for v in r)
        if d > best_d:
            best_d, best_x = d, gx
    return best_x


def trimmed_mean(r: Series, alpha: float = 0.05) -> float:
    """Mean after discarding the lowest and highest alpha fraction."""
    n = len(r)
    k = int(math.floor(n * alpha))
    s = sorted(r)
    core = s[k : n - k] if n - 2 * k > 0 else s
    return _mean(core)


def winsorized_mean(r: Series, alpha: float = 0.05) -> float:
    """
    Mean after replacing (rather than discarding) the tails with the surviving
    extreme values. Retains n, unlike trimming, so it is the right choice when
    sample size is itself scarce.
    """
    n = len(r)
    k = int(math.floor(n * alpha))
    s = sorted(r)
    if n - 2 * k <= 0:
        return _mean(s)
    lo, hi = s[k], s[n - k - 1]
    return _mean([min(max(v, lo), hi) for v in s])


# ===========================================================================
# DISPERSION
# ===========================================================================


def sample_variance(r: Series) -> float:
    return _var(r, ddof=1)


def population_variance(r: Series) -> float:
    return _var(r, ddof=0)


def sample_std(r: Series) -> float:
    return _std(r, ddof=1)


def mean_absolute_deviation(r: Series) -> float:
    m = _mean(r)
    return _mean([abs(v - m) for v in r])


def median_absolute_deviation(r: Series, consistent: bool = True) -> float:
    """
    MAD about the median, optionally scaled by 1.4826 so it estimates sigma for
    Gaussian data. Breakdown point 50% -- it tolerates half the sample being
    arbitrary, where the standard deviation tolerates none.
    """
    med = median(r)
    mad = median([abs(v - med) for v in r])
    return mad * 1.4826 if consistent else mad


def interquartile_range(r: Series) -> float:
    return _quantile(r, 0.75) - _quantile(r, 0.25)


def semivariance(r: Series, threshold: float = 0.0) -> float:
    """
    Second lower partial moment: dispersion counting only outcomes below the
    threshold. Markowitz preferred this to variance; it is less used mainly
    because it is not additive across assets in the way variance is, so the
    quadratic-form machinery does not apply directly.
    """
    below = [(v - threshold) ** 2 for v in r if v < threshold]
    n = len(r)
    return sum(below) / (n - 1) if n > 1 else 0.0


def downside_deviation(r: Series, mar: float = 0.0) -> float:
    return math.sqrt(max(semivariance(r, mar), 0.0))


def upside_deviation(r: Series, mar: float = 0.0) -> float:
    above = [(v - mar) ** 2 for v in r if v > mar]
    n = len(r)
    return math.sqrt(sum(above) / (n - 1)) if n > 1 else 0.0


def range_stat(r: Series) -> float:
    return max(r) - min(r)


def ewma_variance(r: Series, lam: float = 0.94) -> float:
    """
    Exponentially weighted variance, RiskMetrics recursion
    sigma^2_t = lambda*sigma^2_{t-1} + (1-lambda)*r^2_{t-1}.

    lambda = 0.94 is the RiskMetrics daily convention; 0.97 is used for monthly.
    The effective sample length is roughly 1/(1-lambda), so 0.94 means the estimate
    is dominated by the last ~17 observations regardless of how much history exists.
    """
    if not r:
        return 0.0
    var = _var(r, ddof=1)
    for v in r:
        var = lam * var + (1.0 - lam) * v * v
    return var


def ewma_volatility(r: Series, lam: float = 0.94) -> float:
    return math.sqrt(max(ewma_variance(r, lam), 0.0))


def garch11_variance(
    r: Series, omega: float = 1e-6, alpha: float = 0.08, beta: float = 0.90
) -> float:
    """
    GARCH(1,1) conditional variance at the sample end, given fixed parameters.

    Parameters are NOT fitted here: fitting requires numerical MLE, and a silently
    unconverged fit is worse than no fit. Supply parameters explicitly, or use EWMA
    (which is GARCH(1,1) with omega=0, alpha=1-lambda, beta=lambda, and no mean
    reversion).

    Stationarity requires alpha + beta < 1; the long-run variance is
    omega/(1-alpha-beta).
    """
    if alpha + beta >= 1.0:
        raise ValueError(
            f"alpha + beta = {alpha + beta:.4f} >= 1: the GARCH process is not "
            f"covariance-stationary and has no finite long-run variance"
        )
    var = omega / (1.0 - alpha - beta)
    for v in r:
        var = omega + alpha * v * v + beta * var
    return var


# ===========================================================================
# SHAPE
# ===========================================================================


def _central_moment(r: Series, order: int) -> float:
    """
    Population central moment m_k = (1/n) * sum (x - xbar)^k.

    Note the 1/n. Higher standardized moments are DEFINED on population central
    moments, not on the Bessel-corrected variance -- g1 = m3 / m2^(3/2), not
    m3 / s^3 where s uses n-1. Standardizing by the sample standard deviation
    instead inflates skewness by (n/(n-1))^(3/2) and kurtosis by (n/(n-1))^2,
    which propagates into Jarque-Bera and Cornish-Fisher.

    This function exists so the distinction is stated once and cannot drift.
    """
    n = len(r)
    if n == 0:
        return 0.0
    m = _mean(r)
    return sum((v - m) ** order for v in r) / n


def skewness(r: Series, adjusted: bool = True) -> float:
    """
    Third standardized moment, g1 = m3 / m2^(3/2), on POPULATION central moments.

    `adjusted` applies the Fisher-Pearson correction sqrt(n(n-1))/(n-2) to give G1,
    which is what Excel's SKEW and most vendors report. Unadjusted matches
    `scipy.stats.skew(x)`; adjusted matches `scipy.stats.skew(x, bias=False)`.

    Estimation cost: the standard error is approximately sqrt(6/n). On 36 monthly
    observations that is 0.41, so a reported skew of -0.5 is statistically
    indistinguishable from zero. Skewness-aware optimization on short track records
    is usually fitting noise.
    """
    n = len(r)
    if n < 3:
        return 0.0
    m2 = _central_moment(r, 2)
    if m2 <= 0:
        return 0.0
    g1 = _central_moment(r, 3) / math.pow(m2, 1.5)
    if not adjusted:
        return g1
    return math.sqrt(n * (n - 1)) / (n - 2) * g1


def kurtosis(r: Series, excess: bool = True, adjusted: bool = False) -> float:
    """
    Fourth standardized moment on POPULATION central moments: g2 = m4 / m2^2.

    `excess` subtracts 3 so a Gaussian reads 0. `adjusted` applies the
    bias correction G2 = ((n+1)*g2 + 6) * (n-1) / ((n-2)(n-3)), matching
    `scipy.stats.kurtosis(x, bias=False)`; unadjusted matches the scipy default.

    Standard error approximately sqrt(24/n) -- worse than skewness, needing roughly
    four times the data for the same precision.
    """
    n = len(r)
    if n < 4:
        return 0.0
    m2 = _central_moment(r, 2)
    if m2 <= 0:
        return 0.0
    g2_full = _central_moment(r, 4) / (m2 * m2)
    g2 = g2_full - 3.0

    if adjusted:
        if n < 5:
            return 0.0
        G2 = ((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3))
        return G2 if excess else G2 + 3.0
    return g2 if excess else g2_full


def coskewness(r: Series, m: Series) -> float:
    """
    Standardized E[(r-mu_r)(r_m-mu_m)^2] -- an asset's contribution to portfolio skew.

    Standardized by population standard deviations, consistent with `skewness`.
    Mixing the two normalizations across the moment family would make coskewness
    incomparable with the skewness it is meant to decompose.
    """
    n = min(len(r), len(m))
    mr, mm = _mean(r[:n]), _mean(m[:n])
    sr = math.sqrt(_central_moment(r[:n], 2))
    sm = math.sqrt(_central_moment(m[:n], 2))
    if sr == 0 or sm == 0:
        return 0.0
    return sum((r[i] - mr) * (m[i] - mm) ** 2 for i in range(n)) / (n * sr * sm * sm)


def cokurtosis(r: Series, m: Series) -> float:
    """Standardized by population standard deviations, consistent with `kurtosis`."""
    n = min(len(r), len(m))
    mr, mm = _mean(r[:n]), _mean(m[:n])
    sr = math.sqrt(_central_moment(r[:n], 2))
    sm = math.sqrt(_central_moment(m[:n], 2))
    if sr == 0 or sm == 0:
        return 0.0
    return sum((r[i] - mr) * (m[i] - mm) ** 3 for i in range(n)) / (n * sr * sm**3)


def jarque_bera(r: Series) -> float:
    """
    Normality test statistic JB = n/6 * (g1^2 + g2^2/4), asymptotically chi-squared(2).
    Critical value 5.99 at 95%.

    Uses the RAW g1 and g2 -- population central moments, no bias correction. That
    is the definition the chi-squared asymptotics are derived for, and it matches
    `scipy.stats.jarque_bera`. Substituting the bias-corrected G1/G2, or moments
    standardized by the n-1 standard deviation, inflates the statistic and makes
    the test reject normality too often.

    Included because "are these returns normal" governs whether parametric VaR is
    admissible at all.
    """
    n = len(r)
    if n < 4:
        return 0.0
    g1 = skewness(r, adjusted=False)
    g2 = kurtosis(r, excess=True, adjusted=False)
    return n / 6.0 * (g1 * g1 + g2 * g2 / 4.0)


# ===========================================================================
# TAIL RISK  -- the left tail
# ===========================================================================


def var_historical(r: Series, confidence: float = 0.95) -> float:
    """
    Historical Value-at-Risk: the empirical (1-c) quantile of the loss distribution,
    reported as a positive loss magnitude.

    Uses no distributional assumption, and is therefore bounded by the worst
    observation in the sample -- historical VaR can never predict a loss larger than
    one already seen. That is its principal weakness and it is structural.
    """
    return -_quantile(r, 1.0 - confidence)


def var_parametric(r: Series, confidence: float = 0.95) -> float:
    """
    Gaussian VaR: -(mu + sigma*z_{1-c}).

    Assumes normality. Since equity returns are reliably fat-tailed, this
    understates tail loss by 20-40% at the 99% level in typical samples. It is
    included because it remains widely used, and because comparing it to the
    historical figure is a fast, informative diagnostic.
    """
    mu, sd = _mean(r), _std(r)
    return -(mu + sd * _norm_ppf(1.0 - confidence))


def var_cornish_fisher(r: Series, confidence: float = 0.95) -> float:
    """
    Cornish-Fisher expansion: adjusts the Gaussian quantile for sample skew and
    excess kurtosis.

        z_cf = z + (z^2-1)S/6 + (z^3-3z)K/24 - (2z^3-5z)S^2/36

    A middle path between the parametric and historical estimators. The expansion is
    non-monotone for large |S| or |K| -- beyond roughly |S| > 1 or K > 3 the mapping
    can invert and produce a quantile that decreases as confidence increases, which
    is nonsense. That regime is exactly where fat tails matter, so this estimator is
    marked PARTIAL.
    """
    mu, sd = _mean(r), _std(r)
    S = skewness(r, adjusted=False)
    K = kurtosis(r, excess=True)
    z = _norm_ppf(1.0 - confidence)
    z_cf = (
        z
        + (z * z - 1.0) * S / 6.0
        + (z**3 - 3.0 * z) * K / 24.0
        - (2.0 * z**3 - 5.0 * z) * S * S / 36.0
    )
    return -(mu + sd * z_cf)


def cvar_historical(r: Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR / Expected Shortfall: the mean loss conditional on breaching VaR.

    Coherent in the Artzner sense -- crucially it is **subadditive**, so combining
    two portfolios can never increase it. VaR lacks this property, meaning a VaR
    limit can be gamed by splitting a position across books. That single property is
    why regulators moved from VaR to ES in the Basel framework.
    """
    q = _quantile(r, 1.0 - confidence)
    # Tail membership uses a scale-relative tolerance. CVaR is positively
    # homogeneous (CVaR(c*r) = c*CVaR(r), part of Artzner coherence), but a strict
    # `v <= q` breaks that in floating point: rescaling shifts the interpolated
    # quantile by an ulp, and an observation exactly AT the quantile flips in or
    # out of the tail, moving the tail mean discontinuously. The tolerance scales
    # with the data, so membership decisions are invariant under positive rescaling.
    eps = 1e-12 * max((abs(v) for v in r), default=0.0)
    tail = [v for v in r if v <= q + eps]
    if not tail:
        return -q
    return -_mean(tail)


def tail_ratio(r: Series, q: float = 0.05) -> float:
    """Right tail magnitude over left tail magnitude. Above 1 means upside dominates."""
    left = abs(_quantile(r, q))
    right = abs(_quantile(r, 1.0 - q))
    return right / left if left > 0 else 0.0


def hill_tail_index(r: Series, k: Optional[int] = None) -> float:
    """
    Hill estimator of the left-tail index alpha, from the k largest losses.

    A finite alpha means power-law tails; moments of order >= alpha do not exist.
    Empirical equity returns typically give alpha between 3 and 5, which implies
    finite variance but **infinite or near-infinite kurtosis** -- so a sample
    kurtosis from such data is not estimating a population quantity that exists.

    k defaults to sqrt(n). The estimate is notoriously sensitive to k, which is the
    reason it must be stated.
    """
    losses = sorted([-v for v in r if v < 0], reverse=True)
    if len(losses) < 3:
        return 0.0
    if k is None:
        k = max(2, int(math.sqrt(len(losses))))
    k = min(k, len(losses) - 1)
    xk = losses[k]
    if xk <= 0:
        return 0.0
    s = sum(math.log(losses[i] / xk) for i in range(k) if losses[i] > 0)
    return k / s if s > 0 else 0.0


def max_drawdown(r: Series) -> float:
    """
    Largest peak-to-trough decline of the cumulative compounded series, as a
    positive fraction.

    Path-dependent: unlike volatility it is not a function of the return
    distribution alone, but of the *order* in which returns arrive. Shuffling the
    sample leaves mean, variance, skew and VaR unchanged, and changes the drawdown.
    It therefore does not annualize and cannot be aggregated across sub-periods.

    One non-obvious exception, worth knowing before writing a test against it:
    drawdown IS invariant under REVERSAL. Writing

        MDD = 1 - min over contiguous windows of prod (1 + r_k)

    makes it clear -- reversal permutes the set of contiguous windows onto itself
    and a product does not care about order within a window. So drawdown is
    order-dependent in general and blind to this particular reordering.
    """
    peak, mdd, cum = 1.0, 0.0, 1.0
    for v in r:
        cum *= 1.0 + v
        peak = max(peak, cum)
        if peak > 0:
            mdd = max(mdd, (peak - cum) / peak)
    return mdd


def ulcer_index(r: Series) -> float:
    """RMS drawdown -- penalizes depth and duration together, unlike max drawdown."""
    peak, cum, sq = 1.0, 1.0, []
    for v in r:
        cum *= 1.0 + v
        peak = max(peak, cum)
        dd = (peak - cum) / peak if peak > 0 else 0.0
        sq.append(dd * dd)
    return math.sqrt(_mean(sq)) if sq else 0.0


def pain_index(r: Series) -> float:
    """Mean drawdown depth."""
    peak, cum, dd = 1.0, 1.0, []
    for v in r:
        cum *= 1.0 + v
        peak = max(peak, cum)
        dd.append((peak - cum) / peak if peak > 0 else 0.0)
    return _mean(dd) if dd else 0.0


def lower_partial_moment(r: Series, threshold: float = 0.0, order: int = 2) -> float:
    """
    LPM_n(tau) = E[max(tau - r, 0)^n]. The general family behind downside risk:
    order 0 is shortfall probability, 1 is expected shortfall below tau, 2 is
    semivariance. Making the order explicit is what lets a mandate distinguish
    'how often' from 'how badly'.
    """
    vals = [max(threshold - v, 0.0) ** order for v in r]
    return _mean(vals) if vals else 0.0


def lower_partial_moment_1(r: Series, threshold: float = 0.0) -> float:
    """LPM order 1: expected shortfall below the target. A RATE (return units)."""
    return lower_partial_moment(r, threshold, 1)


def lower_partial_moment_2(r: Series, threshold: float = 0.0) -> float:
    """LPM order 2: downside semivariance. A VARIANCE (return^2 units)."""
    return lower_partial_moment(r, threshold, 2)


def shortfall_probability(r: Series, threshold: float = 0.0) -> float:
    return sum(1 for v in r if v < threshold) / len(r) if r else 0.0


# ===========================================================================
# DEPENDENCE
# ===========================================================================


def covariance(a: Series, b: Series) -> float:
    n = min(len(a), len(b))
    ma, mb = _mean(a[:n]), _mean(b[:n])
    return sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / (n - 1) if n > 1 else 0.0


def pearson_correlation(a: Series, b: Series) -> float:
    sa, sb = _std(a), _std(b)
    return covariance(a, b) / (sa * sb) if sa > 0 and sb > 0 else 0.0


def spearman_correlation(a: Series, b: Series) -> float:
    """
    Pearson correlation of ranks. Captures any monotone relationship, not merely
    linear ones, and is robust to outliers -- which matters because a single crisis
    observation can dominate a Pearson estimate.
    """
    n = min(len(a), len(b))
    return pearson_correlation(_ranks(a[:n]), _ranks(b[:n]))


def kendall_tau(a: Series, b: Series) -> float:
    """(concordant - discordant) / C(n,2). O(n^2); intended for modest samples."""
    n = min(len(a), len(b))
    c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                c += 1
            elif s < 0:
                d += 1
    tot = n * (n - 1) / 2
    return (c - d) / tot if tot > 0 else 0.0


def tail_dependence(a: Series, b: Series, q: float = 0.05) -> float:
    """
    Empirical lower tail dependence: P(a in its lowest q | b in its lowest q).

    The single most important number that Pearson correlation cannot express. Two
    assets can show 0.3 correlation in normal conditions and near-1 tail dependence
    in a crisis. A Gaussian copula forces tail dependence to zero by construction,
    which is precisely the assumption that failed in 2008.
    """
    n = min(len(a), len(b))
    qa, qb = _quantile(a[:n], q), _quantile(b[:n], q)
    nb = sum(1 for i in range(n) if b[i] <= qb)
    if nb == 0:
        return 0.0
    both = sum(1 for i in range(n) if a[i] <= qa and b[i] <= qb)
    return both / nb


def beta_ols(r: Series, m: Series) -> float:
    """cov(r,m)/var(m). Undefined without a named benchmark."""
    vm = _var(m)
    return covariance(r, m) / vm if vm > 0 else 0.0


def downside_beta(r: Series, m: Series) -> float:
    """Beta estimated only on periods when the benchmark fell. Usually exceeds
    ordinary beta for equities -- the asymmetry that ordinary beta conceals."""
    n = min(len(r), len(m))
    idx = [i for i in range(n) if m[i] < 0]
    if len(idx) < 3:
        return 0.0
    return beta_ols([r[i] for i in idx], [m[i] for i in idx])


def r_squared(r: Series, m: Series) -> float:
    c = pearson_correlation(r, m)
    return c * c


# ===========================================================================
# RISK-ADJUSTED PERFORMANCE
# ===========================================================================


def sharpe_ratio(r: Series, rf: float = 0.0) -> float:
    """
    (mu - rf)/sigma, per period.

    rf must be quoted at the SAME periodicity as the returns. Subtracting an annual
    2% from daily returns is a common and silent error that shifts the numerator by
    roughly 80 basis points per day.
    """
    sd = _std(r)
    return (_mean(r) - rf) / sd if sd > 0 else 0.0


def sortino_ratio(r: Series, mar: float = 0.0) -> float:
    """(mu - MAR)/downside deviation. MAR is a choice: 0 and rf are both defensible
    and give materially different answers."""
    dd = downside_deviation(r, mar)
    return (_mean(r) - mar) / dd if dd > 0 else 0.0


def calmar_ratio(r: Series, periods_per_year: float = 252.0) -> float:
    """Annualized return over max drawdown."""
    mdd = max_drawdown(r)
    ann = geometric_mean(r) * periods_per_year
    return ann / mdd if mdd > 0 else 0.0


def omega_ratio(r: Series, threshold: float = 0.0) -> float:
    """
    E[(r-tau)+] / E[(tau-r)+].

    Uses the entire distribution rather than its first two moments, so unlike Sharpe
    it distinguishes portfolios with identical mean and variance but different shape.
    """
    up = sum(max(v - threshold, 0.0) for v in r)
    down = sum(max(threshold - v, 0.0) for v in r)
    return up / down if down > 0 else math.inf


def information_ratio(r: Series, b: Series) -> float:
    """Mean active return over tracking error."""
    n = min(len(r), len(b))
    active = [r[i] - b[i] for i in range(n)]
    te = _std(active)
    return _mean(active) / te if te > 0 else 0.0


def tracking_error(r: Series, b: Series) -> float:
    n = min(len(r), len(b))
    return _std([r[i] - b[i] for i in range(n)])


def treynor_ratio(r: Series, m: Series, rf: float = 0.0) -> float:
    """(mu - rf)/beta. Rewards only systematic risk, so it is the correct measure
    for a sleeve inside a diversified whole, not for a standalone portfolio."""
    b = beta_ols(r, m)
    return (_mean(r) - rf) / b if b != 0 else 0.0


def jensen_alpha(r: Series, m: Series, rf: float = 0.0) -> float:
    """mu_r - [rf + beta(mu_m - rf)] -- return unexplained by market exposure."""
    b = beta_ols(r, m)
    return _mean(r) - (rf + b * (_mean(m) - rf))


def modigliani_m2(r: Series, m: Series, rf: float = 0.0) -> float:
    """Sharpe rescaled to benchmark volatility, so it reads as a return."""
    return rf + sharpe_ratio(r, rf) * _std(m)


# ===========================================================================
# PORTFOLIO STRUCTURE
# ===========================================================================


def herfindahl(w: Series) -> float:
    return sum(x * x for x in w)


def effective_n(w: Series) -> float:
    h = herfindahl(w)
    return 1.0 / h if h > 0 else 0.0


def weight_entropy(w: Series) -> float:
    t = sum(abs(x) for x in w)
    if t <= 0:
        return 0.0
    p = [abs(x) / t for x in w if abs(x) > 0]
    return -sum(v * math.log(v) for v in p)


def portfolio_variance(w: Series, cov: Sequence[Sequence[float]]) -> float:
    n = min(len(w), len(cov))
    return sum(w[i] * cov[i][j] * w[j] for i in range(n) for j in range(n))


def portfolio_volatility(w: Series, cov: Sequence[Sequence[float]]) -> float:
    return math.sqrt(max(portfolio_variance(w, cov), 0.0))


def marginal_risk_contribution(w: Series, cov: Sequence[Sequence[float]]) -> list[float]:
    """d(sigma_p)/dw_i = (Sigma w)_i / sigma_p."""
    sp = portfolio_volatility(w, cov)
    if sp <= 0:
        return [0.0] * len(w)
    n = min(len(w), len(cov))
    return [sum(cov[i][j] * w[j] for j in range(n)) / sp for i in range(n)]


def risk_contribution(w: Series, cov: Sequence[Sequence[float]]) -> list[float]:
    """
    RC_i = w_i * (Sigma w)_i / sigma_p, which sum exactly to sigma_p by Euler's
    theorem for homogeneous functions of degree 1.

    This decomposition is the entire basis of risk parity, and it routinely reveals
    that a 60/40 portfolio carries about 90% of its risk in equities -- the
    difference between capital allocation and risk allocation.
    """
    mrc = marginal_risk_contribution(w, cov)
    return [w[i] * mrc[i] for i in range(len(mrc))]


def risk_parity_deviation(w: Series, cov: Sequence[Sequence[float]]) -> float:
    """RMS deviation of risk contributions from equality. Zero is exact risk parity."""
    rc = risk_contribution(w, cov)
    if not rc:
        return 0.0
    target = sum(rc) / len(rc)
    return math.sqrt(_mean([(x - target) ** 2 for x in rc]))


def diversification_ratio(w: Series, cov: Sequence[Sequence[float]]) -> float:
    """Weighted average asset vol over portfolio vol. 1.0 means no diversification."""
    n = min(len(w), len(cov))
    num = sum(abs(w[i]) * math.sqrt(max(cov[i][i], 0.0)) for i in range(n))
    den = portfolio_volatility(w, cov)
    return num / den if den > 1e-15 else 0.0


def active_share(w: Series, b: Series) -> float:
    """0.5*sum|w_i - b_i|. Below ~60% a fund is largely an expensive index."""
    n = min(len(w), len(b))
    return 0.5 * sum(abs(w[i] - b[i]) for i in range(n))


def turnover_l1(w_new: Series, w_old: Series, two_way: bool = False) -> float:
    """
    sum|w_new - w_old|, halved unless two-way. The factor of 2 between conventions
    is a frequent source of disagreement between managers and their cost models.
    """
    n = min(len(w_new), len(w_old))
    t = sum(abs(w_new[i] - w_old[i]) for i in range(n))
    return t if two_way else t / 2.0


# ===========================================================================
# ESTIMATION METHODS
# ===========================================================================


def ledoit_wolf_shrinkage(
    cov: Sequence[Sequence[float]], intensity: float = 0.2
) -> list[list[float]]:
    """
    Shrink the sample covariance toward a constant-correlation target:
    Sigma* = delta*F + (1-delta)*S.

    The sample covariance has O(p^2) parameters estimated from O(np) numbers, so its
    extreme eigenvalues are badly biased -- and a minimum-variance optimizer loads
    precisely onto the smallest eigenvalue, i.e. onto the worst-estimated direction.
    Shrinkage trades bias for variance and reliably improves out-of-sample results.

    `intensity` is supplied rather than derived: the optimal delta requires
    fourth-moment estimates, and an unstated automatic choice hides a real modelling
    decision.
    """
    p = len(cov)
    if p == 0:
        return []
    var = [cov[i][i] for i in range(p)]
    corrs: list[float] = []
    for i in range(p):
        for j in range(i + 1, p):
            d = math.sqrt(max(var[i], 0.0) * max(var[j], 0.0))
            if d > 0:
                corrs.append(cov[i][j] / d)
    rbar = _mean(corrs) if corrs else 0.0
    F = [
        [
            var[i] if i == j else rbar * math.sqrt(max(var[i], 0.0) * max(var[j], 0.0))
            for j in range(p)
        ]
        for i in range(p)
    ]
    d = min(max(intensity, 0.0), 1.0)
    return [[d * F[i][j] + (1 - d) * cov[i][j] for j in range(p)] for i in range(p)]


def correlation_matrix(cov: Sequence[Sequence[float]]) -> list[list[float]]:
    p = len(cov)
    sd = [math.sqrt(max(cov[i][i], 0.0)) for i in range(p)]
    return [
        [cov[i][j] / (sd[i] * sd[j]) if sd[i] > 0 and sd[j] > 0 else 0.0 for j in range(p)]
        for i in range(p)
    ]


def newey_west_variance(r: Series, lags: int = 3) -> float:
    """
    HAC variance with Bartlett weights -- corrects for autocorrelation.

    Relevant because illiquid and appraisal-priced assets (private credit, real
    estate, some hedge funds) exhibit strong positive autocorrelation from stale
    pricing. Ordinary sample variance then understates true risk substantially, and
    the resulting Sharpe ratio is flattering and false.
    """
    n = len(r)
    if n < 2:
        return 0.0
    m = _mean(r)
    g0 = sum((v - m) ** 2 for v in r) / n
    total = g0
    for L in range(1, min(lags, n - 1) + 1):
        gL = sum((r[t] - m) * (r[t - L] - m) for t in range(L, n)) / n
        total += 2.0 * (1.0 - L / (lags + 1.0)) * gL
    return max(total * n / (n - 1), 0.0)


def autocorrelation(r: Series, lag: int = 1) -> float:
    n = len(r)
    if n <= lag:
        return 0.0
    m = _mean(r)
    num = sum((r[t] - m) * (r[t - lag] - m) for t in range(lag, n))
    den = sum((v - m) ** 2 for v in r)
    return num / den if den > 0 else 0.0


# ===========================================================================
# THE REGISTRY
# ===========================================================================

_E = Estimator

REGISTRY: dict[str, Estimator] = {}


def _reg(e: Estimator) -> Estimator:
    REGISTRY[e.name] = e
    return e


# --- central tendency ------------------------------------------------------

_reg(_E(
    "MEAN_ARITH", Family.CENTRAL, ("arithmetic mean", "simple mean", "average return",
                                   "expected return", "mean return"),
    r"\hat{\mu} = \frac{1}{n}\sum_{t=1}^{n} r_t",
    "Sample arithmetic mean. The input to single-period mean-variance optimization.",
    Dim.RATE, Scaling.LINEAR, requires=("periodicity", "return_convention"),
    assumptions=("observations are identically distributed", "the mean exists"),
    breaks_when=(
        "estimation error is severe: the standard error is sigma/sqrt(n), so 10 years of "
        "monthly data on a 15%-vol asset gives a standard error of about 4.4% on an "
        "expected return of maybe 7% -- the confidence interval spans nearly the whole "
        "plausible range, which is why mean-variance optimizers are so unstable in mu",
    ),
    fn=arithmetic_mean, related=("MEAN_GEOM", "MEDIAN"),
))

_reg(_E(
    "MEAN_GEOM", Family.CENTRAL, ("geometric mean", "compound return", "cagr",
                                  "time-weighted return"),
    r"\hat{\mu}_G = \left(\prod_{t=1}^{n}(1+r_t)\right)^{1/n} - 1",
    "Compound growth rate -- what an investor actually realizes.",
    # Compounds: annual = (1+g)^P - 1, not g*P. At 1%/mo that is 12.68%, not 12.00%.
    Dim.RATE, Scaling.COMPOUND, requires=("periodicity",),
    assumptions=("returns are arithmetic, not log", "full reinvestment"),
    breaks_when=(
        "it is approximately mu - sigma^2/2, so it diverges from the arithmetic mean as "
        "volatility rises; using the arithmetic mean to project terminal wealth "
        "systematically overstates it",
        "undefined if any return is <= -100%",
    ),
    fn=geometric_mean, related=("MEAN_ARITH",),
))

_reg(_E(
    "MEAN_HARMONIC", Family.CENTRAL, ("harmonic mean",),
    r"\hat{\mu}_H = \frac{n}{\sum_{i=1}^{n} 1/x_i}",
    "Correct average for per-unit ratios such as portfolio P/E.",
    Dim.SCALAR, Scaling.INVARIANT,
    assumptions=("input is a cross-section of positive multiples (e.g. P/E), NOT a "
                 "return series -- SCALAR/INVARIANT is correct for that use and the "
                 "harmonic mean of returns is meaningless (undefined at 0, sign-unstable)",),
    breaks_when=("undefined at zero; unstable when values straddle zero, as negative "
                 "earnings do for P/E",),
    fn=harmonic_mean,
))

_reg(_E(
    "MEDIAN", Family.CENTRAL, ("median", "median return", "50th percentile"),
    r"\hat{m} = F^{-1}(0.5)",
    "Middle order statistic. Breakdown point 50%.",
    Dim.RATE, Scaling.NONE,
    assumptions=("none beyond a well-defined distribution",),
    breaks_when=("does not aggregate: the median of a portfolio is not the weighted "
                 "median of its holdings, so it cannot enter a linear objective",),
    fn=median, related=("MEAN_ARITH", "MODE"),
))

_reg(_E(
    "MODE", Family.CENTRAL, ("mode", "modal return", "most likely return"),
    r"\hat{M} = \arg\max_{x} \hat{f}(x), \quad "
    r"\hat{f}(x) = \frac{1}{nh}\sum_{t=1}^{n} K\!\left(\frac{x-r_t}{h}\right)",
    "Modal return via kernel density estimate.",
    Dim.RATE, Scaling.NONE, requires=("bandwidth",),
    assumptions=("the density is unimodal", "the bandwidth is stated"),
    breaks_when=(
        "returns are continuous, so the elementary 'most frequent value' definition does "
        "not apply -- every observation occurs exactly once. The mode exists only "
        "relative to a density estimate and is bandwidth-dependent: the same data give "
        "different modes under different smoothing. This is why it carries PARTIAL "
        "confidence and why the bandwidth must be recorded.",
        "multimodal return distributions (regime mixtures) make the argmax unstable",
    ),
    fn=mode_kde, related=("MEDIAN",),
))

_reg(_E(
    "MEAN_TRIMMED", Family.CENTRAL, ("trimmed mean", "truncated mean"),
    r"\hat{\mu}_{\alpha} = \frac{1}{n-2k}\sum_{t=k+1}^{n-k} r_{(t)}, \quad k=\lfloor \alpha n \rfloor",
    "Mean after discarding the alpha fraction in each tail.",
    Dim.RATE, Scaling.LINEAR, requires=("alpha", "periodicity"),
    breaks_when=("discards precisely the crisis observations that matter most for risk",),
    fn=trimmed_mean, related=("MEAN_WINSOR",),
))

_reg(_E(
    "MEAN_WINSOR", Family.CENTRAL, ("winsorized mean", "winsorised mean"),
    r"\hat{\mu}_W = \frac{1}{n}\sum_{t=1}^{n} \min\!\left(\max(r_t, r_{(k)}), r_{(n-k)}\right)",
    "Mean after replacing tails with the surviving extremes; preserves n.",
    Dim.RATE, Scaling.LINEAR, requires=("alpha", "periodicity"),
    fn=winsorized_mean, related=("MEAN_TRIMMED",),
))

# --- dispersion -------------------------------------------------------------

_reg(_E(
    "VAR_SAMPLE", Family.DISPERSION, ("sample variance", "variance"),
    r"\hat{\sigma}^2 = \frac{1}{n-1}\sum_{t=1}^{n}(r_t - \hat{\mu})^2",
    "Unbiased sample variance (Bessel-corrected).",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("periodicity", "return_convention"),
    assumptions=("finite second moment", "independent observations"),
    breaks_when=(
        "treats upside and downside symmetrically, which no investor does",
        "the n-1 vs n choice matters at small n and vendors disagree",
        "autocorrelated returns make it understate true multi-period risk -- see NW_VAR",
    ),
    fn=sample_variance, related=("VOL_SAMPLE", "SEMIVARIANCE"),
))

_reg(_E(
    "VOL_SAMPLE", Family.DISPERSION, ("realized volatility", "sample volatility",
                                      "standard deviation", "stdev", "historical volatility"),
    r"\hat{\sigma} = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}(r_t - \hat{\mu})^2}",
    "Sample standard deviation of returns.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity", "return_convention"),
    assumptions=("i.i.d. returns for the sqrt-of-time scaling to hold",),
    breaks_when=(
        "the sqrt(T) scaling assumes zero autocorrelation; with positive autocorrelation "
        "it understates longer-horizon risk and with mean reversion it overstates it",
        "volatility clusters, so a single unconditional number describes neither the "
        "calm regime nor the stressed one",
    ),
    fn=sample_std, related=("VAR_SAMPLE", "VOL_EWMA", "DOWNSIDE_DEV"),
))

_reg(_E(
    "VOL_EWMA", Family.DISPERSION, ("ewma volatility", "exponentially weighted volatility",
                                    "riskmetrics volatility"),
    r"\hat{\sigma}^2_t = \lambda\hat{\sigma}^2_{t-1} + (1-\lambda)r_{t-1}^2",
    "Exponentially weighted volatility (RiskMetrics).",
    Dim.VOLATILITY, Scaling.SQRT, requires=("lambda", "periodicity", "return_convention"),
    assumptions=("lambda is stated; 0.94 daily and 0.97 monthly are the conventions",),
    breaks_when=(
        "effective sample length is about 1/(1-lambda), so lambda=0.94 uses roughly the "
        "last 17 observations no matter how much history exists",
        "has no mean reversion, so it never returns toward a long-run level -- the "
        "difference from GARCH",
    ),
    fn=ewma_volatility, related=("VOL_SAMPLE", "GARCH_VAR"),
))

_reg(_E(
    "GARCH_VAR", Family.DISPERSION, ("garch volatility", "garch(1,1)", "conditional volatility"),
    r"\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta\sigma_{t-1}^2, \quad \alpha+\beta<1",
    "GARCH(1,1) conditional variance with mean reversion to omega/(1-alpha-beta).",
    # A conditional variance does NOT scale by P: the h-period variance is
    # sum_i E[sigma^2_{t+i}], which mean-reverts to the unconditional level and equals
    # h*sigma^2_t only when today already sits there. x P is the very approximation
    # GARCH exists to correct, so refuse to annualize (a model-specific aggregator is
    # the correct object, deferred to a later pass).
    Dim.VARIANCE, Scaling.NONE, requires=("omega", "alpha", "beta", "periodicity"),
    assumptions=("alpha + beta < 1 for covariance stationarity",
                 "conditional variance mean-reverts, so it has no P-linear annualization",),
    breaks_when=(
        "parameters must be fitted by numerical MLE; a silently unconverged fit produces "
        "confident nonsense, which is why they are required arguments here rather than "
        "estimated in-line",
        "alpha + beta >= 1 (IGARCH) means no finite long-run variance",
    ),
    fn=garch11_variance, related=("VOL_EWMA",),
))

_reg(_E(
    "MAD_MEAN", Family.DISPERSION, ("mean absolute deviation", "average absolute deviation"),
    r"\text{MAD} = \frac{1}{n}\sum_{t=1}^{n}|r_t - \hat{\mu}|",
    "Mean absolute deviation; for Gaussian data equals sigma*sqrt(2/pi).",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity",),
    breaks_when=("not differentiable at the mean, so it needs an LP rather than a QP",),
    fn=mean_absolute_deviation, related=("VOL_SAMPLE", "MAD_MEDIAN"),
))

_reg(_E(
    "MAD_MEDIAN", Family.DISPERSION, ("median absolute deviation", "robust volatility"),
    r"\text{MAD}_{med} = 1.4826 \cdot \text{med}\left(|r_t - \text{med}(r)|\right)",
    "Median absolute deviation, scaled for Gaussian consistency. Breakdown point 50%.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity",),
    breaks_when=("the 1.4826 factor is Gaussian-specific and misleading for fat tails",),
    fn=median_absolute_deviation, related=("MAD_MEAN", "IQR"),
))

_reg(_E(
    "IQR", Family.DISPERSION, ("interquartile range", "iqr"),
    r"\text{IQR} = F^{-1}(0.75) - F^{-1}(0.25)",
    "Interquartile range -- dispersion ignoring both tails entirely.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity",), fn=interquartile_range,
    breaks_when=("by construction blind to tail risk",),
))

_reg(_E(
    "SEMIVARIANCE", Family.DISPERSION, ("semivariance", "downside variance"),
    r"\text{SV}_\tau = \frac{1}{n-1}\sum_{r_t<\tau}(r_t-\tau)^2",
    "Second lower partial moment -- variance counting only downside.",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("threshold", "periodicity"),
    assumptions=("the threshold tau is stated; 0 and the mean are both common",),
    breaks_when=(
        "not additive across assets the way covariance is, so the elegant w'Sigma w "
        "machinery has no exact semivariance analog -- co-semivariance depends on the "
        "portfolio weights themselves, making the optimization endogenous",
        "uses only the subsample below tau, so effective n is roughly halved",
    ),
    fn=semivariance, related=("DOWNSIDE_DEV", "LPM2"),
))

_reg(_E(
    "DOWNSIDE_DEV", Family.DISPERSION, ("downside deviation", "downside risk",
                                        "semi-deviation"),
    r"\text{DD}_\tau = \sqrt{\frac{1}{n-1}\sum_{r_t<\tau}(r_t-\tau)^2}",
    "Square root of semivariance; the denominator of the Sortino ratio.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("mar", "periodicity"),
    fn=downside_deviation, related=("SEMIVARIANCE", "SORTINO"),
))

# The general LPM_n family is split by order because its DIMENSION is order-dependent
# (order 0 a probability, 1 a rate, 2 a variance): no single static dim can be correct.
# Order 0 is already SHORTFALL_PROB. Bare "lpm" / "lower partial moment" is deliberately
# left unmapped -- the order is required, and guessing it would defeat refuse-rather-
# than-guess.
_reg(_E(
    "LPM1", Family.DISPERSION, ("lower partial moment order 1", "expected shortfall below target"),
    r"\text{LPM}_1(\tau) = \frac{1}{T}\sum_{t=1}^{T}\max(\tau-r_t,0)",
    "Expected shortfall below a target return -- the downside first moment.",
    # A truncated downside mean; RATE units. It has no clean aggregation law (the
    # truncation does not commute with time aggregation), so it does not annualize.
    Dim.RATE, Scaling.NONE, requires=("threshold",),
    fn=lower_partial_moment_1, related=("SHORTFALL_PROB", "LPM2"),
))

_reg(_E(
    "LPM2", Family.DISPERSION, ("lower partial moment order 2", "downside semivariance"),
    r"\text{LPM}_2(\tau) = \frac{1}{T}\sum_{t=1}^{T}\max(\tau-r_t,0)^2",
    "Downside semivariance about a target -- the downside second moment.",
    # return^2 units, so VARIANCE. x P annualization holds only if the target is
    # re-expressed per period alongside it (same caveat as SEMIVARIANCE).
    Dim.VARIANCE, Scaling.VARIANCE, requires=("threshold", "periodicity"),
    assumptions=("x P scaling requires the target/MAR re-expressed per period",),
    fn=lower_partial_moment_2, related=("SEMIVARIANCE", "DOWNSIDE_DEV"),
))

_reg(_E(
    "NW_VAR", Family.ESTIMATION, ("newey-west variance", "hac variance",
                                  "autocorrelation-adjusted variance"),
    r"\hat{\sigma}^2_{NW} = \gamma_0 + 2\sum_{L=1}^{q}\left(1-\frac{L}{q+1}\right)\gamma_L",
    "Heteroskedasticity- and autocorrelation-consistent variance, Bartlett kernel.",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("lags", "periodicity"),
    assumptions=(
        "returns a PER-PERIOD long-run (HAC) variance -- the spectral density at "
        "frequency zero. x P annualization is only correct under that reading; if a "
        "caller instead treats the output as already summed to a horizon, x P "
        "double-counts the autocovariance terms NW exists to capture.",
    ),
    breaks_when=(
        "the lag choice q is discretionary and materially changes the answer",
        "can be negative in small samples without the Bartlett weighting",
    ),
    fn=newey_west_variance,
    related=("VAR_SAMPLE", "AUTOCORR"),
))

# --- shape ------------------------------------------------------------------

_reg(_E(
    "SKEW", Family.SHAPE, ("skewness", "skew", "third moment"),
    r"\hat{S} = \frac{\sqrt{n(n-1)}}{n-2}\cdot\frac{\frac{1}{n}\sum(r_t-\hat{\mu})^3}{\hat{\sigma}^3}",
    "Sample skewness, Fisher-Pearson adjusted. Negative means a long left tail.",
    # Scale-invariant but NOT horizon-invariant: under i.i.d. aggregation skew decays
    # to 0 as skew_1/sqrt(P) (central limit theorem). Monthly and annual skew differ.
    Dim.SCALAR, Scaling.MOMENT_DECAY, decay_order=3, requires=("periodicity",),
    assumptions=("finite third moment", "i.i.d. returns for the sqrt(P) decay to hold"),
    breaks_when=(
        "standard error is roughly sqrt(6/n): on 36 monthly observations that is 0.41, so "
        "a reported skew of -0.5 is not distinguishable from zero",
        "if the tail index alpha is below 3 the third moment does not exist and the "
        "sample statistic is estimating nothing",
    ),
    fn=skewness, related=("KURT", "HILL_ALPHA"),
))

_reg(_E(
    "KURT", Family.SHAPE, ("kurtosis", "excess kurtosis", "fourth moment", "fat tails"),
    r"\hat{K} = \frac{\frac{1}{n}\sum(r_t-\hat{\mu})^4}{\hat{\sigma}^4} - 3",
    "Excess kurtosis; 0 for a Gaussian, positive for fat tails.",
    # Excess kurtosis (Gaussian = 0) decays to 0 as excess_kurt_1/P under i.i.d.
    # aggregation. The /P law is correct BECAUSE this is the excess (mean-zero) form.
    Dim.SCALAR, Scaling.MOMENT_DECAY, decay_order=4, requires=("periodicity",),
    assumptions=("finite fourth moment", "i.i.d. returns for the 1/P decay to hold"),
    breaks_when=(
        "standard error is roughly sqrt(24/n) -- four times the data needed for the same "
        "precision as skewness",
        "equity tail indices of 3 to 5 imply the fourth moment may not exist at all, in "
        "which case the sample kurtosis diverges as n grows rather than converging",
    ),
    fn=kurtosis, related=("SKEW", "JB", "HILL_ALPHA"),
))

_reg(_E(
    "COSKEW", Family.SHAPE, ("coskewness", "co-skewness"),
    r"\text{CoS}_{i,m} = \frac{E[(r_i-\mu_i)(r_m-\mu_m)^2]}{\sigma_i\sigma_m^2}",
    "Asset's contribution to portfolio skewness.",
    # Standardized third co-moment; its Gaussian value is 0 (odd co-moment), so it
    # decays like skewness, ~1/sqrt(P) under i.i.d. aggregation.
    Dim.SCALAR, Scaling.MOMENT_DECAY, decay_order=3, requires=("benchmark", "periodicity"),
    fn=coskewness, related=("SKEW",),
))

_reg(_E(
    "COKURT", Family.SHAPE, ("cokurtosis", "co-kurtosis"),
    r"\text{CoK}_{i,m} = \frac{E[(r_i-\mu_i)(r_m-\mu_m)^3]}{\sigma_i\sigma_m^3}",
    "Asset's contribution to portfolio kurtosis.",
    # NOT excess-centered: this standardized fourth co-moment has Gaussian value 3*rho
    # (Isserlis), so it does NOT decay to 0 -- a 1/P law (as used for excess KURT) would
    # over-shrink it toward 0 instead of toward 3*rho. No clean single law, so refuse.
    Dim.SCALAR, Scaling.NONE, requires=("benchmark",),
    breaks_when=("the full cokurtosis tensor has p^4 entries -- 10,000 for 10 assets, from "
                 "far fewer observations; it is essentially unestimable at scale",
                 "not excess-centered, so it has no clean aggregation-decay law",),
    fn=cokurtosis, related=("KURT",),
))

_reg(_E(
    "JB", Family.SHAPE, ("jarque-bera", "normality test"),
    r"\text{JB} = \frac{n}{6}\left(\hat{S}^2 + \frac{\hat{K}^2}{4}\right) \sim \chi^2_2",
    "Normality test statistic; critical value 5.99 at 95%.",
    # A test statistic that grows linearly in sample size n -- "invariant under
    # annualization" is meaningless for it. It does not annualize.
    Dim.SCALAR, Scaling.NONE,
    breaks_when=("at large n it rejects normality for economically trivial deviations",),
    fn=jarque_bera, related=("SKEW", "KURT"),
))

# --- tail risk ---------------------------------------------------------------

_reg(_E(
    "VAR_HIST", Family.TAIL, ("historical var", "empirical var", "historical value at risk"),
    r"\text{VaR}_c = -F^{-1}(1-c)",
    "Historical Value-at-Risk from the empirical quantile.",
    Dim.RATE, Scaling.SQRT, requires=("confidence_level", "horizon", "periodicity", "quantile_definition"),
    assumptions=("the sample period represents the risk being measured",),
    breaks_when=(
        "bounded by the worst observation -- it structurally cannot predict a loss larger "
        "than one already seen",
        "not subadditive: VaR(A+B) can exceed VaR(A)+VaR(B), so a VaR limit is gameable "
        "by splitting a position across books",
        "nine quantile definitions are in common use and they disagree in the tail",
    ),
    fn=var_historical, related=("VAR_PARAM", "CVAR_HIST"),
))

_reg(_E(
    "VAR_PARAM", Family.TAIL, ("parametric var", "gaussian var", "variance-covariance var"),
    r"\text{VaR}_c = -\left(\hat{\mu} + \hat{\sigma}\,\Phi^{-1}(1-c)\right)",
    "Gaussian Value-at-Risk.",
    Dim.RATE, Scaling.SQRT, requires=("confidence_level", "horizon", "periodicity"),
    assumptions=("returns are normally distributed -- reliably false",),
    breaks_when=(
        "understates tail loss by 20-40% at 99% for typical equity samples, because it "
        "assumes away the fat tails that produce the loss",
    ),
    fn=var_parametric, related=("VAR_HIST", "VAR_CF"),
))

_reg(_E(
    "VAR_CF", Family.TAIL, ("cornish-fisher var", "modified var"),
    r"z_{CF} = z + \frac{(z^2-1)\hat{S}}{6} + \frac{(z^3-3z)\hat{K}}{24} "
    r"- \frac{(2z^3-5z)\hat{S}^2}{36}",
    "Cornish-Fisher VaR: Gaussian quantile corrected for skew and kurtosis.",
    # Not sqrt(P): the expansion injects skew and kurtosis, which are themselves
    # horizon-dependent (under i.i.d. aggregation S ~ P^-1/2, excess K ~ P^-1). A flat
    # sqrt(P) is internally contradictory -- the moments must be aggregated first, then
    # the expansion re-applied. Refuse to annualize with a single law.
    Dim.RATE, Scaling.NONE, requires=("confidence_level", "horizon", "periodicity"),
    breaks_when=(
        "the expansion is non-monotone for large |S| or K: beyond roughly |S|>1 or K>3 the "
        "quantile mapping can invert, producing a VaR that falls as confidence rises. That "
        "regime is exactly where fat tails matter, so the correction fails where it is "
        "most needed.",
    ),
    fn=var_cornish_fisher, related=("VAR_PARAM", "SKEW", "KURT"),
))

_reg(_E(
    "CVAR_HIST", Family.TAIL, ("cvar", "conditional var", "expected shortfall",
                               "expected tail loss", "es"),
    r"\text{CVaR}_c = -E\!\left[r \mid r \leq F^{-1}(1-c)\right]",
    "Expected Shortfall -- mean loss conditional on breaching VaR.",
    Dim.RATE, Scaling.SQRT, requires=("confidence_level", "horizon", "periodicity"),
    assumptions=("enough tail observations to average: at 99% on 250 days, 2.5 points",),
    breaks_when=(
        "the tail average is computed from very few points, so it is noisy at high "
        "confidence even though it is theoretically superior to VaR",
    ),
    fn=cvar_historical, related=("VAR_HIST",),
))

_reg(_E(
    "TAIL_RATIO", Family.TAIL, ("tail ratio", "gain-loss ratio at quantile"),
    r"\text{TR}_q = \frac{|F^{-1}(1-q)|}{|F^{-1}(q)|}",
    "Right-tail magnitude over left-tail magnitude; above 1 means upside dominates.",
    # A ratio of upper/lower quantiles inherits the skewness decay and converges toward
    # 1 under aggregation -- not horizon-invariant, and no clean multiplicative law.
    Dim.SCALAR, Scaling.NONE, requires=("quantile",), fn=tail_ratio,
))

_reg(_E(
    "HILL_ALPHA", Family.TAIL, ("hill estimator", "tail index", "power law exponent"),
    r"\hat{\alpha}^{-1} = \frac{1}{k}\sum_{i=1}^{k}\ln\frac{X_{(i)}}{X_{(k)}}",
    "Hill estimator of the left-tail index from the k largest losses.",
    # Genuinely aggregation-invariant: the tail index of a sum of i.i.d. regularly-
    # varying variables is preserved (Feller's convolution theorem), so unlike the
    # standardized moments it does NOT decay with horizon. Do not "fix" this to decay.
    Dim.SCALAR, Scaling.INVARIANT, requires=("k",),
    assumptions=("the tail is regularly varying (power-law)",
                 "tail index is preserved under i.i.d. convolution (Feller)",),
    breaks_when=(
        "notoriously sensitive to k -- the choice of how far into the tail to start",
        "determines which moments exist: alpha near 4 (typical for equities) means the "
        "fourth moment is borderline and sample kurtosis is unreliable by construction",
    ),
    fn=hill_tail_index, related=("KURT",),
))

_reg(_E(
    "MAX_DD", Family.TAIL, ("max drawdown", "maximum drawdown", "peak to trough"),
    r"\text{MDD} = \max_{t}\left(\frac{\max_{s\leq t}V_s - V_t}{\max_{s\leq t}V_s}\right)",
    "Largest peak-to-trough decline of cumulative wealth.",
    Dim.RATE, Scaling.NONE, requires=("periodicity",),  # a percentage loss, in return units
    assumptions=("the observed path is representative -- a single realization",),
    breaks_when=(
        "path-dependent: shuffling the returns leaves mean, variance, skew and VaR "
        "unchanged and changes the drawdown. It is a statistic of one particular ordering, "
        "which is why it neither annualizes nor aggregates.",
        "grows mechanically with sample length, so comparing across track records of "
        "different lengths is invalid",
    ),
    fn=max_drawdown, related=("ULCER", "CALMAR"),
))

_reg(_E(
    "ULCER", Family.TAIL, ("ulcer index",),
    r"\text{UI} = \sqrt{\frac{1}{n}\sum_{t=1}^{n} D_t^2}",
    "RMS drawdown -- penalizes depth and duration jointly.",
    Dim.RATE, Scaling.NONE, fn=ulcer_index, related=("MAX_DD", "PAIN"),  # RMS of drawdown %
))

_reg(_E(
    "PAIN", Family.TAIL, ("pain index", "average drawdown"),
    r"\text{PI} = \frac{1}{n}\sum_{t=1}^{n} D_t",
    "Mean drawdown depth.",
    Dim.RATE, Scaling.NONE, fn=pain_index, related=("ULCER",),  # mean drawdown %, return units
))

_reg(_E(
    "SHORTFALL_PROB", Family.TAIL, ("shortfall probability", "probability of loss",
                                    "downside frequency"),
    r"P(r < \tau) = \frac{1}{n}\sum_{t=1}^{n}\mathbb{1}\{r_t<\tau\}",
    "Frequency of falling below the threshold -- LPM of order 0.",
    Dim.SCALAR, Scaling.NONE, requires=("threshold",),
    breaks_when=("says how often, never how badly -- a strategy losing 1% weekly and one "
                 "losing 40% weekly are indistinguishable here",),
    fn=shortfall_probability, related=("LPM1",),
))

# --- dependence ---------------------------------------------------------------

_reg(_E(
    "COV_SAMPLE", Family.DEPENDENCE, ("covariance", "sample covariance", "covariance matrix"),
    r"\hat{\Sigma}_{ij} = \frac{1}{n-1}\sum_{t=1}^{n}(r_{it}-\hat{\mu}_i)(r_{jt}-\hat{\mu}_j)",
    "Sample covariance matrix -- the core input to mean-variance optimization.",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("periodicity", "return_convention"),
    assumptions=("stationarity", "n > p for non-singularity"),
    breaks_when=(
        "p(p+1)/2 parameters from np observations: for 100 assets that is 5,050 parameters, "
        "so 250 days of data is hopeless",
        "singular whenever n <= p, and minimum-variance optimizers load onto the smallest "
        "eigenvalue -- the worst-estimated direction. This is why shrinkage is not optional "
        "at scale.",
    ),
    fn=covariance, related=("CORR_PEARSON", "SHRINK_LW"),
))

_reg(_E(
    "CORR_PEARSON", Family.DEPENDENCE, ("correlation", "pearson correlation", "linear correlation"),
    r"\rho_{ij} = \frac{\text{Cov}(r_i,r_j)}{\sigma_i\sigma_j}",
    "Pearson product-moment correlation.",
    Dim.SCALAR, Scaling.INVARIANT,
    assumptions=("the relationship is linear", "finite second moments"),
    breaks_when=(
        "measures only linear dependence: two variables can be perfectly dependent and "
        "have zero Pearson correlation",
        "not robust -- a single crisis observation can dominate the estimate",
        "says nothing about tail co-movement, which is what actually matters in a crisis",
    ),
    fn=pearson_correlation, related=("CORR_SPEARMAN", "TAIL_DEP"),
))

_reg(_E(
    "CORR_SPEARMAN", Family.DEPENDENCE, ("spearman correlation", "rank correlation"),
    r"\rho_S = \text{Pearson}\left(\text{rank}(r_i), \text{rank}(r_j)\right)",
    "Rank correlation -- captures any monotone relationship, robust to outliers.",
    Dim.SCALAR, Scaling.INVARIANT, fn=spearman_correlation,
    related=("CORR_PEARSON", "KENDALL_TAU"),
))

_reg(_E(
    "KENDALL_TAU", Family.DEPENDENCE, ("kendall tau", "kendall's tau", "concordance"),
    r"\tau = \frac{n_c - n_d}{\binom{n}{2}}",
    "Concordance-based rank correlation; the natural input to copula fitting.",
    Dim.SCALAR, Scaling.INVARIANT, fn=kendall_tau,
    breaks_when=("O(n^2) to compute",), related=("CORR_SPEARMAN",),
))

_reg(_E(
    "TAIL_DEP", Family.DEPENDENCE, ("tail dependence", "lower tail dependence",
                                    "crisis correlation", "left tail dependence"),
    r"\lambda_L = \lim_{q\to 0^+} P\!\left(r_i \leq F_i^{-1}(q) \mid r_j \leq F_j^{-1}(q)\right)",
    "Probability of joint tail events -- co-movement when it matters.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("quantile",),
    assumptions=("enough joint tail observations to estimate the conditional frequency",),
    breaks_when=(
        "the empirical estimate uses only observations in the joint tail, so it is very "
        "noisy -- at q=0.05 on 250 days there are about 12 conditioning points",
        "a Gaussian copula forces lambda_L = 0 by construction regardless of correlation; "
        "assuming Gaussian dependence assumes crises away, which is the modelling error "
        "at the centre of 2008",
    ),
    fn=tail_dependence, related=("CORR_PEARSON",),
))

_reg(_E(
    "BETA_OLS", Family.DEPENDENCE, ("beta", "market beta", "systematic risk"),
    r"\hat{\beta} = \frac{\text{Cov}(r_p, r_m)}{\text{Var}(r_m)}",
    "OLS slope against a named benchmark.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("benchmark", "periodicity"),
    assumptions=("a single-factor world", "a stable relationship over the estimation window"),
    breaks_when=(
        "undefined without naming the benchmark, and the choice materially changes it",
        "unstable over time; the estimate is a backward-looking average of a moving quantity",
        "symmetric by construction -- see DOWNSIDE_BETA for the asymmetry it hides",
    ),
    fn=beta_ols, related=("DOWNSIDE_BETA", "TREYNOR", "JENSEN_ALPHA"),
))

_reg(_E(
    "DOWNSIDE_BETA", Family.DEPENDENCE, ("downside beta", "bear beta"),
    r"\beta^- = \frac{\text{Cov}(r_p, r_m \mid r_m<0)}{\text{Var}(r_m \mid r_m<0)}",
    "Beta estimated only on benchmark-down periods.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("benchmark", "periodicity"),
    breaks_when=("uses only half the sample, roughly doubling the standard error",),
    fn=downside_beta, related=("BETA_OLS",),
))

_reg(_E(
    "R2", Family.DEPENDENCE, ("r-squared", "r2", "coefficient of determination"),
    r"R^2 = \rho^2", "Fraction of variance explained by the benchmark.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("benchmark",), fn=r_squared,
))

_reg(_E(
    "AUTOCORR", Family.DEPENDENCE, ("autocorrelation", "serial correlation", "ar(1)"),
    r"\rho_k = \frac{\sum_{t=k+1}^{n}(r_t-\hat{\mu})(r_{t-k}-\hat{\mu})}{\sum_{t=1}^{n}(r_t-\hat{\mu})^2}",
    "Lag-k serial correlation.",
    # A lag-k autocorrelation has no annualization rule -- it is not "unchanged under
    # annualization" (that is INVARIANT's meaning), it simply does not convert.
    Dim.SCALAR, Scaling.NONE, requires=("lag",),
    breaks_when=(
        "high positive autocorrelation usually signals stale or appraisal pricing rather "
        "than genuine predictability; it deflates measured volatility and inflates Sharpe",
    ),
    fn=autocorrelation, related=("NW_VAR",),
))

# --- risk-adjusted -------------------------------------------------------------

_reg(_E(
    "SHARPE", Family.RISK_ADJUSTED, ("sharpe", "sharpe ratio", "risk adjusted return"),
    r"\text{SR} = \frac{\hat{\mu} - r_f}{\hat{\sigma}}",
    "Excess return per unit of total volatility.",
    Dim.SCALAR, Scaling.RATIO_SQRT, requires=("risk_free_rate", "periodicity"),
    assumptions=("returns are adequately described by their first two moments",),
    breaks_when=(
        "rf must be at the same periodicity as the returns; mixing an annual rf with daily "
        "returns is a common silent error",
        "annualizes by sqrt(P), not P -- multiplying a monthly Sharpe by 12 instead of "
        "sqrt(12) inflates it by 3.46x",
        "blind to skew and kurtosis: a short-volatility strategy shows a superb Sharpe "
        "right up until it does not",
        "meaningless for negative excess returns -- more volatility improves the ratio",
    ),
    fn=sharpe_ratio, related=("SORTINO", "INFO_RATIO", "OMEGA"),
))

_reg(_E(
    "SORTINO", Family.RISK_ADJUSTED, ("sortino", "sortino ratio"),
    r"\text{Sortino} = \frac{\hat{\mu} - \text{MAR}}{\text{DD}_{\text{MAR}}}",
    "Excess return over downside deviation only.",
    Dim.SCALAR, Scaling.RATIO_SQRT, requires=("mar", "periodicity"),
    breaks_when=(
        "MAR is a free choice -- 0 and rf are both defensible and give different answers, "
        "so two 'Sortino ratios' are often not comparable",
        "the denominator uses only the downside subsample, roughly halving effective n",
    ),
    fn=sortino_ratio, related=("SHARPE", "DOWNSIDE_DEV"),
))

_reg(_E(
    "CALMAR", Family.RISK_ADJUSTED, ("calmar", "calmar ratio", "return over max drawdown"),
    r"\text{Calmar} = \frac{\hat{\mu}_{ann}}{\text{MDD}}",
    "Annualized return over maximum drawdown.",
    Dim.SCALAR, Scaling.NONE, requires=("periodicity", "window"),
    breaks_when=("inherits the path-dependence of MDD and its growth with sample length, so "
                 "it is not comparable across track records of different lengths",),
    fn=calmar_ratio, related=("MAX_DD",),
))

_reg(_E(
    "OMEGA", Family.RISK_ADJUSTED, ("omega", "omega ratio", "gain-loss ratio"),
    r"\Omega(\tau) = \frac{\int_\tau^\infty (1-F(x))dx}{\int_{-\infty}^\tau F(x)dx} "
    r"= \frac{E[(r-\tau)^+]}{E[(\tau-r)^+]}",
    "Probability-weighted gains over losses relative to a threshold.",
    Dim.SCALAR, Scaling.NONE, requires=("threshold",),
    assumptions=("the threshold is stated",),
    breaks_when=("uses the whole distribution, so unlike Sharpe it distinguishes portfolios "
                 "with equal mean and variance but different shape -- at the cost of being "
                 "threshold-dependent",),
    fn=omega_ratio, related=("SHARPE",),
))

_reg(_E(
    "INFO_RATIO", Family.RISK_ADJUSTED, ("information ratio", "ir", "active return per risk"),
    r"\text{IR} = \frac{\hat{\mu}_{active}}{\text{TE}}, \quad "
    r"r_{active,t} = r_{p,t} - r_{b,t}",
    "Active return per unit of tracking error.",
    Dim.SCALAR, Scaling.RATIO_SQRT, requires=("benchmark", "periodicity"),
    fn=information_ratio, related=("TRACKING_ERROR", "SHARPE"),
))

_reg(_E(
    "TRACKING_ERROR", Family.RISK_ADJUSTED, ("tracking error", "active risk", "te"),
    r"\text{TE} = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}\left(r_{p,t}-r_{b,t}-\overline{r_{active}}\right)^2}",
    "Standard deviation of active returns.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("benchmark", "periodicity"),
    breaks_when=("some vendors report RMS active return without demeaning, which differs "
                 "whenever mean active return is non-zero",),
    fn=tracking_error, related=("INFO_RATIO",),
))

_reg(_E(
    "TREYNOR", Family.RISK_ADJUSTED, ("treynor", "treynor ratio"),
    r"\text{Treynor} = \frac{\hat{\mu} - r_f}{\hat{\beta}}",
    "Excess return per unit of systematic risk.",
    # (mu - rf) / beta: beta is dimensionless, so Treynor carries RATE units, not
    # SCALAR -- dimensionally identical to JENSEN_ALPHA. LINEAR scaling is only
    # coherent *because* it is a rate (numerator ~P, beta invariant).
    Dim.RATE, Scaling.LINEAR, requires=("benchmark", "risk_free_rate", "periodicity"),
    breaks_when=("rewards only systematic risk, so it is right for a sleeve inside a "
                 "diversified whole and wrong for a standalone portfolio",
                 "explodes as beta approaches zero",),
    fn=treynor_ratio, related=("BETA_OLS", "SHARPE"),
))

_reg(_E(
    "JENSEN_ALPHA", Family.RISK_ADJUSTED, ("alpha", "jensen alpha", "excess return vs capm"),
    r"\alpha = \hat{\mu}_p - \left[r_f + \hat{\beta}(\hat{\mu}_m - r_f)\right]",
    "Return unexplained by benchmark exposure under the CAPM.",
    Dim.RATE, Scaling.LINEAR, requires=("benchmark", "risk_free_rate", "periodicity"),
    assumptions=("the CAPM is the correct risk model -- a strong and much-disputed premise",),
    breaks_when=("alpha against a one-factor model is often just exposure to an omitted "
                 "factor; size, value and momentum absorb much of what single-factor alpha "
                 "attributes to skill",),
    fn=jensen_alpha, related=("BETA_OLS",),
))

_reg(_E(
    "M2", Family.RISK_ADJUSTED, ("m2", "modigliani", "risk-adjusted performance"),
    r"M^2 = r_f + \text{SR}_p \cdot \sigma_m",
    "Sharpe rescaled to benchmark volatility so it reads as a return.",
    Dim.RATE, Scaling.LINEAR, requires=("benchmark", "risk_free_rate", "periodicity"),
    fn=modigliani_m2, related=("SHARPE",),
))

# --- portfolio structure --------------------------------------------------------

_reg(_E(
    "HHI", Family.STRUCTURE, ("concentration", "herfindahl", "hhi", "concentration index"),
    r"\text{HHI} = \sum_{i=1}^{n} w_i^2",
    "Herfindahl concentration index; 1/n for equal weights, 1 for a single holding.",
    Dim.SCALAR, Scaling.INVARIANT, fn=herfindahl, related=("EFF_N", "ENTROPY"),
))

_reg(_E(
    "EFF_N", Family.STRUCTURE, ("effective number of holdings", "effective n",
                                "diversification count"),
    r"N_{\text{eff}} = \frac{1}{\sum_i w_i^2}",
    "Inverse HHI -- how many equally-weighted positions the book behaves like.",
    Dim.SCALAR, Scaling.INVARIANT, fn=effective_n,
    breaks_when=("counts positions, not risk: 50 equally-weighted tech stocks give "
                 "N_eff = 50 and one factor bet",),
    related=("HHI", "DIV_RATIO"),
))

_reg(_E(
    "ENTROPY", Family.STRUCTURE, ("weight entropy", "shannon diversity"),
    r"H = -\sum_i p_i \ln p_i, \quad p_i = \frac{|w_i|}{\sum_j |w_j|}",
    "Shannon entropy of the weight distribution.",
    Dim.SCALAR, Scaling.INVARIANT, fn=weight_entropy, related=("HHI",),
))

_reg(_E(
    "PORT_VAR", Family.STRUCTURE, ("portfolio variance",),
    r"\sigma_p^2 = \mathbf{w}^{\top}\Sigma\mathbf{w}",
    "Portfolio variance -- the quadratic form at the centre of mean-variance.",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("periodicity", "return_convention"),
    breaks_when=("assumes positions are linear in the underlying, which fails for options "
                 "without delta adjustment",),
    fn=portfolio_variance, related=("PORT_VOL", "RISK_CONTRIB"),
))

_reg(_E(
    "PORT_VOL", Family.STRUCTURE, ("portfolio volatility", "portfolio risk"),
    r"\sigma_p = \sqrt{\mathbf{w}^{\top}\Sigma\mathbf{w}}",
    "Portfolio volatility.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity", "return_convention"),
    fn=portfolio_volatility, related=("PORT_VAR",),
))

_reg(_E(
    "MRC", Family.STRUCTURE, ("marginal risk contribution", "marginal contribution to risk"),
    r"\text{MRC}_i = \frac{\partial \sigma_p}{\partial w_i} = \frac{(\Sigma\mathbf{w})_i}{\sigma_p}",
    "Sensitivity of portfolio volatility to a position.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity", "return_convention"),
    fn=marginal_risk_contribution,
    related=("RISK_CONTRIB",), shape=Shape.VECTOR,
))

_reg(_E(
    "RISK_CONTRIB", Family.STRUCTURE, ("risk contribution", "contribution to risk",
                                       "risk decomposition"),
    r"\text{RC}_i = w_i\frac{(\Sigma\mathbf{w})_i}{\sigma_p}, \quad \sum_i \text{RC}_i = \sigma_p",
    "Euler decomposition of portfolio volatility -- contributions sum exactly to sigma_p.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity", "return_convention"),
    assumptions=("sigma_p is homogeneous of degree 1 in w, which makes Euler's theorem apply",),
    breaks_when=("routinely shows a 60/40 portfolio carrying about 90% of its risk in "
                 "equities -- capital allocation and risk allocation are different things",),
    fn=risk_contribution, related=("RISK_PARITY_DEV", "MRC"), shape=Shape.VECTOR,
))

_reg(_E(
    "RISK_PARITY_DEV", Family.STRUCTURE, ("risk parity deviation", "risk parity"),
    r"\text{RPD} = \sqrt{\frac{1}{n}\sum_i\left(\text{RC}_i - \frac{\sigma_p}{n}\right)^2}",
    "RMS deviation from equal risk contribution; zero is exact risk parity.",
    Dim.VOLATILITY, Scaling.SQRT, requires=("periodicity", "return_convention"),
    fn=risk_parity_deviation, related=("RISK_CONTRIB",),
))

_reg(_E(
    "DIV_RATIO", Family.STRUCTURE, ("diversification ratio",),
    r"\text{DR} = \frac{\sum_i |w_i|\sigma_i}{\sigma_p}",
    "Weighted average asset volatility over portfolio volatility; 1.0 is no diversification.",
    Dim.SCALAR, Scaling.INVARIANT, fn=diversification_ratio, related=("EFF_N",),
))

_reg(_E(
    "ACTIVE_SHARE", Family.STRUCTURE, ("active share",),
    r"\text{AS} = \frac{1}{2}\sum_i |w_i - b_i|",
    "Fraction of holdings differing from the benchmark.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("benchmark",),
    breaks_when=("below roughly 60% a fund is largely an index with active fees",),
    fn=active_share, related=("TRACKING_ERROR",),
))

_reg(_E(
    "TURNOVER_L1", Family.STRUCTURE, ("turnover", "portfolio turnover"),
    r"\text{TO} = \frac{1}{2}\sum_i |w_i^{new} - w_i^{old}|",
    "One-way turnover (halved L1 distance).",
    Dim.SCALAR, Scaling.LINEAR, requires=("prior_weights", "convention", "periodicity"),
    breaks_when=("one-way and two-way conventions differ by exactly 2x, a frequent source "
                 "of disagreement between managers and cost models",
                 "annualizing requires knowing the rebalance frequency, not the return "
                 "frequency -- a monthly-rebalanced book measured on daily returns does "
                 "not have 252 turnover events",),
    fn=turnover_l1,
))

# --- estimation methods -----------------------------------------------------------

_reg(_E(
    "SHRINK_LW", Family.ESTIMATION, ("shrinkage", "ledoit-wolf", "shrunk covariance"),
    r"\Sigma^* = \delta F + (1-\delta)S",
    "Covariance shrinkage toward a constant-correlation target.",
    Dim.VARIANCE, Scaling.VARIANCE, requires=("intensity", "target", "periodicity"),
    assumptions=("the shrinkage target is a reasonable prior",),
    breaks_when=("the optimal intensity requires fourth-moment estimates; an unstated "
                 "automatic choice hides a real modelling decision",),
    fn=ledoit_wolf_shrinkage, related=("COV_SAMPLE",), shape=Shape.MATRIX,
))

_reg(_E(
    "CORR_MATRIX", Family.ESTIMATION, ("correlation matrix",),
    r"R_{ij} = \frac{\Sigma_{ij}}{\sqrt{\Sigma_{ii}\Sigma_{jj}}}",
    "Covariance normalized to unit diagonal.",
    Dim.SCALAR, Scaling.INVARIANT, fn=correlation_matrix, related=("COV_SAMPLE",),
    shape=Shape.MATRIX,
))

# --- factor structure -------------------------------------------------------
#
# Implementations live in fin/factors.py; imported here so the registry stays the
# single index of every method. The import is deferred to the bottom of the module
# to avoid a circular dependency (factors imports Dim from algebra, not from here).

from fin import factors as _F  # noqa: E402

_reg(_E(
    "PC1_VAR_EXPLAINED", Family.FACTOR,
    ("first principal component", "pc1", "dominant factor share"),
    r"\text{VE}_1 = \frac{\lambda_1}{\sum_{k=1}^{n}\lambda_k}, \quad "
    r"\Sigma = V\Lambda V^{\top}",
    "Share of total variance carried by the leading principal component.",
    Dim.SCALAR, Scaling.INVARIANT,
    assumptions=("PCA is run on the covariance, not the correlation, matrix",),
    breaks_when=(
        "covariance PCA is dominated by the highest-variance assets; on correlation it "
        "weights every asset equally. Neither is universally right and the choice must "
        "be explicit.",
        "rises sharply in a crisis -- correlations converging toward one is the same fact "
        "as the leading eigenvalue absorbing more variance, so this is a state variable "
        "and not a stable property",
    ),
    fn=_F.pc1_variance_explained, related=("EFF_BETS", "ABSORPTION"),
))

_reg(_E(
    "EFF_BETS", Family.FACTOR,
    ("effective number of bets", "effective bets", "diversification distribution"),
    r"N_{\text{ENB}} = \exp\left(-\sum_{k=1}^{n} p_k \ln p_k\right), \quad "
    r"p_k = \frac{\lambda_k (\mathbf{w}^{\top}\mathbf{v}_k)^2}{\mathbf{w}^{\top}\Sigma\mathbf{w}}",
    "Meucci's effective number of bets: entropy of principal-component risk shares.",
    Dim.SCALAR, Scaling.INVARIANT,
    assumptions=("principal components are orthogonal, so their risk contributions sum "
                 "exactly to portfolio variance with no cross terms",),
    breaks_when=(
        "principal components are statistical, not economic -- a high count means risk is "
        "spread across independent statistical axes, not that the exposures are "
        "economically distinct",
        "the diagnostic value is in the gap from EFF_N: 50 equally-weighted tech names "
        "give an effective holdings count of 50 and an effective bet count near 1",
    ),
    fn=_F.effective_bets, related=("EFF_N", "PC1_VAR_EXPLAINED"),
))

_reg(_E(
    "N_COMPONENTS_90", Family.FACTOR,
    ("components for 90 percent", "intrinsic dimension", "factor count"),
    r"k^* = \min\left\{k : \sum_{j=1}^{k}\lambda_j \big/ \sum_{j=1}^{n}\lambda_j \geq 0.9\right\}",
    "Number of principal components needed to explain 90% of variance.",
    Dim.SCALAR, Scaling.INVARIANT,
    breaks_when=("the 90% threshold is a convention with no theoretical basis",),
    fn=_F.components_for_90pct, related=("PC1_VAR_EXPLAINED",),
))

_reg(_E(
    "ABSORPTION", Family.FACTOR,
    ("absorption ratio", "systemic risk concentration"),
    r"\text{AR} = \frac{\sum_{k=1}^{n/5}\lambda_k}{\sum_{k=1}^{n}\lambda_k}",
    "Kritzman's absorption ratio -- variance captured by the top fifth of components.",
    Dim.SCALAR, Scaling.INVARIANT,
    assumptions=("the n/5 convention for the number of components",),
    breaks_when=("descriptive of the current state, not predictive; read it as a "
                 "fragility indicator rather than a signal",),
    fn=_F.absorption_ratio, related=("PC1_VAR_EXPLAINED",),
))

_reg(_E(
    "FACTOR_R2", Family.FACTOR,
    ("factor r-squared", "factor model fit", "explanatory power"),
    r"\bar{R}^2 = \frac{1}{n}\sum_{i=1}^{n} R_i^2, \quad "
    r"r_i - r_f = \alpha_i + \sum_j B_{ij} f_j + \varepsilon_i",
    "Average cross-sectional R^2 of the factor regressions.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("factor_set",),
    assumptions=("residuals are mutually uncorrelated -- the defining factor-model "
                 "assumption",),
    breaks_when=("an omitted factor shows up as correlated residuals, which inflates "
                 "measured specific risk and understates true systematic risk",),
    fn=_F.factor_r_squared, related=("SYSTEMATIC_SHARE",),
))

_reg(_E(
    "SYSTEMATIC_SHARE", Family.FACTOR,
    ("systematic risk share", "factor risk share", "common risk"),
    r"\frac{\mathbf{b}_p^{\top}\Omega\,\mathbf{b}_p}"
    r"{\mathbf{b}_p^{\top}\Omega\,\mathbf{b}_p + \mathbf{w}^{\top}\Delta\mathbf{w}}, \quad "
    r"\mathbf{b}_p = B^{\top}\mathbf{w}, \quad \Sigma = B\Omega B^{\top} + \Delta",
    "Fraction of portfolio variance explained by common factors.",
    Dim.SCALAR, Scaling.INVARIANT, requires=("factor_set", "periodicity"),
    assumptions=("the factor set spans the systematic risk actually present",),
    breaks_when=("only as complete as the factor set: risk from an omitted factor is "
                 "misreported as diversifiable specific risk, which is the failure mode "
                 "that makes a book look safer than it is",),
    fn=_F.systematic_risk_share, related=("FACTOR_R2", "BETA_OLS"),
))

# --- forward looking ----------------------------------------------------------
#
# These are NOT estimators over a return sample. They extract the market's
# risk-neutral view from option prices, which is a different measure, and they do
# not compose with the historical covariance matrix. See fin/implied.py.

from fin import implied as _I  # noqa: E402


def _bs_output_measure(sigma: Measure) -> Measure:
    """
    Output measure of a Black-Scholes pricing function, as a function of its vol input.

    BS is a risk-neutral pricing formula, so its output measure is inherited from the
    volatility it is evaluated at:
      * implied (Q) vol   -> RISK_NEUTRAL price (the intended use);
      * historical (P) vol -> MIXED price -- a Q formula at a P parameter. This is the
        common, silent error inside a portfolio tool, and MIXED is what the MEASURE gate
        refuses as a program input.
    A measure-free (NEUTRAL) vol does not taint the output. INVALID/MIXED propagate.
    """
    if sigma == Measure.PHYSICAL:
        return Measure.MIXED
    if sigma in (Measure.RISK_NEUTRAL, Measure.NEUTRAL):
        return Measure.RISK_NEUTRAL
    return sigma  # INVALID or already-MIXED pass through unchanged


_reg(_E(
    "BS_PRICE", Family.IMPLIED, ("black-scholes price", "option price", "bsm price"),
    r"C = S e^{-qT}N(d_1) - K e^{-rT}N(d_2), \quad "
    r"d_1 = \frac{\ln(S/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1-\sigma\sqrt{T}",
    "Black-Scholes-Merton price with continuous dividend yield.",
    Dim.MONEY, Scaling.NONE, requires=("S", "K", "T", "r", "sigma"),
    assumptions=("geometric Brownian motion", "constant volatility and rate",
                 "continuous costless hedging", "European exercise",
                 "output measure follows the vol input: a physical vol makes it MIXED"),
    breaks_when=("constant volatility is contradicted by the observed smile: if the model "
                 "were right, implied vol would not vary by strike",),
    fn=_I.bs_price, related=("IMPLIED_VOL", "BS_VEGA"), measure_fn=_bs_output_measure,
))

_reg(_E(
    "BS_VEGA", Family.IMPLIED, ("vega", "volatility sensitivity"),
    r"\nu = \frac{\partial C}{\partial \sigma} = S e^{-qT}\phi(d_1)\sqrt{T}",
    "Sensitivity of option price to volatility; identical for calls and puts.",
    # vega = d(price)/d(sigma), so its dimension is MONEY per unit VOLATILITY, not MONEY.
    # Tagging it MONEY let BS_PRICE + BS_VEGA type-check, which is nonsense; the compound
    # dim makes that a dimensional error. (Vega "per vol point" is a display scaling, not
    # a dimension.)
    Dim.MONEY_PER_VOLATILITY, Scaling.NONE, requires=("S", "K", "T", "r", "sigma"),
    breaks_when=("collapses toward zero deep in- or out-of-the-money and as T -> 0, which "
                 "is exactly where Newton-Raphson inversion for implied vol fails",),
    fn=_I.bs_vega, related=("IMPLIED_VOL",), measure_fn=_bs_output_measure,
))

_reg(_E(
    "IMPLIED_VOL", Family.IMPLIED,
    ("black-scholes implied volatility", "bs implied vol", "option implied volatility"),
    r"\sigma^{\text{imp}} : C_{\text{BS}}(S,K,T,r,\sigma^{\text{imp}}) = C_{\text{market}}",
    "Volatility that reproduces the observed option price under Black-Scholes.",
    Dim.VOLATILITY, Scaling.NONE,
    requires=("S", "K", "T", "r", "option_type", "model"),
    assumptions=("the Black-Scholes model -- implied vol is a parameter of that equation, "
                 "not a measurement",),
    breaks_when=(
        "model-dependent by definition: change the model and the number changes, so "
        "quoting it without naming the model quotes a parameter of an unnamed equation",
        "not a single number -- it varies by strike (smile) and expiry (term structure), "
        "so a scalar 'implied vol' is a projection under an unstated convention",
        "risk-neutral, not real-world: it exceeds subsequent realized volatility on "
        "average (the variance risk premium), so using it as a forecast is a systematic "
        "bias rather than noise",
        "does not compose with a historical covariance matrix -- the two live in "
        "different probability measures",
    ),
    fn=lambda *a, **k: _I.implied_volatility(*a, **k).sigma,
    related=("BS_VEGA", "RND", "VRP"),
))

_reg(_E(
    "RND", Family.IMPLIED,
    ("risk neutral density", "implied distribution", "breeden-litzenberger"),
    r"f_Q(K) = e^{rT}\,\frac{\partial^2 C}{\partial K^2} \approx "
    r"e^{rT}\,\frac{C(K+\Delta K) - 2C(K) + C(K-\Delta K)}{(\Delta K)^2}",
    "Risk-neutral density extracted from call prices; model-free.",
    # RND is a FUNCTION -- a density over strike, carrying units of 1/MONEY (it
    # integrates to 1 over price). It is not a scalar, so no scalar `dim` describes it;
    # shape=FUNCTION marks that and keeps it out of scalar algebra. The `fn` returns the
    # density's integral (~1) as a computable diagnostic, not the density itself.
    Dim.SCALAR, Scaling.NONE, requires=("strikes", "call_prices", "T", "r"),
    shape=Shape.FUNCTION,
    assumptions=("a dense strike grid", "arbitrage-free quotes",
                 "the object is a density (1/MONEY), not a scalar -- see shape",),
    breaks_when=(
        "the second difference amplifies noise -- a few cents of bid-ask bounce on "
        "adjacent strikes produces large density oscillations",
        "a negative density is a real finding: call prices non-convex in strike means a "
        "butterfly arbitrage exists in the quotes, almost always stale data",
        "a truncated strike range loses tail mass, so the density does not integrate to 1 "
        "and every moment is biased",
    ),
    fn=lambda *a, **k: _I.breeden_litzenberger(*a, **k).integral(),
    related=("IMPLIED_VOL", "MFIV"),
))

_reg(_E(
    "MFIV", Family.IMPLIED,
    ("model-free implied variance", "vix", "variance swap rate"),
    r"\sigma^2 = \frac{2e^{rT}}{T}\sum_i \frac{\Delta K_i}{K_i^2}Q(K_i) "
    r"- \frac{1}{T}\left(\frac{F}{K_0}-1\right)^2",
    "Model-free implied variance -- the VIX construction from OTM option prices.",
    Dim.VARIANCE, Scaling.NONE, requires=("forward", "strikes", "otm_prices", "T", "r"),
    assumptions=("no dynamics assumed for the underlying -- this is what 'model-free' means",),
    breaks_when=("still risk-neutral, so it still carries the variance risk premium and "
                 "is still not a forecast of realized variance",
                 "sensitive to strike-range truncation in the far wings",),
    fn=_I.model_free_implied_variance, related=("IMPLIED_VOL", "VRP"),
))

_reg(_E(
    "VRP", Family.IMPLIED, ("variance risk premium", "vrp", "implied minus realized"),
    r"\text{VRP} = \sigma^2_{\text{implied}} - \sigma^2_{\text{realized}}",
    "Implied minus realized variance.",
    Dim.VARIANCE, Scaling.NONE, requires=("horizon", "periodicity"),
    breaks_when=("reliably positive on equity indices, which is why short-volatility "
                 "strategies show attractive Sharpe ratios until they do not",
                 "compares a risk-neutral quantity to a physical one, so it is a premium "
                 "and not a forecast error",),
    fn=_I.variance_risk_premium, related=("MFIV", "VOL_SAMPLE"),
))

_reg(_E(
    "IV_SKEW", Family.IMPLIED, ("volatility skew", "implied vol skew", "smile slope"),
    r"\text{Skew} = \sigma^{\text{imp}}(0.90 S) - \sigma^{\text{imp}}(1.10 S)",
    "Implied volatility difference between 90% and 110% moneyness.",
    Dim.VOLATILITY, Scaling.NONE, requires=("S", "strikes", "ivs"),
    breaks_when=("positive for equity indices since 1987 -- downside puts are "
                 "systematically richer, so a flat skew would itself be the anomaly",
                 "the moneyness anchors are conventions and vendors differ",),
    fn=_I.implied_vol_skew, related=("IMPLIED_VOL",),
))

_reg(_E(
    "PC_PARITY_GAP", Family.IMPLIED,
    ("put-call parity gap", "parity violation", "put call parity"),
    r"\varepsilon = C - P - \left(S e^{-qT} - K e^{-rT}\right)",
    "Put-call parity residual; zero by static arbitrage in any arbitrage-free market.",
    Dim.MONEY, Scaling.NONE, requires=("S", "K", "T", "r"),
    assumptions=("European exercise", "known dividends"),
    breaks_when=("model-free, so a non-zero gap means stale quotes, a wrong rate, or a "
                 "wrong dividend assumption -- checking it first catches bad option data "
                 "before it contaminates implied vols",),
    fn=_I.put_call_parity_gap, related=("BS_PRICE", "IMPLIED_VOL"),
))


# ===========================================================================
# AMBIGUOUS SURFACE FORMS -- words that must be qualified before use
# ===========================================================================

AMBIGUOUS: dict[str, str] = {
    "return": "arithmetic or log? They differ at second order and are additive along "
              "different axes (log across time, arithmetic across assets).",
    "volatility": "sample, EWMA, GARCH, or implied? Annualized or per-period? "
                  "Arithmetic or log returns underneath?",
    "vol": "see volatility.",
    "risk": "variance, volatility, VaR, CVaR, drawdown, semivariance, or tracking error? "
            "Six different objective functions.",
    "var": "Value-at-Risk or variance? Same three letters, two unrelated objects, "
           "routinely confused in written mandates.",
    "average": "arithmetic, geometric, harmonic, median, trimmed, or winsorized?",
    "risk-adjusted return": "Sharpe, Sortino, Treynor, Calmar, Omega, information ratio, "
                            "or a utility function with an unstated risk-aversion parameter?",
    "correlation": "Pearson, Spearman, or Kendall? Full-sample or tail? Rolling or static?",
    "beta": "against which benchmark, over which window, and up-market or down-market?",
    "drawdown": "maximum, average, current, or the ulcer index?",
    "alpha": "Jensen alpha against which factor model? Or the tail index? Or just excess "
             "return?",
    "implied volatility": "forward-looking and model-dependent -- which model, which strike, "
                          "which expiry? Not an estimator over a return sample, and not "
                          "composable with a historical covariance matrix.",
    "tail risk": "VaR, CVaR, tail index, tail dependence, or shortfall probability?",
    "downside": "semivariance, downside deviation, downside beta, or shortfall probability?",
}


# ===========================================================================
# Lookup
# ===========================================================================

_SURFACE_INDEX: dict[str, str] = {}
for _key, _est in REGISTRY.items():
    for _s in _est.surfaces:
        _SURFACE_INDEX[_s.lower()] = _key


def lookup(surface: str) -> Optional[Estimator]:
    """Resolve a phrase to exactly one estimator, or None."""
    s = surface.strip().lower()
    key = _SURFACE_INDEX.get(s)
    return REGISTRY.get(key) if key else None


def is_ambiguous(surface: str) -> bool:
    return surface.strip().lower() in AMBIGUOUS


def why_ambiguous(surface: str) -> str:
    return AMBIGUOUS.get(surface.strip().lower(), "")


def resolve(surface: str) -> tuple[Optional[Estimator], str]:
    """
    (estimator, reason). Ambiguity is reported explicitly rather than silently
    resolved -- the same refusal discipline used everywhere else in the pipeline.
    """
    if is_ambiguous(surface):
        return None, f"AMBIGUOUS: {why_ambiguous(surface)}"
    e = lookup(surface)
    if e is None:
        return None, f"no estimator registered for {surface!r}"
    missing = [r for r in e.requires]
    if missing:
        return e, f"resolved to {e.name}; requires {missing} to be stated"
    return e, f"resolved to {e.name}"


def by_family(family: Family) -> list[Estimator]:
    return [e for e in REGISTRY.values() if e.family == family]


def coverage() -> dict[str, Any]:
    return {
        "estimators": len(REGISTRY),
        "surface_forms": len(_SURFACE_INDEX),
        "ambiguous_words": len(AMBIGUOUS),
        "computable": sum(1 for e in REGISTRY.values() if e.fn is not None),
        "by_family": {f.value: len(by_family(f)) for f in Family},
        "with_failure_modes": sum(1 for e in REGISTRY.values() if e.breaks_when),
        "by_measure": {
            m.value: sum(1 for e in REGISTRY.values() if e.measure == m) for m in Measure
        },
    }

# ===========================================================================
# Measure assignment
# ===========================================================================
#
# Applied after registration so the rule is visible in one place rather than
# scattered across eighty constructor calls. The default is PHYSICAL because the
# overwhelming majority of these estimators read a realized return sample; the
# exceptions are the interesting part.

_NEUTRAL_ESTIMATORS = {
    # Functions of the weight vector alone. They describe the portfolio's shape,
    # not the distribution of its returns, so they carry no measure and compose
    # with anything.
    "HHI", "EFF_N", "ENTROPY", "ACTIVE_SHARE", "TURNOVER_L1",
    # Put-call parity is a static-arbitrage identity that holds under every
    # measure, which is exactly what "model-free" means here.
    "PC_PARITY_GAP",
}

for _name, _est in REGISTRY.items():
    if _name in _NEUTRAL_ESTIMATORS:
        _m = Measure.NEUTRAL
    elif _name == "VRP":
        # The variance risk premium is DEFINED as a difference across measures.
        # That makes it a legitimate diagnostic and an illegitimate program input,
        # which is precisely what MIXED encodes.
        _m = Measure.MIXED
    elif _est.family == Family.IMPLIED:
        _m = Measure.RISK_NEUTRAL
    else:
        _m = Measure.PHYSICAL
    REGISTRY[_name] = replace(_est, measure=_m)

# Rebuild the surface index against the replaced objects.
_SURFACE_INDEX.clear()
for _key, _est in REGISTRY.items():
    for _s in _est.surfaces:
        _SURFACE_INDEX[_s.lower()] = _key


def by_measure(m: Measure) -> list[Estimator]:
    return [e for e in REGISTRY.values() if e.measure == m]
