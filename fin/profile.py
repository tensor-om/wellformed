"""
Statistical profiling: run the full estimator library over a portfolio and emit
the results as formal mathematics plus numbers.

This is the "convert my portfolio into math" entry point. Given holdings and a
return history it produces, for every applicable estimator:

    * the formal definition, in LaTeX
    * the computed value, at the stated periodicity
    * the annualized value, by that estimator's own scaling law
    * the assumptions it rests on
    * the conditions under which it silently fails

The last item is the one that is normally missing. A risk report shows kurtosis
of 4.2; it does not show that the standard error on that number is sqrt(24/n),
which at n=36 is 0.82 and makes the estimate meaningless. Both are printed here,
because a number without its failure mode is not information.

Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from fin.ir import Periodicity, PortfolioBlueprint, ReturnConvention
from fin.stats import REGISTRY, Estimator, Family, Scaling


@dataclass
class Measurement:
    """One estimator evaluated on one series."""

    estimator: str
    family: str
    latex: str
    value: float
    annualized: Optional[float]
    unit: str
    periodicity: str
    assumptions: tuple[str, ...] = ()
    breaks_when: tuple[str, ...] = ()
    caveats: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "family": self.family,
            "latex": self.latex,
            "value": self.value,
            "annualized": self.annualized,
            "unit": self.unit,
            "periodicity": self.periodicity,
            "assumptions": list(self.assumptions),
            "breaks_when": list(self.breaks_when),
            "caveats": self.caveats,
            "params": self.params,
        }


@dataclass
class Profile:
    """Every applicable estimator, computed and annotated."""

    name: str
    n_observations: int
    periodicity: Periodicity
    convention: ReturnConvention
    measurements: list[Measurement] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def by_family(self, family: Family) -> list[Measurement]:
        return [m for m in self.measurements if m.family == family.value]

    def get(self, name: str) -> Optional[Measurement]:
        return next((m for m in self.measurements if m.estimator == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_observations": self.n_observations,
            "periodicity": self.periodicity.value,
            "return_convention": self.convention.value,
            "measurements": [m.to_dict() for m in self.measurements],
            "warnings": self.warnings,
        }

    def latex_report(self) -> str:
        """Every measurement as a display equation with its computed value."""
        out: list[str] = []
        for fam in Family:
            ms = self.by_family(fam)
            if not ms:
                continue
            out.append(rf"\section*{{{fam.value.replace('_', ' ').title()}}}")
            for m in ms:
                ann = f" \\quad\\Rightarrow\\quad {m.annualized:.4f}\\ \\text{{ann.}}" if m.annualized is not None else ""
                out.append(rf"\[{m.latex} = {m.value:.6f}{ann}\]")
        return "\n".join(out)


# ---------------------------------------------------------------------------

# Estimators computable from a single return series with no extra arguments.
_UNIVARIATE = [
    "MEAN_ARITH", "MEAN_GEOM", "MEDIAN", "MODE", "MEAN_TRIMMED", "MEAN_WINSOR",
    "VAR_SAMPLE", "VOL_SAMPLE", "VOL_EWMA", "MAD_MEAN", "MAD_MEDIAN", "IQR",
    "SEMIVARIANCE", "DOWNSIDE_DEV", "NW_VAR",
    "SKEW", "KURT", "JB",
    "VAR_HIST", "VAR_PARAM", "VAR_CF", "CVAR_HIST", "TAIL_RATIO", "HILL_ALPHA",
    "MAX_DD", "ULCER", "PAIN", "SHORTFALL_PROB",
    "SHARPE", "SORTINO", "CALMAR", "OMEGA",
    "AUTOCORR",
]

# Estimators needing a benchmark series.
_BENCHMARK_RELATIVE = [
    "BETA_OLS", "DOWNSIDE_BETA", "R2", "TRACKING_ERROR", "INFO_RATIO",
    "TREYNOR", "JENSEN_ALPHA", "M2", "CORR_PEARSON", "CORR_SPEARMAN",
    "KENDALL_TAU", "TAIL_DEP", "COSKEW", "COKURT",
]

def _sample_size_caveats(e: Estimator, n: int) -> list[str]:
    """
    Attach the estimation-error facts that determine whether a number is usable.

    These are the standard asymptotic standard errors. Printing them next to the
    estimate is the difference between a risk report and a risk assessment.
    """
    out: list[str] = []
    if n == 0:
        return ["no observations"]
    if e.name == "SKEW":
        se = math.sqrt(6.0 / n)
        out.append(
            f"standard error ~ sqrt(6/n) = {se:.3f}; an estimate within +/-{2*se:.2f} of "
            f"zero is not distinguishable from symmetric"
        )
    if e.name == "KURT":
        se = math.sqrt(24.0 / n)
        out.append(
            f"standard error ~ sqrt(24/n) = {se:.3f}; needs roughly 4x the sample of a "
            f"skewness estimate for equal precision"
        )
    if e.name in ("MEAN_ARITH", "MEAN_GEOM"):
        out.append(
            "the standard error of a mean return is sigma/sqrt(n), which is large relative "
            "to the mean itself for any realistic sample -- this is why optimizers are far "
            "more sensitive to errors in mu than in Sigma"
        )
    if e.name in ("VAR_HIST", "CVAR_HIST"):
        tail_n = n * 0.05
        out.append(
            f"at 95% confidence the tail holds about {tail_n:.0f} observations; the "
            f"estimate is driven by those points alone"
        )
        if tail_n < 10:
            out.append("FEWER THAN 10 TAIL OBSERVATIONS -- this number is essentially noise")
    if e.name == "MAX_DD":
        out.append(
            "grows mechanically with sample length, so it is not comparable across track "
            "records of different durations"
        )
    if e.name == "HILL_ALPHA":
        out.append("highly sensitive to k, the number of order statistics used")
    if n < 30 and e.family in (Family.SHAPE, Family.TAIL):
        out.append(f"n = {n} is too small for a stable {e.family.value} estimate")
    return out


def _measure(
    e: Estimator,
    value: float,
    periodicity: Periodicity,
    n: int,
    params: Optional[dict[str, Any]] = None,
) -> Measurement:
    P = periodicity.periods_per_year()
    ann: Optional[float] = None
    caveats: list[str] = _sample_size_caveats(e, n)
    if e.scaling == Scaling.INVARIANT:
        # Deliberately leave `annualized` unset rather than echoing the same number.
        # Printing an identical "annualized" figure for a dimensionless quantity
        # implies a conversion happened, which is precisely the confusion this
        # module exists to prevent.
        pass
    elif e.scaling == Scaling.NONE:
        caveats.append(f"{e.name} does not annualize; the figure is for the sample period")
    elif P is not None:
        try:
            ann = e.annualize(value, P)
        except ValueError:
            ann = None
    return Measurement(
        estimator=e.name,
        family=e.family.value,
        latex=e.latex,
        value=value,
        annualized=ann,
        unit=e.dim.value,
        periodicity=periodicity.value,
        assumptions=e.assumptions,
        breaks_when=e.breaks_when,
        caveats=caveats,
        params=params or {},
    )


def profile_series(
    returns: Sequence[float],
    *,
    periodicity: Periodicity,
    convention: ReturnConvention,
    name: str = "series",
    benchmark: Optional[Sequence[float]] = None,
    risk_free: float = 0.0,
    mar: float = 0.0,
    confidence: float = 0.95,
    ewma_lambda: float = 0.94,
) -> Profile:
    """
    Compute every applicable estimator over one return series.

    `periodicity` and `convention` are required and have no defaults, for the same
    reason they are required in fin/extractors.py: they are the facts that make the
    numbers mean anything.
    """
    n = len(returns)
    prof = Profile(
        name=name, n_observations=n, periodicity=periodicity, convention=convention
    )

    if convention == ReturnConvention.UNKNOWN:
        prof.warnings.append(
            "Return convention is UNKNOWN. Arithmetic and log returns give different "
            "values for every estimator below; the numbers are not interpretable."
        )
    if periodicity == Periodicity.UNKNOWN:
        prof.warnings.append(
            "Periodicity is UNKNOWN, so nothing can be annualized and no scaling law "
            "applies."
        )
    if n < 30:
        prof.warnings.append(f"n = {n}: too few observations for stable higher moments.")

    extra: dict[str, dict[str, Any]] = {
        "VOL_EWMA": {"lam": ewma_lambda},
        "VAR_HIST": {"confidence": confidence},
        "VAR_PARAM": {"confidence": confidence},
        "VAR_CF": {"confidence": confidence},
        "CVAR_HIST": {"confidence": confidence},
        "SHARPE": {"rf": risk_free},
        "SORTINO": {"mar": mar},
        "SEMIVARIANCE": {"threshold": mar},
        "DOWNSIDE_DEV": {"mar": mar},
        "SHORTFALL_PROB": {"threshold": mar},
        "OMEGA": {"threshold": mar},
        "CALMAR": {"periods_per_year": periodicity.periods_per_year() or 252.0},
    }

    for key in _UNIVARIATE:
        e = REGISTRY[key]
        kwargs = extra.get(key, {})
        try:
            val = e.compute(returns, **kwargs)
        except (ValueError, ZeroDivisionError, NotImplementedError) as exc:
            prof.warnings.append(f"{key}: {exc}")
            continue
        if isinstance(val, float) and not math.isfinite(val):
            prof.warnings.append(f"{key}: non-finite result, omitted")
            continue
        prof.measurements.append(_measure(e, float(val), periodicity, n, kwargs))

    if benchmark is not None:
        b_extra: dict[str, dict[str, Any]] = {
            "TREYNOR": {"rf": risk_free},
            "JENSEN_ALPHA": {"rf": risk_free},
            "M2": {"rf": risk_free},
            "TAIL_DEP": {"q": 1.0 - confidence},
        }
        for key in _BENCHMARK_RELATIVE:
            e = REGISTRY[key]
            kwargs = b_extra.get(key, {})
            try:
                val = e.compute(returns, benchmark, **kwargs)
            except (ValueError, ZeroDivisionError, NotImplementedError) as exc:
                prof.warnings.append(f"{key}: {exc}")
                continue
            if isinstance(val, float) and not math.isfinite(val):
                continue
            prof.measurements.append(_measure(e, float(val), periodicity, n, kwargs))

    return prof


def profile_portfolio(
    bp: PortfolioBlueprint,
    returns: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    benchmark: Optional[Sequence[float]] = None,
    risk_free: float = 0.0,
    mar: float = 0.0,
    confidence: float = 0.95,
) -> Profile:
    """
    Profile a whole portfolio: build its return series from weights and constituent
    histories, then run the univariate library over it, plus the structural
    estimators over the weight vector and covariance.

    The portfolio series is built as the weighted sum of constituent returns, which
    is exact for arithmetic returns and an approximation for log returns -- log
    returns are additive across time, not across assets. That distinction is
    recorded as a warning rather than silently ignored.
    """
    rm = bp.risk_model
    periodicity = rm.periodicity if rm else Periodicity.UNKNOWN
    convention = rm.return_convention if rm else ReturnConvention.UNKNOWN
    w = bp.weights()

    prof: Profile
    if returns:
        order = [s for s in bp.symbols if s in returns]
        T = min(len(returns[s]) for s in order) if order else 0
        port = [sum(w[s] * returns[s][t] for s in order) for t in range(T)]
        prof = profile_series(
            port,
            periodicity=periodicity,
            convention=convention,
            name=bp.source.name,
            benchmark=benchmark,
            risk_free=risk_free,
            mar=mar,
            confidence=confidence,
        )
        if convention == ReturnConvention.LOG:
            prof.warnings.append(
                "Portfolio return was formed as a weighted sum of LOG returns. Log returns "
                "are additive across time, not across assets, so this is an approximation "
                "that degrades as dispersion between holdings grows."
            )
    else:
        prof = Profile(
            name=bp.source.name, n_observations=0, periodicity=periodicity,
            convention=convention,
        )

    # --- structural estimators over weights and covariance -------------------
    wv = [w[s] for s in bp.symbols]
    n = len(wv)
    for key in ("HHI", "EFF_N", "ENTROPY"):
        e = REGISTRY[key]
        prof.measurements.append(_measure(e, float(e.compute(wv)), periodicity, n))

    if rm is not None:
        cov = [list(row) for row in rm.covariance]
        for key in ("PORT_VAR", "PORT_VOL", "RISK_PARITY_DEV", "DIV_RATIO"):
            e = REGISTRY[key]
            prof.measurements.append(_measure(e, float(e.compute(wv, cov)), periodicity, n))
        rc: list[float] = list(REGISTRY["RISK_CONTRIB"].compute(wv, cov))
        total = sum(rc) or 1.0
        prof.measurements.append(
            Measurement(
                estimator="RISK_CONTRIB",
                family=Family.STRUCTURE.value,
                latex=REGISTRY["RISK_CONTRIB"].latex,
                value=float(total),
                annualized=None,
                unit="volatility",
                periodicity=periodicity.value,
                assumptions=REGISTRY["RISK_CONTRIB"].assumptions,
                breaks_when=REGISTRY["RISK_CONTRIB"].breaks_when,
                params={
                    "per_asset": {bp.symbols[i]: rc[i] for i in range(len(rc))},
                    "share_of_total": {
                        bp.symbols[i]: rc[i] / total for i in range(len(rc))
                    },
                },
            )
        )
    return prof
