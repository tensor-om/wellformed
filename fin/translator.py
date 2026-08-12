"""
The deterministic translator.

Given an admitted PortfolioBlueprint, emit a Program in the optimization algebra.
Pure function of the blueprint: same input, same output, no model calls, no
randomness, no clock. Running it twice yields byte-identical canonical forms, which
is what makes the regression replay in benchmarks/fin_replay.py possible.

The translation is structure-preserving in the same sense phi is: each declared
intent maps to exactly one algebraic object, each position contributes exactly one
coordinate of w, and the asset ordering is fixed once and threaded through
everything downstream (params, constraints, tensors) so that index i means the
same instrument everywhere.

Stdlib only.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from fin.algebra import (
    BinOp,
    Const,
    Constraint,
    Dim,
    Dot,
    Horizon,
    Norm,
    Objective,
    Op,
    Param,
    Program,
    Quad,
    Rel,
    Sense,
    Sqrt,
    Weights,
    group_indicator,
    mu,
    ones,
    sigma,
)
from fin.checker import CheckResult, check
from fin.ir import PortfolioBlueprint, RiskModelOrigin


class TranslationError(Exception):
    pass


class DeterministicTranslator:
    """
    Blueprint -> Program.

    The `risk_aversion` argument deserves comment. A mean-variance objective
    `mu'w - (lambda/2) w'Sigma w` is dimensionally ill-formed unless lambda carries
    dimension RATE/VARIANCE -- you cannot subtract a variance from a rate. Most
    practitioner descriptions of mean-variance leave lambda implicit, and most code
    then hardcodes 1.0, which quietly asserts a specific and usually unexamined
    risk preference. Here lambda must be supplied explicitly and is emitted as a
    dimensioned constant that the verifier checks. If it is absent, we emit
    minimum-variance instead and record the substitution in `assumptions` rather
    than inventing a preference.
    """

    def translate(
        self,
        bp: PortfolioBlueprint,
        *,
        risk_aversion: Optional[float] = None,
        prior_weights: Optional[dict[str, float]] = None,
    ) -> tuple[Program, CheckResult]:
        if risk_aversion is not None and (
            not math.isfinite(risk_aversion) or risk_aversion <= 0.0
        ):
            raise TranslationError("risk_aversion must be a finite value greater than zero")
        res = check(bp)
        if not res.ok:
            raise TranslationError("; ".join(res.reasons) or "rejected by admission checker")

        order = tuple(bp.symbols)
        n = len(order)
        w = Weights(n=n, name="w")

        prog = Program(
            n_assets=n,
            asset_order=order,
            decision=w,
            params={},
            metadata={
                "blueprint_hash": bp.content_hash(),
                "source": bp.source.name,
                "verdict": res.verdict.value,
            },
        )

        # ---- bind parameter blocks ---------------------------------------
        prog.params["ones"] = ones(n)
        prog.param_values["ones"] = [1.0] * n

        rm = bp.risk_model
        if rm is not None:
            # Sigma and mu carry their OWN frequency and measure. A sample estimate
            # gives both the same values, but a supplied risk model need not: a daily
            # vendor covariance paired with a monthly alpha forecast is routine, and
            # tagging each block separately is what lets HORIZON / MEASURE see the
            # mismatch instead of assuming a conversion happened.
            h_sigma = Horizon.from_periodicity(rm.periodicity)
            prog.params["Sigma"] = sigma(n, horizon=h_sigma, measure=rm.measure)
            prog.param_values["Sigma"] = [list(r) for r in rm.covariance]
            if rm.expected_returns is not None:
                h_mu = Horizon.from_periodicity(rm.mu_frequency)
                prog.params["mu"] = mu(
                    n, horizon=h_mu, measure=rm.mu_measure_resolved
                )
                prog.param_values["mu"] = list(rm.expected_returns)
            if rm.origin == RiskModelOrigin.SAMPLE:
                prog.assumptions.append(
                    f"Sigma and mu are sample estimates over {rm.n_observations} "
                    f"{rm.periodicity.value} observations of {rm.return_convention.value} "
                    f"returns; they are estimates, not the true moments, and the program's "
                    f"optimum inherits their estimation error."
                )
            else:
                mu_bits: list[str] = []
                if rm.expected_returns is not None:
                    if rm.mu_frequency != rm.periodicity:
                        mu_bits.append(f"mu at {rm.mu_frequency.value}")
                    if rm.mu_measure_resolved != rm.measure:
                        mu_bits.append(f"mu under {rm.mu_measure_resolved.value}")
                mu_note = ("; " + ", ".join(mu_bits)) if mu_bits else ""
                has_mu = rm.expected_returns is not None
                prog.assumptions.append(
                    f"{'Sigma and mu were' if has_mu else 'Sigma was'} SUPPLIED "
                    f"(source: {rm.source!r}), not estimated here: "
                    f"{rm.periodicity.value}, {rm.return_convention.value} returns, "
                    f"measure {rm.measure.value}{mu_note}. Their construction is outside "
                    f"this system's evidence; only their combination is checked."
                )

        # ---- current weights, always emitted as a reference point ---------
        cur = bp.weights()
        prog.params["w_current"] = Param("w_current", (n,), Dim.SCALAR, r"\mathbf{w}_0")
        prog.param_values["w_current"] = [cur[s] for s in order]

        # ---- constraints from declared intent -----------------------------
        # Any declared weight-sum equality is an explicit scaling convention.
        # It may be 0 (market neutral), not only 1 (fully invested). Injecting
        # an implied sum(w)=1 beside it creates a contradiction that used to pass
        # FEAS because the verifier retained only the last equality it saw.
        seen_weight_sum = False
        for d in bp.declared:
            if d.kind != "constraint":
                continue
            c = self._constraint_from(d.primitive, d.params, bp, prog, w, n, d.phrase)
            if c is None:
                continue
            for one in c:
                prog.constraints.append(one)
                if (
                    isinstance(one.expr, Dot)
                    and isinstance(one.expr.left, Param)
                    and one.expr.left.name == "ones"
                    and one.rel == Rel.EQ
                ):
                    seen_weight_sum = True

        # A program with no budget constraint is unbounded in scale for most
        # objectives. We add it, and say so, rather than let the solver wander.
        if not seen_weight_sum:
            prog.constraints.append(
                Constraint(
                    expr=Dot(prog.params["ones"], w),
                    rel=Rel.EQ,
                    rhs=Const(1.0, Dim.SCALAR),
                    label="budget",
                    provenance="implied (no budget declared)",
                )
            )
            prog.assumptions.append(
                "No budget constraint was declared; sum(w) = 1 was added because the "
                "objective is otherwise unbounded in scale. This is an added assumption, "
                "not an extraction."
            )

        # ---- objective ----------------------------------------------------
        obj_intents = [d for d in bp.declared if d.kind == "objective"]
        distinct_objectives = {d.primitive for d in obj_intents}
        if len(distinct_objectives) > 1:
            raise TranslationError(
                "Mandate declares multiple optimization objectives "
                f"({sorted(distinct_objectives)}). Their priority or trade-off is unstated; "
                "refusing to silently select one objective and omit the others."
            )
        prog.objective = self._objective_from(
            obj_intents, res, prog, w, n, risk_aversion, prior_weights, order
        )

        return prog, res

    # -- constraints --------------------------------------------------------

    def _constraint_from(
        self,
        primitive: str,
        params: dict[str, Any],
        bp: PortfolioBlueprint,
        prog: Program,
        w: Weights,
        n: int,
        provenance: str,
    ) -> Optional[list[Constraint]]:
        if primitive == "WEIGHT_SUM":
            total = float(params.get("total", 1.0))
            return [
                Constraint(
                    expr=Dot(prog.params["ones"], w),
                    rel=Rel.EQ,
                    rhs=Const(total, Dim.SCALAR),
                    label="budget" if total == 1.0 else "net_exposure",
                    provenance=provenance,
                )
            ]

        if primitive == "WEIGHT_BOX":
            out: list[Constraint] = []
            if "lower" in params:
                out.append(
                    Constraint(
                        expr=w,
                        rel=Rel.GE,
                        rhs=Const(float(params["lower"]), Dim.SCALAR),
                        label="long_only" if float(params["lower"]) == 0.0 else "weight_lower",
                        provenance=provenance,
                    )
                )
            if "upper" in params:
                out.append(
                    Constraint(
                        expr=w,
                        rel=Rel.LE,
                        rhs=Const(float(params["upper"]), Dim.SCALAR),
                        label="position_cap",
                        provenance=provenance,
                    )
                )
            return out or None

        if primitive == "GROUP_EXPOSURE":
            gname = str(params.get("group", "")).strip()
            if not gname:
                return None
            indicator = self._indicator_for(bp, gname, prog.asset_order)
            if indicator is None or not any(indicator):
                # The mandate names a group that matches no position. Emitting the
                # program without the constraint would certify a strictly weaker
                # problem than the mandate -- a typo in a sector name would silently
                # delete a compliance limit. Refuse instead: this is a translation
                # failure, not an assumption to record and move past. Listing the
                # groups that DO exist makes the refusal actionable without guessing.
                known = self._known_groups(bp)
                raise TranslationError(
                    f"Mandate constrains group {gname!r} ({provenance!r}), which matches "
                    f"no position in the book. A program omitting it would be weaker "
                    f"than the mandate it claims to encode. Fix the group name or "
                    f"remove the clause. Groups present in this book: "
                    f"{', '.join(sorted(known)) or '(none)'}. Matching is exact "
                    f"(case-insensitive); partial names are not guessed."
                )
            pname = f"g_{gname}"
            prog.params[pname] = group_indicator(gname, n)
            prog.param_values[pname] = indicator
            out2: list[Constraint] = []
            if "upper" in params:
                out2.append(
                    Constraint(
                        expr=Dot(prog.params[pname], w),
                        rel=Rel.LE,
                        rhs=Const(float(params["upper"]), Dim.SCALAR),
                        label=f"{gname}_cap",
                        provenance=provenance,
                    )
                )
            if "lower" in params:
                out2.append(
                    Constraint(
                        expr=Dot(prog.params[pname], w),
                        rel=Rel.GE,
                        rhs=Const(float(params["lower"]), Dim.SCALAR),
                        label=f"{gname}_floor",
                        provenance=provenance,
                    )
                )
            return out2 or None

        if primitive == "TURNOVER_L1":
            upper = params.get("upper")
            if upper is None:
                return None
            return [
                Constraint(
                    expr=Norm(BinOp(Op.SUB, w, prog.params["w_current"]), p=1),
                    rel=Rel.LE,
                    rhs=Const(float(upper), Dim.SCALAR),
                    label="turnover",
                    provenance=provenance,
                )
            ]

        if primitive == "HHI":
            # "diversified" with no number attached. We do not invent a threshold.
            prog.assumptions.append(
                f"Mandate {provenance!r} asks for diversification without a numeric "
                f"threshold. No HHI constraint emitted -- the requirement is real but "
                f"underspecified, and picking a bound would be fabrication."
            )
            return None

        return None

    @staticmethod
    def _indicator_for(
        bp: PortfolioBlueprint, group: str, order: tuple[str, ...]
    ) -> Optional[list[float]]:
        """
        1.0 for positions matching the named sector / primitive / region.

        Matching is exact after case-normalization, never substring. The old
        substring rule made "tech" silently match sector "Technology" and made
        "stock" match every raw class "common stock" -- the constrained set
        depended on accidental string containment, which is a guess by another
        name. A near-miss now fails to match, and the GROUP_EXPOSURE caller
        turns that into a refusal that lists the groups that do exist.
        """
        g = group.strip().lower()
        idx = {p.symbol: p for p in bp.positions}
        vec: list[float] = []
        for sym in order:
            p = idx[sym]
            fields = [
                (p.sector or "").strip().lower(),
                (p.primitive or "").strip().lower(),
                (p.region or "").strip().lower(),
                (p.raw_asset_class or "").strip().lower(),
            ]
            vec.append(1.0 if any(g == f for f in fields) else 0.0)
        return vec

    @staticmethod
    def _known_groups(bp: PortfolioBlueprint) -> set[str]:
        """Every group name a mandate could exactly match against this book."""
        out: set[str] = set()
        for p in bp.positions:
            for f in (p.sector, p.primitive, p.region, p.raw_asset_class):
                if f and f.strip():
                    out.add(f.strip())
        return out

    # -- objective ----------------------------------------------------------

    def _objective_from(
        self,
        intents: list[Any],
        res: CheckResult,
        prog: Program,
        w: Weights,
        n: int,
        risk_aversion: Optional[float],
        prior_weights: Optional[dict[str, float]],
        order: tuple[str, ...],
    ) -> Optional[Objective]:
        wanted = intents[0].primitive if intents else ""
        provenance = intents[0].phrase if intents else "default"

        has_risk = "Sigma" in prog.params

        if wanted == "VAR_SAMPLE" and has_risk:
            return Objective(
                Sense.MINIMIZE,
                Quad(prog.params["Sigma"], w),
                label="minimum_variance",
                provenance=provenance,
            )

        if wanted == "MEAN_VARIANCE_UTILITY" and has_risk:
            if "mu" not in prog.params:
                raise TranslationError(
                    "Mean-variance requested but no expected returns were supplied with "
                    "the risk model. Refusing to emit minimum-variance instead of the "
                    "objective the mandate named."
                )
            if risk_aversion is None:
                raise TranslationError(
                    "Mean-variance requested without a risk-aversion coefficient. lambda "
                    "carries dimension RATE/VARIANCE and cannot be defaulted without "
                    "asserting an unexamined risk preference."
                )
            # lambda/2 carries units of RATE/VARIANCE, so the product with w'Sigma w
            # is a RATE and the subtraction from mu'w is homogeneous. Typing lambda as
            # SCALAR (the common shortcut) makes the objective RATE - VARIANCE, which
            # is ill-formed and can never pass the DIM gate.
            penalty = Const(
                risk_aversion / 2.0, Dim.RATE_PER_VARIANCE, label=r"\frac{\lambda}{2}"
            )
            quad = Quad(prog.params["Sigma"], w)
            scaled = BinOp(Op.MUL, penalty, quad)
            prog.assumptions.append(
                f"lambda = {risk_aversion:g} carries units of RATE/VARIANCE -- it is the "
                f"rate the investor will trade for a unit of variance, not a free "
                f"dimensionless knob. The verifier checks that the objective is "
                f"dimensionally homogeneous under that typing; it cannot check that the "
                f"value matches the investor's actual risk preference."
            )
            return Objective(
                Sense.MAXIMIZE,
                BinOp(Op.SUB, Dot(prog.params["mu"], w), scaled),
                label="mean_variance_utility",
                provenance=provenance,
            )

        if wanted == "SHARPE_EXCESS" and has_risk:
            if "mu" not in prog.params:
                raise TranslationError(
                    "Sharpe requested but no expected returns were supplied. Refusing "
                    "to emit minimum-variance instead of the objective the mandate named."
                )
            prog.assumptions.append(
                "Sharpe maximization is non-convex in w under a budget constraint and is "
                "normally solved via the equivalent convex reformulation. The program is "
                "emitted as stated; solving it is out of scope."
            )
            return Objective(
                Sense.MAXIMIZE,
                BinOp(Op.DIV, Dot(prog.params["mu"], w), Sqrt(Quad(prog.params["Sigma"], w))),
                label="sharpe",
                provenance=provenance,
            )

        if wanted == "MEAN_ARITH":
            if "mu" not in prog.params:
                if has_risk:
                    raise TranslationError(
                        "Expected-return objective requested but no expected returns "
                        "were supplied with the risk model. Refusing to emit "
                        "minimum-variance instead of the objective the mandate named."
                    )
                return None
            return Objective(
                Sense.MAXIMIZE, Dot(prog.params["mu"], w), label="expected_return",
                provenance=provenance,
            )

        if wanted == "TURNOVER_L1":
            return Objective(
                Sense.MINIMIZE,
                Norm(BinOp(Op.SUB, w, prog.params["w_current"]), p=1),
                label="min_turnover",
                provenance=provenance,
            )

        _RISK_OBJECTIVES = frozenset(
            {"VAR_SAMPLE", "MEAN_VARIANCE_UTILITY", "SHARPE_EXCESS", "VOL_SAMPLE"}
        )
        if intents and wanted in _RISK_OBJECTIVES and not has_risk:
            raise TranslationError(
                f"Objective {wanted!r} ({provenance!r}) requires a risk model, which "
                f"this blueprint lacks. Refusing to emit a feasibility program that "
                f"omits the requested second-moment objective."
            )
        if has_risk and not intents:
            prog.assumptions.append(
                "No objective declared; minimum-variance emitted as the canonical "
                "objective requiring no preference parameter."
            )
            return Objective(
                Sense.MINIMIZE, Quad(prog.params["Sigma"], w), label="minimum_variance",
                provenance="default",
            )
        return None


def translate(
    bp: PortfolioBlueprint,
    *,
    risk_aversion: Optional[float] = None,
    prior_weights: Optional[dict[str, float]] = None,
) -> tuple[Program, CheckResult]:
    return DeterministicTranslator().translate(
        bp, risk_aversion=risk_aversion, prior_weights=prior_weights
    )
