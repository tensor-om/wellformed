"""
The admission gate.

A portfolio is admitted to the deterministic path only if every piece of
vocabulary it touches has an EXACT Phi mapping and every convention required by
that mapping is present.

The rejection policy is the whole point: a portfolio whose asset classes are
unmapped, whose return convention is unstated, or whose mandate rests on an
ambiguous word is REJECTED, not approximated. The result is a coverage number well
below 100% over messy real data. That is the intended trade -- assurance bought
with coverage, deliberately.

Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from fin.ir import MappingConfidence, Periodicity, PortfolioBlueprint, ReturnConvention
from fin.phi_fin import PhiFin


class Verdict(Enum):
    ADMITTED = "admitted"  # full deterministic path, all EXACT
    DEGRADED = "degraded"  # admitted to a restricted program (first-moment only)
    REJECTED = "rejected"


@dataclass
class CheckResult:
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)
    available_objectives: set[str] = field(default_factory=set)
    unmapped_terms: list[str] = field(default_factory=list)
    partial_terms: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.verdict in (Verdict.ADMITTED, Verdict.DEGRADED)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "reasons": self.reasons,
            "available_objectives": sorted(self.available_objectives),
            "unmapped_terms": self.unmapped_terms,
            "partial_terms": self.partial_terms,
        }


class AdmissionChecker:
    """
    Decides what class of program a blueprint may be translated into.

    Note the three-way verdict rather than a binary admit/reject. Financial data
    degrades gracefully: a portfolio with holdings but no return history genuinely
    supports exposure and budget constraints, just not variance objectives. Rather
    than reject it outright we admit it to a restricted target -- but we record
    exactly which objectives became unavailable and why, so the restriction is
    visible on the certificate rather than inferred from a missing field.
    """

    def check(self, bp: PortfolioBlueprint) -> CheckResult:
        res = CheckResult(verdict=Verdict.ADMITTED)

        # --- structural preconditions --------------------------------------
        if not bp.positions:
            res.verdict = Verdict.REJECTED
            res.reasons.append("No positions. Nothing to translate.")
            return res

        if bp.gross_market_value() <= 0:
            res.verdict = Verdict.REJECTED
            res.reasons.append(
                "Gross market value is zero. Weights are undefined -- this is the "
                "totality condition on the weight map, analogous to guarding Nat.div."
            )
            return res

        # --- blocking hazards ----------------------------------------------
        blocking = bp.blocking_hazards()
        if blocking:
            res.verdict = Verdict.REJECTED
            for h in blocking:
                res.reasons.append(f"[{h.code}] {h.message}")
            # keep scanning so the report lists every reason at once, then return
            return res

        # --- vocabulary coverage -------------------------------------------
        for p in bp.positions:
            if not p.raw_asset_class:
                res.unmapped_terms.append(f"{p.symbol}: (no asset class given)")
                continue
            entry = PhiFin.asset(p.raw_asset_class)
            if entry is None:
                res.unmapped_terms.append(f"{p.symbol}: {p.raw_asset_class!r}")
            elif entry.confidence == MappingConfidence.PARTIAL:
                res.partial_terms.append(f"{p.symbol}: {p.raw_asset_class!r} -> {entry.primitive}")

        if res.unmapped_terms:
            res.verdict = Verdict.REJECTED
            res.reasons.append(
                f"{len(res.unmapped_terms)} position(s) carry asset-class vocabulary with no "
                f"Phi entry. Refusing to guess a mapping."
            )
            return res

        # --- declared intent -------------------------------------------------
        for d in bp.declared:
            if d.confidence == MappingConfidence.UNKNOWN:
                res.verdict = Verdict.REJECTED
                res.reasons.append(
                    f"Mandate {d.phrase!r} is ambiguous and was not resolved. {d.notes}"
                )
                return res

        # --- risk model conventions ------------------------------------------
        rm = bp.risk_model
        if rm is None:
            res.verdict = Verdict.DEGRADED
            res.reasons.append(
                "No risk model. Second-moment objectives (min-variance, mean-variance, "
                "tracking error, CVaR) are unavailable; first-moment and structural "
                "constraints remain."
            )
            res.available_objectives = {"MEAN_ARITH", "HHI", "GROUP_EXPOSURE", "FEASIBILITY"}
            return res

        conv_missing: list[str] = []
        if rm.return_convention == ReturnConvention.UNKNOWN:
            conv_missing.append("return_convention")
        if rm.periodicity == Periodicity.UNKNOWN:
            conv_missing.append("periodicity")
        if conv_missing:
            res.verdict = Verdict.REJECTED
            res.reasons.append(
                f"Risk model present but {', '.join(conv_missing)} unstated. Required by "
                f"the Phi entries for variance and volatility; without them the mapping "
                f"is partial and the program is not well-defined."
            )
            return res

        if rm.n_assets != bp.n_assets:
            res.verdict = Verdict.REJECTED
            res.reasons.append(
                f"Risk model covers {rm.n_assets} assets but the book holds {bp.n_assets}. "
                f"w'Sigma w would not be the portfolio's variance."
            )
            return res

        # Same COUNT is not same MAP. The translator binds Sigma and mu positionally
        # in blueprint order; a risk model whose rows are in any other order would
        # attach asset A's variance to asset B while every shape check passes.
        # Refusing is cheaper and safer than silently reordering: reordering would
        # be a semantic edit to the trusted extraction, made after the boundary.
        if list(rm.asset_order) != bp.symbols:
            res.verdict = Verdict.REJECTED
            res.reasons.append(
                f"Risk model asset order {list(rm.asset_order)[:5]} does not match the "
                f"book's order {bp.symbols[:5]}. Positional binding would assign each "
                f"asset another asset's risk. Re-estimate or reorder the risk model to "
                f"match the holdings exactly."
            )
            return res

        res.available_objectives = {
            "MEAN_ARITH",
            "VAR_SAMPLE",
            "VOL_SAMPLE",
            "MEAN_VARIANCE_UTILITY",
            "HHI",
            "GROUP_EXPOSURE",
            "FEASIBILITY",
        }
        if rm.factor_loadings:
            res.available_objectives.add("FACTOR_EXPOSURE")
        if res.partial_terms:
            res.reasons.append(
                f"{len(res.partial_terms)} position(s) use PARTIAL mappings; admitted, but "
                f"recorded on the certificate for audit."
            )
        return res


def check(bp: PortfolioBlueprint) -> CheckResult:
    return AdmissionChecker().check(bp)
