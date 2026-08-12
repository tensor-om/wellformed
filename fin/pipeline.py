"""
End-to-end orchestration: raw input -> blueprint -> program -> certificate -> tensor.

One function, `run`, threading the stages together with the agent optionally
inserted between extraction and admission.

Stdlib only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from fin.agent import Proposer, ResolutionAgent, ResolutionReport
from fin.algebra import Measure, Program
from fin.checker import CheckResult, check
from fin.extractors import (
    from_holdings_csv,
    from_holdings_json,
    from_mandate_text,
    from_returns_panel,
    from_risk_model,
)
from fin.ir import Periodicity, PortfolioBlueprint, ReturnConvention
from fin.tensor import TensorRecord, export
from fin.translator import TranslationError, translate
from fin.verifier import Certificate, verify


@dataclass
class PipelineResult:
    blueprint: PortfolioBlueprint
    check: CheckResult
    program: Optional[Program] = None
    certificate: Optional[Certificate] = None
    tensor: Optional[TensorRecord] = None
    agent_report: Optional[ResolutionReport] = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.certificate is not None and self.certificate.verified

    def summary(self) -> str:
        lines: list[str] = []
        bp = self.blueprint
        lines.append(f"portfolio        : {bp.source.name}  ({bp.n_assets} positions)")
        lines.append(f"blueprint hash   : {bp.content_hash()}")
        lines.append(f"admission        : {self.check.verdict.value.upper()}")
        for r in self.check.reasons:
            lines.append(f"  - {r}")
        if self.agent_report:
            a = self.agent_report
            lines.append(
                f"agent            : {a.initial_verdict} -> {a.final_verdict} "
                f"in {a.rounds} round(s); {len(a.applied)} applied, "
                f"{len(a.pending)} pending confirmation"
            )
            for p in a.pending:
                lines.append(f"  ? {p.subject!r} -> {p.proposed_primitive} "
                             f"(conf {p.confidence:.2f}, {p.proposer}) NEEDS SIGN-OFF")
        if self.error:
            lines.append(f"error            : {self.error}")
        if self.program:
            obj = self.program.objective
            lines.append(f"objective        : {obj.label if obj else '(feasibility only)'}")
            lines.append(f"constraints      : {len(self.program.constraints)}")
            for c in self.program.constraints:
                lines.append(f"  * {c.label:<18} {c.latex()}")
        if self.certificate:
            cert = self.certificate
            lines.append(f"certificate      : {'VERIFIED' if cert.verified else 'FAILED'}")
            for g in cert.gates:
                mark = "pass" if g.passed else "FAIL"
                lines.append(f"  [{mark}] {g.code:<10} {g.detail}")
            if cert.assumptions:
                lines.append("assumptions (not verified, recorded):")
                for a2 in cert.assumptions:
                    lines.append(f"  ! {a2}")
        if self.tensor:
            lines.append(
                f"tensor           : {len(self.tensor.features)} features, "
                f"schema {self.tensor.schema_version} ({self.tensor.schema_hash})"
            )
        return "\n".join(lines)


def run(
    *,
    holdings_csv: Optional[str] = None,
    holdings_json: Optional[str | list[dict[str, Any]]] = None,
    mandate: Optional[str] = None,
    returns: Optional[Mapping[str, Sequence[float]]] = None,
    risk_model: Optional[str | Mapping[str, Any]] = None,
    convention: ReturnConvention = ReturnConvention.UNKNOWN,
    periodicity: Periodicity = Periodicity.UNKNOWN,
    measure: Optional[Measure] = None,
    mu_periodicity: Optional[Periodicity] = None,
    mu_measure: Optional[Measure] = None,
    source: str = "supplied",
    are_prices: bool = False,
    name: str = "portfolio",
    base_currency: str = "USD",
    risk_aversion: Optional[float] = None,
    use_agent: bool = False,
    proposers: Optional[Sequence[Proposer]] = None,
    require_verified_export: bool = True,
) -> PipelineResult:
    """
    Run the full pipeline. Every stage is optional except holdings.

    Second moments arrive by exactly one of two doors, never both. `returns`
    estimates them here (`from_returns_panel`); `risk_model` accepts a
    pre-computed covariance -- a vendor matrix, an options-desk implied Sigma --
    that this system did not compute (`from_risk_model`). Supplying both is a
    ValueError rather than a precedence rule: which Sigma reached the certificate
    would then depend on an ordering nobody declared, and that is the whole class
    of error this boundary exists to stop.

    `measure` is required when `risk_model` is set and has no default, for the
    same reason `convention` and `periodicity` have none: a default would be a
    silent claim about numbers this system never saw. `convention` and
    `periodicity` keep their UNKNOWN sentinel, which the extractor turns into a
    blocking hazard, so a forgotten declaration surfaces as a REJECTED verdict
    naming FH-RETCONV or FH-PERIOD rather than a guess. `mu_periodicity` and
    `mu_measure` describe the supplied expected returns when they differ from the
    covariance's -- daily vendor risk against a monthly physical alpha is routine,
    and HORIZON and MEASURE refuse the combination instead of converting it.
    `source` is the caller's provenance label; the payload cannot override it.

    `use_agent` defaults to False: the proposal agent is OFF the critical path.
    Batch and corpus runs get the pure deterministic kernel, where every mapping
    comes from a native Phi entry. Opting in (interactive triage of a rejected
    book) inserts the agent between extraction and admission, but proposals do
    not affect admission: the checker derives vocabulary coverage from PhiFin
    directly, so unmapped asset classes stay REJECTED until a human signs the
    mapping into Phi. What the agent yields is an evidence-backed triage queue,
    written only to the blueprint with an FH-AGENT audit trail.
    """

    if returns is not None and risk_model is not None:
        raise ValueError(
            "returns and risk_model are mutually exclusive: one estimates the second "
            "moment from a sample, the other accepts one this system did not compute. "
            "Supply exactly one, so the certificate can say which it was."
        )

    has_second_moment = returns is not None or risk_model is not None
    if risk_model is None:
        if measure is not None or mu_periodicity is not None or mu_measure is not None:
            raise ValueError(
                "measure / mu_periodicity / mu_measure describe a supplied risk model and "
                "have no meaning without risk_model=...; refusing to ignore them silently."
            )
        if source != "supplied":
            raise ValueError(
                "source describes a supplied risk model and has no meaning without "
                "risk_model=...; refusing to ignore it silently."
            )
    if not has_second_moment and (
        are_prices
        or convention != ReturnConvention.UNKNOWN
        or periodicity != Periodicity.UNKNOWN
    ):
        raise ValueError(
            "convention / periodicity / are_prices describe a return history or supplied "
            "risk model and have no meaning without returns=... or risk_model=...; "
            "refusing to ignore them silently."
        )
    if risk_model is not None and measure is None:
        raise ValueError(
            "measure is required when risk_model is supplied: state PHYSICAL or "
            "RISK_NEUTRAL. Without it the MEASURE gate passes vacuously on a "
            "covariance whose distribution this system cannot check."
        )

    # --- 1. extract ------------------------------------------------------
    if holdings_csv is not None:
        bp = from_holdings_csv(holdings_csv, name=name, base_currency=base_currency)
    elif holdings_json is not None:
        bp = from_holdings_json(holdings_json, name=name, base_currency=base_currency)
    else:
        raise ValueError("supply holdings_csv or holdings_json")

    if mandate:
        bp = from_mandate_text(bp, mandate)
    if returns is not None:
        bp = from_returns_panel(
            bp, returns, convention=convention, periodicity=periodicity, are_prices=are_prices
        )
    if risk_model is not None:
        assert measure is not None  # enforced above; narrows for mypy
        bp = from_risk_model(
            bp,
            risk_model,
            convention=convention,
            periodicity=periodicity,
            measure=measure,
            mu_periodicity=mu_periodicity,
            mu_measure=mu_measure,
            source=source,
        )

    # --- 2. agent (optional, between extraction and admission) -----------
    agent_report: Optional[ResolutionReport] = None
    if use_agent:
        bp, agent_report = ResolutionAgent(proposers).resolve(bp)

    # --- 3. admission ----------------------------------------------------
    res = check(bp)
    result = PipelineResult(blueprint=bp, check=res, agent_report=agent_report)
    if not res.ok:
        return result

    # --- 4. translate ----------------------------------------------------
    try:
        prog, res = translate(bp, risk_aversion=risk_aversion)
    except TranslationError as e:
        result.error = str(e)
        return result
    result.program = prog
    result.check = res

    # --- 5. verify -------------------------------------------------------
    cert = verify(prog, bp)
    result.certificate = cert

    # --- 6. export -------------------------------------------------------
    if cert.verified or not require_verified_export:
        result.tensor = export(prog, cert, bp, require_verified=require_verified_export)
    return result


def to_json(result: PipelineResult) -> str:
    return json.dumps(
        {
            "blueprint": result.blueprint.to_dict(),
            "check": result.check.to_dict(),
            "program": result.program.to_dict() if result.program else None,
            "program_latex": result.program.latex() if result.program else None,
            "certificate": result.certificate.to_dict() if result.certificate else None,
            "agent": result.agent_report.to_dict() if result.agent_report else None,
            "tensor": result.tensor.to_dict() if result.tensor else None,
            "error": result.error,
        },
        indent=2,
        sort_keys=True,
        default=str,
    )
