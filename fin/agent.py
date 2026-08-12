"""
The agentic layer.

This module exists because the deterministic kernel, by design, refuses a great
deal of real input. A holdings file that says "Sr Secured Nts" instead of "bond",
or a mandate that says "keep it defensive", gets rejected by fin/checker.py -- and
that rejection is correct, because guessing would forfeit the guarantee.

The agent's job is to close that gap without dissolving the guarantee. It does so
under one architectural rule, which is the whole design:

    THE AGENT PROPOSES. THE KERNEL DISPOSES.

An agent may suggest that "Sr Secured Nts" means BOND. It may not write that into
Phi. Its proposal becomes a `Proposal` object carrying evidence and a confidence,
which is then either (a) auto-accepted if it clears a deterministic evidence bar,
(b) queued for human confirmation, or (c) rejected. Every accepted proposal is
recorded on the certificate with its provenance, so an auditor can see exactly
which mappings a model influenced.

This preserves the property that matters. A verified certificate still means the
program is dimensionally sound, feasible and non-degenerate -- those gates never
consult the agent. Neither does the admission checker: it derives vocabulary
coverage from PhiFin directly, so agent proposals -- applied or pending -- do not
move a book from REJECTED to admitted. Admission changes only when a human signs
the mapping into Phi. What the agent produces is an evidence-backed triage queue
for exactly that sign-off, recorded on the blueprint (FH-AGENT) so agent-assisted
classifications are never confused with table-native ones.

Correspondingly, the agent is off the critical path: `pipeline.run` defaults to
`use_agent=False` and the CLI requires an explicit `--agent`. Batch and corpus
runs see only the deterministic kernel.

The default proposer here is deterministic (lexical + structural evidence). An LLM
proposer plugs into the same `Proposer` protocol; see LLMProposer for the contract
it must satisfy. The pipeline runs end-to-end with no model available.

Stdlib only.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional, Protocol, Sequence

from fin.checker import Verdict, check
from fin.ir import (
    Hazard,
    MappingConfidence,
    PortfolioBlueprint,
    Position,
)
from fin.phi_fin import ASSET_PRIMITIVES, PhiFin


class Disposition(Enum):
    AUTO_ACCEPTED = "auto_accepted"  # cleared the deterministic evidence bar
    NEEDS_CONFIRMATION = "needs_confirmation"  # plausible, but a human must sign
    REJECTED = "rejected"  # insufficient evidence


@dataclass
class Proposal:
    """
    A suggested Phi extension. Never applied without a disposition.

    `evidence` is a list of human-readable strings an auditor can check. This is
    the part that makes the agent reviewable rather than oracular: a proposal that
    cannot articulate why is a proposal that should not be auto-accepted.
    """

    subject: str  # the unmapped surface term
    kind: str  # "asset_class" | "intent" | "convention"
    proposed_primitive: str
    confidence: float  # 0.0 - 1.0
    evidence: list[str] = field(default_factory=list)
    proposer: str = ""
    disposition: Disposition = Disposition.NEEDS_CONFIRMATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "kind": self.kind,
            "proposed_primitive": self.proposed_primitive,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "proposer": self.proposer,
            "disposition": self.disposition.value,
        }


class Proposer(Protocol):
    """Contract for any proposal source, deterministic or model-backed."""

    name: str

    def propose_asset_class(self, surface: str, context: dict[str, Any]) -> Optional[Proposal]:
        ...

    def propose_intent(self, phrase: str, context: dict[str, Any]) -> Optional[Proposal]:
        ...


# ---------------------------------------------------------------------------
# Deterministic proposer -- the default, no model required
# ---------------------------------------------------------------------------

# Morphological evidence: substrings that reliably indicate a class in instrument
# naming conventions. These are *evidence*, not mappings -- they raise confidence,
# they do not by themselves authorize a Phi entry.
_MORPHOLOGY: dict[str, tuple[tuple[str, ...], str]] = {
    "BOND": (
        ("bond", "note", "nts", "debenture", "sr secured", "senior", "subordinated",
         "fixed rate", "frn", "coupon", "maturity", "treas", "gilt", "bund", "muni"),
        "fixed-income naming morphology",
    ),
    "EQUITY": (
        ("share", "shs", "stock", "common", "ordinary", "class a", "class b", "adr", "gdr"),
        "equity naming morphology",
    ),
    "CASH": (
        ("cash", "deposit", "money mkt", "money market", "sweep", "t-bill", "bill",
         "repo", "settlement"),
        "cash-equivalent naming morphology",
    ),
    "FUND": (
        ("etf", "fund", "trust", "sicav", "ucits", "index", "portfolio"),
        "collective-vehicle naming morphology",
    ),
    "DERIVATIVE": (
        ("call", "put", "option", "future", "fut", "swap", "forward", "warrant", "cds"),
        "derivative naming morphology",
    ),
    "REAL_ESTATE": (("reit", "property", "realty", "estate"), "real-estate naming morphology"),
    "COMMODITY": (("gold", "silver", "oil", "gas", "wheat", "copper"), "commodity naming"),
    "CRYPTO": (("btc", "eth", "coin", "token", "crypto"), "digital-asset naming"),
}

# The evidence bar for auto-acceptance. Set high deliberately: the cost of a wrong
# auto-accept is a silently mis-classified position that passes every gate, which
# is precisely the failure mode the trusted-base discussion in DESIGN_FINANCE.md
# section 4 warns about. Below this bar a human signs.
AUTO_ACCEPT_THRESHOLD = 0.92


class LexicalProposer:
    """
    Deterministic proposer: fuzzy match against Phi's surface forms, plus
    morphological evidence from instrument naming conventions.

    Confidence is built additively from independent evidence sources and capped
    below 1.0 -- no purely lexical argument should ever be certain about semantics.
    """

    name = "lexical"

    def propose_asset_class(self, surface: str, context: dict[str, Any]) -> Optional[Proposal]:
        s = surface.strip().lower()
        if not s:
            return None

        evidence: list[str] = []
        scores: dict[str, float] = {}

        # (1) fuzzy match against known surface forms
        known = list(PhiFin.ASSET_MAP.keys())
        close = difflib.get_close_matches(s, known, n=3, cutoff=0.72)
        for match in close:
            entry = PhiFin.ASSET_MAP[match]
            ratio = difflib.SequenceMatcher(None, s, match).ratio()
            scores[entry.primitive] = scores.get(entry.primitive, 0.0) + ratio * 0.6
            evidence.append(
                f"lexically {ratio:.0%} similar to known term {match!r} -> {entry.primitive}"
            )

        # (2) morphological evidence
        for primitive, (markers, why) in _MORPHOLOGY.items():
            hits = [m for m in markers if m in s]
            if hits:
                scores[primitive] = scores.get(primitive, 0.0) + min(0.45, 0.22 * len(hits))
                evidence.append(f"contains {hits!r}: {why}")

        # (3) structural evidence from the position itself
        sym = str(context.get("symbol", ""))
        if re.fullmatch(r"[A-Z0-9]{12}", sym):
            evidence.append(f"identifier {sym!r} is ISIN-shaped (12 alphanumerics)")
        if context.get("price") and 90 <= float(context["price"]) <= 115:
            scores["BOND"] = scores.get("BOND", 0.0) + 0.10
            evidence.append(
                f"price {context['price']} lies in the 90-115 band typical of bonds quoted "
                f"as a percentage of par"
            )

        if not scores:
            return None
        best = max(scores.items(), key=lambda kv: kv[1])
        primitive, raw = best
        if primitive not in ASSET_PRIMITIVES:
            return None

        # Ambiguity penalty: if two primitives score close together, that IS the
        # finding, and confidence must reflect it.
        ranked = sorted(scores.values(), reverse=True)
        margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]
        conf = min(0.95, raw) * (0.6 + 0.4 * min(1.0, margin / 0.3))
        if len(ranked) > 1 and margin < 0.1:
            evidence.append(
                f"WARNING: {len(ranked)} primitives score within {margin:.2f}; the term is "
                f"genuinely ambiguous on lexical evidence alone"
            )

        return Proposal(
            subject=surface,
            kind="asset_class",
            proposed_primitive=primitive,
            confidence=conf,
            evidence=evidence,
            proposer=self.name,
            disposition=(
                Disposition.AUTO_ACCEPTED
                if conf >= AUTO_ACCEPT_THRESHOLD
                else Disposition.NEEDS_CONFIRMATION
            ),
        )

    def propose_intent(self, phrase: str, context: dict[str, Any]) -> Optional[Proposal]:
        """
        Lexical proposal for an unmatched mandate fragment.

        Deliberately conservative: it will suggest a primitive but essentially never
        auto-accept, because mandate language carries legal weight and a
        misinterpreted constraint is a compliance event, not a data-quality issue.
        """
        p = phrase.strip().lower()
        if not p:
            return None
        hints: list[tuple[str, str, str]] = [
            (r"\bdefensive\b|\bconservative\b|\bcapital preservation\b", "VAR_SAMPLE",
             "risk-averse language, but no numeric threshold is stated"),
            (r"\bgrowth\b|\baggressive\b", "MEAN_ARITH", "return-seeking language"),
            (r"\bincome\b|\byield\b", "MEAN_ARITH", "income orientation"),
            (r"\bbalanced\b", "MEAN_VARIANCE_UTILITY", "balanced mandate language"),
            (r"\bhedge", "WEIGHT_SUM", "hedging language implies a net-exposure target"),
        ]
        for pattern, primitive, why in hints:
            if re.search(pattern, p):
                return Proposal(
                    subject=phrase,
                    kind="intent",
                    proposed_primitive=primitive,
                    confidence=0.35,
                    evidence=[
                        why,
                        "qualitative mandate language does not determine a numeric "
                        "constraint; a human must supply the threshold",
                    ],
                    proposer=self.name,
                    disposition=Disposition.NEEDS_CONFIRMATION,
                )
        return None


class LLMProposer:
    """
    Adapter for a model-backed proposer.

    The contract, which is the only thing that keeps this safe:

      * `fn(prompt) -> str` returns text; this class parses it into a Proposal.
      * A model proposal NEVER auto-accepts. Its ceiling is NEEDS_CONFIRMATION,
        enforced here rather than trusted to the model or the prompt.
      * The model's stated reasoning is stored as evidence and is auditable.
      * The model never sees the gates and cannot influence verification.

    Capping model proposals at NEEDS_CONFIRMATION regardless of stated confidence
    is not excessive caution. A model's self-reported confidence is not calibrated
    against the semantics of a specific desk's vocabulary, and the failure it
    produces -- a well-formed, gate-passing, wrongly-classified position -- is
    invisible downstream. Lexical evidence can clear the bar because it is
    checkable by inspection; a model's assertion cannot.
    """

    name = "llm"

    def __init__(self, fn: Callable[[str], str]) -> None:
        self.fn = fn

    def _ask(self, subject: str, kind: str, context: dict[str, Any]) -> Optional[Proposal]:
        allowed = sorted(ASSET_PRIMITIVES) if kind == "asset_class" else ["<intent primitive>"]
        prompt = (
            f"Classify this financial term into exactly one primitive.\n"
            f"Term: {subject!r}\nContext: {context!r}\n"
            f"Allowed primitives: {allowed}\n"
            f"Reply as: PRIMITIVE|confidence_0_to_1|one-sentence reason\n"
            f"If the term is genuinely ambiguous, reply: AMBIGUOUS|0|reason"
        )
        try:
            raw = self.fn(prompt).strip()
        except Exception as e:  # pragma: no cover - depends on caller's transport
            return Proposal(
                subject=subject, kind=kind, proposed_primitive="", confidence=0.0,
                evidence=[f"proposer call failed: {e}"], proposer=self.name,
                disposition=Disposition.REJECTED,
            )
        parts = [x.strip() for x in raw.split("|")]
        if len(parts) < 3 or parts[0].upper() == "AMBIGUOUS":
            return Proposal(
                subject=subject, kind=kind, proposed_primitive="", confidence=0.0,
                evidence=[f"model declined or returned unparseable output: {raw!r}"],
                proposer=self.name, disposition=Disposition.REJECTED,
            )
        primitive = parts[0].upper()
        try:
            conf = float(parts[1])
        except ValueError:
            conf = 0.0
        if kind == "asset_class" and primitive not in ASSET_PRIMITIVES:
            return Proposal(
                subject=subject, kind=kind, proposed_primitive="", confidence=0.0,
                evidence=[f"model returned {primitive!r}, which is outside the primitive set"],
                proposer=self.name, disposition=Disposition.REJECTED,
            )
        return Proposal(
            subject=subject,
            kind=kind,
            proposed_primitive=primitive,
            confidence=min(conf, 0.90),  # hard ceiling, below AUTO_ACCEPT_THRESHOLD
            evidence=[f"model reasoning: {parts[2]}"],
            proposer=self.name,
            disposition=Disposition.NEEDS_CONFIRMATION,  # never auto
        )

    def propose_asset_class(self, surface: str, context: dict[str, Any]) -> Optional[Proposal]:
        return self._ask(surface, "asset_class", context)

    def propose_intent(self, phrase: str, context: dict[str, Any]) -> Optional[Proposal]:
        return self._ask(phrase, "intent", context)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass
class ResolutionReport:
    """What the agent did, in a form an auditor can review line by line."""

    rounds: int = 0
    proposals: list[Proposal] = field(default_factory=list)
    applied: list[Proposal] = field(default_factory=list)
    pending: list[Proposal] = field(default_factory=list)
    initial_verdict: str = ""
    final_verdict: str = ""
    unresolved: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "initial_verdict": self.initial_verdict,
            "final_verdict": self.final_verdict,
            "proposals": [p.to_dict() for p in self.proposals],
            "applied": [p.to_dict() for p in self.applied],
            "pending_human_confirmation": [p.to_dict() for p in self.pending],
            "unresolved": self.unresolved,
        }


class ResolutionAgent:
    """
    Iteratively attempts to move a blueprint from REJECTED toward ADMITTED by
    proposing mappings for whatever the checker complained about.

    Terminates when the checker admits, when a round produces no new applied
    proposals, or at `max_rounds`. Bounded and deterministic given a deterministic
    proposer.
    """

    def __init__(
        self,
        proposers: Optional[Sequence[Proposer]] = None,
        *,
        auto_accept: bool = True,
        max_rounds: int = 4,
    ) -> None:
        self.proposers: list[Proposer] = list(proposers) if proposers else [LexicalProposer()]
        self.auto_accept = auto_accept
        self.max_rounds = max_rounds

    def resolve(self, bp: PortfolioBlueprint) -> tuple[PortfolioBlueprint, ResolutionReport]:
        report = ResolutionReport()
        report.initial_verdict = check(bp).verdict.value

        for round_i in range(self.max_rounds):
            res = check(bp)
            report.rounds = round_i + 1
            if res.verdict != Verdict.REJECTED:
                break

            applied_this_round = 0

            # --- unmapped asset classes ---------------------------------
            for pos in list(bp.positions):
                if pos.primitive:
                    continue
                if not pos.raw_asset_class:
                    continue
                proposal = self._best_proposal_for_asset(pos)
                if proposal is None:
                    report.unresolved.append(
                        f"{pos.symbol}: no proposer could classify {pos.raw_asset_class!r}"
                    )
                    continue
                report.proposals.append(proposal)
                if proposal.disposition == Disposition.AUTO_ACCEPTED and self.auto_accept:
                    self._apply_asset(bp, pos, proposal)
                    report.applied.append(proposal)
                    applied_this_round += 1
                elif proposal.disposition == Disposition.NEEDS_CONFIRMATION:
                    report.pending.append(proposal)

            # --- unresolved mandate fragments ---------------------------
            for d in list(bp.declared):
                if d.confidence != MappingConfidence.UNKNOWN:
                    continue
                for p in self.proposers:
                    prop = p.propose_intent(d.phrase, {})
                    if prop is not None:
                        report.proposals.append(prop)
                        report.pending.append(prop)
                        break

            if applied_this_round == 0:
                break

        report.final_verdict = check(bp).verdict.value
        return bp, report

    # -- internals ----------------------------------------------------------

    def _best_proposal_for_asset(self, pos: Position) -> Optional[Proposal]:
        ctx = {
            "symbol": pos.symbol,
            "price": pos.price,
            "currency": pos.currency,
            "sector": pos.sector,
        }
        best: Optional[Proposal] = None
        for p in self.proposers:
            prop = p.propose_asset_class(pos.raw_asset_class, ctx)
            if prop is None:
                continue
            if best is None or prop.confidence > best.confidence:
                best = prop
        return best

    @staticmethod
    def _apply_asset(bp: PortfolioBlueprint, pos: Position, proposal: Proposal) -> None:
        """
        Replace the position with a classified copy, and record the provenance.

        Note it writes to the BLUEPRINT, never to PhiFin. The table stays pristine;
        the influence is local to this portfolio and visible on its certificate.
        """
        i = bp.positions.index(pos)
        bp.positions[i] = Position(
            symbol=pos.symbol,
            quantity=pos.quantity,
            price=pos.price,
            currency=pos.currency,
            raw_asset_class=pos.raw_asset_class,
            primitive=proposal.proposed_primitive,
            sector=pos.sector,
            region=pos.region,
            fx_rate_to_base=pos.fx_rate_to_base,
        )
        # Drop the blocking hazard this resolves, and leave an audit trail.
        bp.hazards = [
            h
            for h in bp.hazards
            if not (h.code == "FH-UNMAPPED" and h.subject == pos.symbol)
        ]
        bp.hazards.append(
            Hazard(
                "FH-AGENT",
                f"{pos.symbol}: asset class {pos.raw_asset_class!r} was classified as "
                f"{proposal.proposed_primitive} by the {proposal.proposer} proposer at "
                f"confidence {proposal.confidence:.2f}, not by a native Phi entry. "
                f"Evidence: {'; '.join(proposal.evidence)}",
                blocking=False,
                subject=pos.symbol,
            )
        )
        bp.primitives.setdefault(proposal.proposed_primitive, MappingConfidence.PARTIAL)
        bp.metadata.setdefault("agent_assisted", []).append(
            {"symbol": pos.symbol, **proposal.to_dict()}
        )


def resolve(
    bp: PortfolioBlueprint, proposers: Optional[Sequence[Proposer]] = None
) -> tuple[PortfolioBlueprint, ResolutionReport]:
    return ResolutionAgent(proposers).resolve(bp)
