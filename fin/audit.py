"""
Tooling for the phi-table audit.

The phi-table is the trusted base (DESIGN_FINANCE.md section 4): the pipeline checks
that a mapping EXISTS and is flagged EXACT, and cannot check that it DENOTES what it
claims. Auditing it is therefore not a coding task -- it requires someone who runs a
book to confirm, entry by entry, that the mapping matches what their desk means.

That said, "go review 66 entries with a portfolio manager" is a bad ask. It burns
their time on entries that do not matter and produces no record. This module turns
the audit into four executable steps:

  1. RANK      -- measure which entries carry the most weight, so review time goes
                  where being wrong is most expensive.
  2. HARVEST   -- run the extractor over the desk's REAL files and collect the
                  vocabulary phi does not cover. This is the step that matters
                  most: reviewing terms in the abstract is far less useful than
                  reviewing the terms that actually appear in their book, ranked by
                  the market value riding on each.
  3. QUESTION  -- emit a document of specific, answerable questions rather than a
                  dump of a data structure. "Does 'volatility' on your desk mean
                  sample standard deviation of arithmetic returns, annualized by
                  sqrt(252)?" is answerable. "Review this mapping" is not.
  4. SIGN OFF  -- record who confirmed what and when, so the trusted base has an
                  audit trail rather than resting on an undocumented conversation.

The ranking in step 1 is a *measurement*, not a heuristic: an entry's blast radius
is computed by disabling it and counting how many corpus cases change verdict.

Stdlib only.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

from fin.extractors import _resolve_columns, from_holdings_csv
from fin.ir import MappingConfidence
from fin.phi_fin import PhiFin, phi_override
from fin.stats import AMBIGUOUS, REGISTRY


# ===========================================================================
# 1. RANK -- which entries matter most
# ===========================================================================


@dataclass
class EntryRank:
    """One phi entry with the evidence for how much review attention it deserves."""

    surface: str
    primitive: str
    confidence: str
    kind: str  # "asset" | "stat"
    corpus_cases_affected: int = 0
    market_value_at_stake: float = 0.0
    portfolios_touched: int = 0
    requires: tuple[str, ...] = ()
    notes: str = ""

    @property
    def priority(self) -> str:
        """
        Review priority.

        EXACT entries with wide reach are the dangerous ones: the pipeline trusts
        them completely, so a wrong EXACT mapping is silent and systematic. A wrong
        PARTIAL entry is already flagged on every certificate, so it is visible.
        """
        if self.confidence == "exact" and (
            self.corpus_cases_affected > 0 or self.market_value_at_stake > 0
        ):
            return "HIGH"
        if self.confidence == "exact":
            return "MEDIUM"
        return "LOW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "primitive": self.primitive,
            "confidence": self.confidence,
            "kind": self.kind,
            "priority": self.priority,
            "corpus_cases_affected": self.corpus_cases_affected,
            "market_value_at_stake": self.market_value_at_stake,
            "portfolios_touched": self.portfolios_touched,
            "requires": list(self.requires),
            "notes": self.notes,
        }


def blast_radius(surface: str) -> int:
    """
    How many replay-corpus cases change verdict if this entry is removed.

    A measurement rather than a guess: the entry is genuinely disabled and the
    corpus genuinely re-run, so the number reflects actual downstream dependence
    rather than an assumption about which entries are popular.

    This is the ONLY function in the codebase with a legitimate reason to mutate
    phi, and it goes through `phi_override` rather than its own try/finally. The
    distinction matters. A hand-rolled try/finally is "we remembered to clean up";
    the context manager restores from a full snapshot, refuses to nest, and
    verifies the fingerprint on exit -- so a failed restoration raises at the point
    of failure instead of silently corrupting every later result in the process.
    """
    import benchmarks.fin_replay as replay  # local import; benchmarks is not a package dep

    if PhiFin._norm(surface) not in PhiFin.ASSET_MAP:
        return 0

    base = {r.name: (r.verdict, r.program_hash) for r in replay.run_all()}
    with phi_override(disable_assets=(surface,)):
        after = {r.name: (r.verdict, r.program_hash) for r in replay.run_all()}

    return sum(1 for k in base if base[k] != after.get(k))


def rank_entries(
    portfolios: Optional[Iterable[Path]] = None, *, measure_blast: bool = False
) -> list[EntryRank]:
    """
    Rank every phi entry by review priority.

    `portfolios` should point at the desk's real holdings files. Without them the
    ranking falls back to table structure alone, which is much weaker -- an entry's
    importance is a property of the book it is applied to, not of the table.
    """
    ranks: dict[str, EntryRank] = {}

    for surface, entry in PhiFin.ASSET_MAP.items():
        ranks[surface] = EntryRank(
            surface=surface,
            primitive=entry.primitive,
            confidence=entry.confidence.value,
            kind="asset",
            requires=entry.requires,
            notes=entry.notes,
        )
    for surface, entry in PhiFin.STAT_MAP.items():
        ranks[surface] = EntryRank(
            surface=surface,
            primitive=entry.primitive or "(unresolved)",
            confidence=entry.confidence.value,
            kind="stat",
            requires=entry.requires,
            notes=entry.notes,
        )

    if portfolios:
        for path in portfolios:
            try:
                bp = from_holdings_csv(path.read_text(), name=path.stem)
            except (OSError, UnicodeDecodeError, ValueError):
                # Narrow, and deliberately not silent-for-everything: a
                # `except Exception: continue` here would swallow a genuine bug in
                # the extractor and report the ranking as if the file simply had
                # no positions. Unreadable files are skipped; broken code is not.
                continue
            for pos in bp.positions:
                key = PhiFin._norm(pos.raw_asset_class)
                if key in ranks:
                    ranks[key].market_value_at_stake += abs(pos.market_value)
                    ranks[key].portfolios_touched += 1

    if measure_blast:
        for surface, r in ranks.items():
            if r.kind == "asset":
                r.corpus_cases_affected = blast_radius(surface)

    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return sorted(
        ranks.values(),
        key=lambda r: (order[r.priority], -r.market_value_at_stake, -r.corpus_cases_affected, r.surface),
    )


# ===========================================================================
# 2. HARVEST -- what the desk's own data uses that phi does not cover
# ===========================================================================


@dataclass
class UnmappedTerm:
    """A vocabulary item present in real data with no phi entry."""

    surface: str
    kind: str  # "asset_class" | "sector" | "column"
    occurrences: int = 0
    market_value: float = 0.0
    example_symbols: list[str] = field(default_factory=list)
    example_files: list[str] = field(default_factory=list)
    agent_proposal: Optional[str] = None
    agent_confidence: float = 0.0
    agent_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "kind": self.kind,
            "occurrences": self.occurrences,
            "market_value": self.market_value,
            "example_symbols": self.example_symbols[:5],
            "example_files": self.example_files[:3],
            "agent_proposal": self.agent_proposal,
            "agent_confidence": round(self.agent_confidence, 3),
            "agent_evidence": self.agent_evidence,
        }


@dataclass
class HarvestReport:
    files_scanned: int = 0
    files_failed: list[str] = field(default_factory=list)
    positions_seen: int = 0
    total_market_value: float = 0.0
    mapped_market_value: float = 0.0
    unmapped: list[UnmappedTerm] = field(default_factory=list)
    unknown_columns: dict[str, int] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Fraction of market value that phi can already classify."""
        return (
            self.mapped_market_value / self.total_market_value
            if self.total_market_value > 0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_scanned": self.files_scanned,
            "files_failed": self.files_failed,
            "positions_seen": self.positions_seen,
            "total_market_value": self.total_market_value,
            "mapped_market_value": self.mapped_market_value,
            "coverage": self.coverage,
            "unmapped": [u.to_dict() for u in self.unmapped],
            "unknown_columns": self.unknown_columns,
        }


def harvest(paths: Iterable[Path], *, propose: bool = True) -> HarvestReport:
    """
    Scan real holdings files and collect everything phi does not cover.

    Ranked by MARKET VALUE, not by frequency. A term appearing once on a position
    worth 40% of the book deserves more review attention than a term appearing
    fifty times across rounding-error positions, and frequency ranking gets that
    exactly backwards.

    `propose` runs the lexical agent in suggest-only mode so each unmapped term
    arrives at the review with a candidate and its evidence. The reviewer then
    confirms or corrects rather than starting from nothing -- and, per the agent's
    standing rule, nothing is applied without that confirmation.
    """
    from fin.agent import LexicalProposer

    report = HarvestReport()
    terms: dict[str, UnmappedTerm] = {}
    proposer = LexicalProposer() if propose else None

    for path in paths:
        try:
            text = path.read_text()
        except OSError as e:
            report.files_failed.append(f"{path.name}: {e}")
            continue

        # Column-level coverage: a column we cannot resolve is information dropped
        # at the boundary, which is worth surfacing separately from vocabulary.
        try:
            header = next(csv.reader(io.StringIO(text)))
            resolved = set(_resolve_columns(header).values())
            for h in header:
                if h not in resolved:
                    report.unknown_columns[h] = report.unknown_columns.get(h, 0) + 1
        except (StopIteration, csv.Error):
            pass

        try:
            bp = from_holdings_csv(text, name=path.stem)
        except Exception as e:  # noqa: BLE001 - a malformed file must not abort the scan
            report.files_failed.append(f"{path.name}: {e}")
            continue

        report.files_scanned += 1
        for pos in bp.positions:
            mv = abs(pos.market_value)
            report.positions_seen += 1
            report.total_market_value += mv

            if pos.primitive:
                report.mapped_market_value += mv
                continue

            raw = pos.raw_asset_class or "(blank)"
            t = terms.setdefault(raw, UnmappedTerm(surface=raw, kind="asset_class"))
            t.occurrences += 1
            t.market_value += mv
            if pos.symbol not in t.example_symbols:
                t.example_symbols.append(pos.symbol)
            if path.name not in t.example_files:
                t.example_files.append(path.name)

            if proposer is not None and t.agent_proposal is None:
                p = proposer.propose_asset_class(
                    raw, {"symbol": pos.symbol, "price": pos.price, "sector": pos.sector}
                )
                if p is not None:
                    t.agent_proposal = p.proposed_primitive
                    t.agent_confidence = p.confidence
                    t.agent_evidence = list(p.evidence)

    report.unmapped = sorted(terms.values(), key=lambda t: -t.market_value)
    return report


# ===========================================================================
# 3. QUESTION -- the review document
# ===========================================================================


def questionnaire(
    ranks: list[EntryRank],
    harvest_report: Optional[HarvestReport] = None,
    *,
    max_entries: int = 25,
) -> str:
    """
    Emit the review document, in Markdown, as specific answerable questions.

    Structure is deliberate. Section 1 is the desk's OWN unmapped vocabulary,
    because that is the part they can answer immediately and the part with money
    attached. Section 2 is the ambiguous words, which need a desk convention rather
    than a mapping. Section 3 is the existing EXACT entries most worth challenging.

    Existing entries come last on purpose: an hour spent confirming that "common
    stock" means EQUITY is an hour not spent on the terms that are actually
    blocking their book.
    """
    lines: list[str] = [
        "# phi-table audit",
        "",
        f"*Generated {date.today().isoformat()}. "
        "Every answer here becomes part of the trusted base.*",
        "",
        "## How to use this",
        "",
        "The pipeline machine-checks that a mapping **exists**. It cannot check that "
        "the mapping **means** what it claims. That is what this document is for: "
        "each answer below is a statement that a term on this desk denotes a specific "
        "mathematical object. A wrong answer produces programs that are dimensionally "
        "sound, feasible, gate-passing, and false.",
        "",
        "Answer in the `->` slots. Anything left blank stays unmapped, which is safe: "
        "the pipeline refuses unmapped vocabulary rather than guessing at it.",
        "",
    ]

    # --- Section 1: their own unmapped vocabulary --------------------------
    if harvest_report is not None and harvest_report.unmapped:
        cov = harvest_report.coverage
        lines += [
            "---",
            "",
            "## 1. Vocabulary in your files that phi does not cover",
            "",
            f"Scanned **{harvest_report.files_scanned} file(s)**, "
            f"**{harvest_report.positions_seen} positions**. "
            f"phi currently classifies **{cov:.1%}** of market value.",
            "",
            "Ordered by market value at stake, not frequency: a term on one large "
            "position matters more than a term on fifty small ones.",
            "",
        ]
        for i, t in enumerate(harvest_report.unmapped, 1):
            share = (
                t.market_value / harvest_report.total_market_value
                if harvest_report.total_market_value > 0
                else 0.0
            )
            lines += [
                f"### 1.{i}  `{t.surface}`",
                "",
                f"- **{share:.1%} of book** ({t.market_value:,.0f}) across "
                f"{t.occurrences} position(s)",
                f"- examples: {', '.join(t.example_symbols[:5])}",
            ]
            if t.agent_proposal:
                lines.append(
                    f"- automated guess: **{t.agent_proposal}** "
                    f"(confidence {t.agent_confidence:.2f} — below the auto-accept bar, "
                    f"so it needs your confirmation)"
                )
                for e in t.agent_evidence:
                    lines.append(f"    - {e}")
            lines += [
                "",
                "**Q: Which of these does this instrument behave like for risk purposes?**",
                "",
                "`EQUITY` / `BOND` / `CASH` / `COMMODITY` / `REAL_ESTATE` / `FUND` / "
                "`DERIVATIVE` / `FX` / `CRYPTO`",
                "",
                "->  ",
                "",
                "**Q: Is the market value a linear exposure?** (No for options, futures "
                "on notional, and anything where a 1% move in the underlying does not "
                "produce a 1% move in the position.)",
                "",
                "->  ",
                "",
            ]

    # --- Section 2: ambiguous words ---------------------------------------
    lines += [
        "---",
        "",
        "## 2. Words this system refuses to resolve",
        "",
        "These are rejected rather than interpreted, because each denotes several "
        "different estimators. The question is not *what should the system assume* — "
        "it assumes nothing. The question is **what does your desk mean when it writes "
        "this in a mandate**, so the qualified form can be used instead.",
        "",
    ]
    for word, why in sorted(AMBIGUOUS.items()):
        lines += [
            f"### `{word}`",
            "",
            f"*{why}*",
            "",
            "**Q: When a mandate on this desk says this word, which specific estimator "
            "is meant?**",
            "",
            "->  ",
            "",
        ]

    # --- Section 3: existing EXACT entries worth challenging ---------------
    high = [r for r in ranks if r.priority == "HIGH"][:max_entries]
    if high:
        lines += [
            "---",
            "",
            "## 3. Existing mappings the pipeline trusts completely",
            "",
            "These are flagged `EXACT`, which means the pipeline applies them with no "
            "further checking. Listed in order of how much of your book rides on each. "
            "A wrong entry here is invisible downstream.",
            "",
            "The **CFI** column cites the ISO 10962 category the primitive is anchored "
            "to (E=equities, D=debt, C=funds, O/F/S=derivatives, I=spot). A `~` marks "
            "an approximate anchor — the primitive spans several CFI categories, so "
            "that row needs closer attention. This anchor is a starting point a "
            "reviewer can check against the standard; it is *not* a substitute for "
            "confirming what the term means on this desk.",
            "",
            "| # | term | maps to | CFI | share of book | positions |",
            "|---|---|---|---|---:|---:|",
        ]
        total = sum(r.market_value_at_stake for r in ranks) or 1.0
        for i, r in enumerate(high, 1):
            anchor = PhiFin.cfi_for(r.primitive)
            cfi = "—"
            if anchor is not None:
                cfi = (anchor.letter or "none") + ("" if anchor.clean else " ~")
            lines.append(
                f"| {i} | `{r.surface}` | `{r.primitive}` | {cfi} | "
                f"{r.market_value_at_stake / total:.1%} | {r.portfolios_touched} |"
            )
        lines += [
            "",
            "**Q: Are any of these wrong for this desk?** List the ones to change:",
            "",
            "->  ",
            "",
        ]

    # --- Section 4: conventions -------------------------------------------
    lines += [
        "---",
        "",
        "## 4. Conventions the pipeline requires and will not default",
        "",
        "Each of these is a required argument with no default, because a default "
        "would be a silent assumption. They need one answer per desk, not per "
        "portfolio.",
        "",
        "| convention | why it cannot be defaulted | your answer |",
        "|---|---|---|",
        "| return convention | arithmetic and log returns give different covariance "
        "matrices; both look valid | -> |",
        "| periodicity | determines every annualization factor; wrong choice inflates "
        "Sharpe by sqrt(P) | -> |",
        "| risk-free rate + its periodicity | an annual rf against daily returns shifts "
        "the Sharpe numerator by ~80bp/day | -> |",
        "| trading days per year | 252 vs 260 changes annualized vol by ~1.6% | -> |",
        "| EWMA lambda | 0.94 daily, 0.97 monthly are conventions, not laws | -> |",
        "| VaR/CVaR confidence and horizon | undefined without both | -> |",
        "| turnover convention | one-way vs two-way differ by exactly 2x | -> |",
        "| covariance denominator | n vs n-1; vendors disagree | -> |",
        "",
        "---",
        "",
        "## 5. Sign-off",
        "",
        "```",
        "Reviewer name:      ",
        "Role / desk:        ",
        "Date:               ",
        "```",
        "",
        "Answers recorded here go into `phi_signoff.json` via "
        "`fin_translate.py audit --signoff <file>`, which stamps each entry with who "
        "confirmed it. Entries without a sign-off remain in the trusted base as "
        "*unverified assumptions* and are reported as such.",
        "",
    ]
    return "\n".join(lines)


# ===========================================================================
# 4. SIGN OFF -- provenance for the trusted base
# ===========================================================================


@dataclass
class SignOff:
    """Who confirmed a phi entry, when, and in what words."""

    surface: str
    primitive: str
    reviewer: str
    reviewed_on: str
    desk: str = ""
    verbatim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "primitive": self.primitive,
            "reviewer": self.reviewer,
            "reviewed_on": self.reviewed_on,
            "desk": self.desk,
            "verbatim": self.verbatim,
        }


SIGNOFF_PATH = Path("phi_signoff.json")


def load_signoffs(path: Path = SIGNOFF_PATH) -> dict[str, SignOff]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {
        k: SignOff(**v) for k, v in raw.get("signoffs", {}).items()
    }


def save_signoffs(signoffs: dict[str, SignOff], path: Path = SIGNOFF_PATH) -> None:
    path.write_text(
        json.dumps(
            {"signoffs": {k: v.to_dict() for k, v in signoffs.items()}},
            indent=2,
            sort_keys=True,
        )
    )


def coverage_report(signoffs: Optional[dict[str, SignOff]] = None) -> dict[str, Any]:
    """
    How much of the trusted base has actually been confirmed by a human.

    This is the number that should appear next to any claim about the system's
    reliability. "1,135 tests pass" says nothing about whether the phi entries mean
    what they claim; this does.
    """
    signoffs = signoffs if signoffs is not None else load_signoffs()
    exact = {
        s: e
        for s, e in {**PhiFin.ASSET_MAP, **PhiFin.STAT_MAP}.items()
        if e.confidence == MappingConfidence.EXACT
    }
    signed = [s for s in exact if s in signoffs]
    return {
        "exact_entries": len(exact),
        "signed_off": len(signed),
        "unsigned": len(exact) - len(signed),
        "fraction_signed": len(signed) / len(exact) if exact else 0.0,
        "function_words": PhiFin.function_words_sorted(),
        "function_word_count": len(PhiFin.FUNCTION_WORDS),
        "reviewers": sorted({v.reviewer for v in signoffs.values()}),
        "unsigned_entries": sorted(set(exact) - set(signed)),
        "estimators_total": len(REGISTRY),
        "estimator_note": (
            "Estimator formulas are verified against closed-form results in the test "
            "suite, which is independent evidence. Sign-off here covers phi VOCABULARY "
            "-- whether a word on this desk denotes the estimator it is mapped to -- "
            "which no test can establish."
        ),
    }
