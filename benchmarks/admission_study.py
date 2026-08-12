#!/usr/bin/env python3
"""Admission study: what this pipeline accepts, degrades, and refuses, and why.

The replay baseline locks per-case facts and the research validation asserts a
required outcome per case. Neither answers the question a reviewer actually asks
first -- *across everything this system has been pointed at, how often does it
admit, and what does it refuse on?* This study answers that by running one
population through `fin.pipeline.run` and counting.

It is a description of the decision surface, not a claim of quality. An admission
rate is not an accuracy: a pipeline that admitted everything would score 100% here
and be worthless. The refusal codes are the substance, and they are reported by
frequency so the ones that dominate are visible rather than averaged away.

Three populations, all deterministic and already in the repository:

    research_validation   the 17 decision-surface cases, including the supplied
                          risk-model door where HORIZON and MEASURE are reachable
    replay_corpus         the 106 cases the regression baseline locks
    example_book          `examples/meridian_book.csv`, the deliberately messy
                          real-shaped book (currency symbols, a short, mixed
                          vocabulary), with and without its price history

The phi sign-off figure at the end is read from the real sign-off store via
`fin.audit.coverage_report()`. It is not computed, estimated, or defaulted here:
if no practitioner has signed an entry, this study says 0%, because the number
that matters about a vocabulary table is how much of it a human has confirmed.

No timestamps, no RNG, no network. Re-running rewrites byte-identical artifacts.

    python3 benchmarks/admission_study.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import benchmarks.fin_replay as replay  # noqa: E402
from benchmarks.research_validation import ExpectedOutcome, run_pipeline, study_cases  # noqa: E402
from fin.audit import SIGNOFF_PATH, coverage_report, load_signoffs  # noqa: E402
from fin.algebra import Measure  # noqa: E402
from fin.extractors import from_holdings_csv  # noqa: E402
from fin.ir import Periodicity, ReturnConvention  # noqa: E402
from fin.pipeline import PipelineResult, run  # noqa: E402

JSON_REPORT = Path(__file__).resolve().parent / "admission_study_report.json"
MD_REPORT = Path(__file__).resolve().parent / "admission_study_report.md"

EXAMPLE_BOOK = _ROOT / "examples" / "meridian_book.csv"
EXAMPLE_PRICES = _ROOT / "examples" / "meridian_prices.json"
EXAMPLE_VENDOR = _ROOT / "examples" / "meridian_vendor.json"
EXAMPLE_MANDATE = "Long only and fully invested. Minimize portfolio variance."


@dataclass(frozen=True)
class Observation:
    """One portfolio's trip through the pipeline, reduced to what can be counted."""

    name: str
    population: str
    verdict: str
    outcome: str
    hazards: tuple[str, ...]
    blocking_hazards: tuple[str, ...]
    failed_gates: tuple[str, ...]
    error: str = ""
    contract_sourced: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "population": self.population,
            "verdict": self.verdict,
            "outcome": self.outcome,
            "hazards": list(self.hazards),
            "blocking_hazards": list(self.blocking_hazards),
            "failed_gates": list(self.failed_gates),
            "contract_sourced": self.contract_sourced,
        }
        if self.error:
            out["error"] = self.error
        return out


def _observe(
    name: str,
    population: str,
    result: PipelineResult,
    *,
    contract_sourced: bool = False,
) -> Observation:
    cert = result.certificate
    if result.error:
        outcome = "no_program"
    elif cert is not None:
        outcome = "verified" if cert.verified else "failed_gate"
    elif not result.check.ok:
        outcome = "refused_admission"
    else:
        # Admitted or degraded, but no program came out: the mandate was
        # representable enough to pass the gate and not enough to lower.
        outcome = "no_program"
    return Observation(
        name=name,
        population=population,
        verdict=result.check.verdict.value,
        outcome=outcome,
        hazards=tuple(sorted(h.code for h in result.blueprint.hazards)),
        blocking_hazards=tuple(sorted(h.code for h in result.blueprint.hazards if h.blocking)),
        failed_gates=tuple(sorted(g.code for g in cert.failures())) if cert else (),
        error=result.error,
        contract_sourced=contract_sourced,
    )


# ---------------------------------------------------------------------------
# The three populations
# ---------------------------------------------------------------------------


def _research_observations() -> Iterator[Observation]:
    for case in study_cases():
        result = run_pipeline(case)
        yield _observe(
            case.name,
            "research_validation",
            result,
            contract_sourced=(
                case.expected == ExpectedOutcome.FAILED_GATE
                and result.certificate is not None
                and not result.certificate.verified
            ),
        )


def _replay_observations() -> Iterator[Observation]:
    """
    The regression corpus, driven through the public pipeline rather than through
    the replay harness's own staging, so the study measures the entry point users
    call. The panel construction mirrors `fin_translate.py corpus`.
    """
    for case in replay.generate_corpus():
        returns: Optional[dict[str, list[float]]] = None
        if case.with_risk and case.n_obs > 0:
            symbols = from_holdings_csv(case.holdings_csv, name=case.name).symbols
            returns = {
                symbol: replay._returns(
                    seed=1000 + 37 * i,
                    n=case.n_obs,
                    beta=0.6 + 0.1 * i,
                    vol=0.008 + 0.002 * i,
                )
                for i, symbol in enumerate(symbols)
            }
        kwargs: dict[str, Any] = {
            "holdings_csv": case.holdings_csv,
            "mandate": case.mandate or None,
            "returns": returns,
            "name": case.name,
            "use_agent": False,
            "risk_aversion": case.risk_aversion,
        }
        if returns is not None:
            kwargs["convention"] = case.convention
            kwargs["periodicity"] = case.periodicity
        result = run(**kwargs)
        yield _observe(case.name, "replay_corpus", result)


def _example_observations() -> Iterator[Observation]:
    """The messy real-shaped book, with and without its deterministic price history."""
    if not EXAMPLE_BOOK.exists():
        return
    book = EXAMPLE_BOOK.read_text()
    yield _observe(
        "meridian_book_no_history",
        "example_book",
        run(holdings_csv=book, mandate=EXAMPLE_MANDATE, name="meridian_no_history"),
    )
    if EXAMPLE_PRICES.exists():
        yield _observe(
            "meridian_book_with_prices",
            "example_book",
            run(
                holdings_csv=book,
                mandate=EXAMPLE_MANDATE,
                returns=json.loads(EXAMPLE_PRICES.read_text()),
                convention=ReturnConvention.ARITHMETIC,
                periodicity=Periodicity.DAILY,
                are_prices=True,
                name="meridian_with_prices",
            ),
        )
    if EXAMPLE_VENDOR.exists():
        vendor = EXAMPLE_VENDOR.read_text()
        yield _observe(
            "meridian_book_with_vendor_minvar",
            "example_book",
            run(
                holdings_csv=book,
                mandate=EXAMPLE_MANDATE,
                risk_model=vendor,
                convention=ReturnConvention.ARITHMETIC,
                periodicity=Periodicity.DAILY,
                measure=Measure.PHYSICAL,
                source="synthetic_demo",
                name="meridian_vendor_minvar",
            ),
        )
        yield _observe(
            "meridian_book_with_vendor_meanvar",
            "example_book",
            run(
                holdings_csv=book,
                mandate="Long only and fully invested. Mean variance.",
                risk_model=vendor,
                convention=ReturnConvention.ARITHMETIC,
                periodicity=Periodicity.DAILY,
                measure=Measure.PHYSICAL,
                source="synthetic_demo",
                risk_aversion=2.5,
                name="meridian_vendor_meanvar",
            ),
        )
        yield _observe(
            "meridian_book_with_vendor_horizon_fail",
            "example_book",
            run(
                holdings_csv=book,
                mandate="Long only and fully invested. Mean variance.",
                risk_model=vendor,
                convention=ReturnConvention.ARITHMETIC,
                periodicity=Periodicity.DAILY,
                measure=Measure.PHYSICAL,
                mu_periodicity=Periodicity.MONTHLY,
                source="synthetic_demo",
                risk_aversion=2.5,
                name="meridian_vendor_horizon_fail",
            ),
        )


def observations() -> list[Observation]:
    return [
        *_research_observations(),
        *_replay_observations(),
        *_example_observations(),
    ]


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------


def _tally(values: Iterator[str] | list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _ranked(counts: dict[str, int]) -> list[dict[str, Any]]:
    """Frequency order, ties broken by code so the artifact is byte-stable."""
    return [
        {"code": code, "count": count}
        for code, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def signoff_block() -> dict[str, Any]:
    """
    The real practitioner sign-off figure, read from the store at the repo root.

    Resolved against the repository rather than the process's working directory so
    the artifact does not change meaning depending on where it was run from, and
    the store's absence is reported as absence -- never as a passing default.
    """
    store = _ROOT / SIGNOFF_PATH
    report = coverage_report(load_signoffs(store))
    return {
        "store": SIGNOFF_PATH.name,
        "store_present": store.exists(),
        "exact_entries": report["exact_entries"],
        "signed_off": report["signed_off"],
        "unsigned": report["unsigned"],
        "fraction_signed": report["fraction_signed"],
        "reviewers": report["reviewers"],
        "note": (
            "Sign-off covers phi VOCABULARY -- whether a word on a desk denotes the "
            "primitive it is mapped to. No test in this repository can establish it, "
            "and this study does not attempt to: the figure is whatever the sign-off "
            "store holds."
        ),
    }


def summary(obs: list[Observation]) -> dict[str, Any]:
    populations = sorted({o.population for o in obs})
    hazards = _tally([code for o in obs for code in o.hazards])
    blocking = _tally([code for o in obs for code in o.blocking_hazards])
    gates = _tally([code for o in obs for code in o.failed_gates])
    replay_cases = list(replay.generate_corpus())
    return {
        "study": "admission",
        "n_cases": len(obs),
        "replay_corpus_meta": {
            "n_cases": len(replay_cases),
            "distinct_holdings_templates": len({c.holdings_csv for c in replay_cases}),
        },
        "contract_sourced_gate_failures": sum(
            1 for o in obs if o.contract_sourced and o.failed_gates
        ),
        "populations": {
            population: {
                "n_cases": sum(o.population == population for o in obs),
                "verdicts": _tally([o.verdict for o in obs if o.population == population]),
                "outcomes": _tally([o.outcome for o in obs if o.population == population]),
            }
            for population in populations
        },
        "verdicts": _tally([o.verdict for o in obs]),
        "outcomes": _tally([o.outcome for o in obs]),
        "top_hazards": _ranked(hazards),
        "top_blocking_hazards": _ranked(blocking),
        "top_failed_gates": _ranked(gates),
        "phi_signoff": signoff_block(),
        "cases": [o.to_dict() for o in obs],
        "reproduce": "python3 benchmarks/admission_study.py",
        "note": (
            "An admission rate is a description of the decision surface, not a "
            "measure of quality. Refusals are the load-bearing half of the number."
        ),
    }


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def _rows(ranked: list[dict[str, Any]], limit: int = 8) -> str:
    if not ranked:
        return "| _none_ | 0 |\n"
    return "".join(f"| `{r['code']}` | {r['count']} |\n" for r in ranked[:limit])


def markdown(payload: dict[str, Any]) -> str:
    verdicts = payload["verdicts"]
    outcomes = payload["outcomes"]
    phi = payload["phi_signoff"]
    n = payload["n_cases"]

    lines = [
        "# Admission study",
        "",
        f"`{payload['reproduce']}` -- {n} deterministic cases through `fin.pipeline.run`.",
        "No timestamps, no RNG, no network: re-running rewrites this file byte-identically.",
        "",
        "An admission rate describes the decision surface; it is not an accuracy. A",
        "pipeline that admitted everything would report 100% here and be worthless, so",
        "the refusal codes below are the substance.",
        "",
        "## Admission verdicts",
        "",
        "| Verdict | Cases | Share |",
        "|---|---:|---:|",
    ]
    for verdict in ("admitted", "degraded", "rejected"):
        count = verdicts.get(verdict, 0)
        lines.append(f"| {verdict} | {count} | {count / n:.1%} |")

    lines += [
        "",
        "## Certificate outcomes",
        "",
        "| Outcome | Cases | Share |",
        "|---|---:|---:|",
    ]
    for outcome in ("verified", "failed_gate", "no_program", "refused_admission"):
        count = outcomes.get(outcome, 0)
        lines.append(f"| {outcome} | {count} | {count / n:.1%} |")

    lines += [
        "",
        "## By population",
        "",
        "| Population | Cases | Admitted | Degraded | Rejected | Verified |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, block in payload["populations"].items():
        v, o = block["verdicts"], block["outcomes"]
        lines.append(
            f"| `{name}` | {block['n_cases']} | {v.get('admitted', 0)} | "
            f"{v.get('degraded', 0)} | {v.get('rejected', 0)} | {o.get('verified', 0)} |"
        )

    lines += [
        "",
        "## Top blocking hazard codes",
        "",
        "Refusals at the trusted boundary: the input never reached a program.",
        "",
        "| Code | Cases |",
        "|---|---:|",
        _rows(payload["top_blocking_hazards"]).rstrip("\n"),
        "",
        "## Top failed gate codes",
        "",
        "Programs that were admitted, emitted, and then refused certification.",
        "",
        "| Code | Cases |",
        "|---|---:|",
        _rows(payload["top_failed_gates"]).rstrip("\n"),
        "",
        "## Practitioner sign-off on the trusted base",
        "",
        f"- store `{phi['store']}` present: **{str(phi['store_present']).lower()}**",
        f"- EXACT phi entries: **{phi['exact_entries']}**",
        f"- signed off by a practitioner: **{phi['signed_off']}** "
        f"(**{phi['fraction_signed']:.1%}**)",
        f"- reviewers: {phi['reviewers'] or 'none'}",
        "",
        phi["note"],
        "",
        "This figure is read from the sign-off store by `fin.audit.coverage_report()`",
        "and reproduced by `fin_translate.py audit --signoff-status`. Nothing in this",
        "study can raise it; only a practitioner reading the table can.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    payload = summary(observations())
    JSON_REPORT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    MD_REPORT.write_text(markdown(payload))

    verdicts = payload["verdicts"]
    print(f"admission study: {payload['n_cases']} cases")
    for verdict in ("admitted", "degraded", "rejected"):
        print(f"  {verdict:<10} {verdicts.get(verdict, 0)}")
    top = payload["top_blocking_hazards"][:3]
    if top:
        print("  top refusals: " + ", ".join(f"{r['code']}x{r['count']}" for r in top))
    phi = payload["phi_signoff"]
    print(f"  phi sign-off: {phi['signed_off']}/{phi['exact_entries']} "
          f"({phi['fraction_signed']:.1%}) EXACT entries confirmed by a practitioner")
    print(f"wrote {JSON_REPORT.relative_to(_ROOT)} and {MD_REPORT.relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
