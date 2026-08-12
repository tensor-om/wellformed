#!/usr/bin/env python3
"""
Regression replay for the finance pipeline.

Lock the current behaviour of a fixed corpus and re-run it on every change; if any
case stops verifying, the change is a regression. Nearly free, because
`Program.canonical_form()` is already deterministic and hashed.

What the baseline locks
-----------------------
For each portfolio in the corpus:

  * the **admission verdict** (admitted / degraded / rejected)
  * the **blueprint content hash** -- extraction changed if this moves
  * the **program content hash** -- translation changed if this moves
  * the **per-gate pass/fail vector** -- verification changed if this moves
  * the **tensor schema hash** -- the training-corpus contract

That set is chosen so a diff localizes the regression. A moved blueprint hash with
a stable program hash means the extractor changed and the translator absorbed it;
a stable blueprint hash with a moved program hash means the translator changed. The
two failures need different fixes, so the harness distinguishes them rather than
reporting "something differs".

Why hashes rather than stored outputs
-------------------------------------
A stored expected-output file invites the failure where someone regenerates it to
make a red test green, which silently blesses the regression. Hashes make that
require an explicit `--bless`, and the diff shows exactly which portfolios moved.

    python3 benchmarks/fin_replay.py generate     # build the corpus
    python3 benchmarks/fin_replay.py bless        # write the baseline (deliberate)
    python3 benchmarks/fin_replay.py replay       # check against it (CI)

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fin.checker import check  # noqa: E402
from fin.extractors import (  # noqa: E402
    from_holdings_csv,
    from_mandate_text,
    from_returns_panel,
)
from fin.ir import Periodicity, PortfolioBlueprint, ReturnConvention  # noqa: E402
from fin.phi_fin import PhiFin, assert_phi_intact  # noqa: E402
from fin.tensor import export, schema_hash  # noqa: E402
from fin.translator import TranslationError, translate  # noqa: E402
from fin.verifier import verify  # noqa: E402

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "fin_corpus"
BASELINE = HERE / "fin_replay_baseline.json"


# ===========================================================================
# Deterministic corpus generation
# ===========================================================================
#
# No RNG anywhere. A corpus that shifts between runs cannot serve as a baseline,
# and a seeded RNG still shifts across Python versions if the algorithm changes.
# Everything below is closed-form in its index.


def _lcg(seed: int, n: int) -> list[float]:
    """Uniform(-0.5, 0.5) from a linear congruential generator. Fully reproducible."""
    out, s = [], seed
    for _ in range(n):
        s = (1103515245 * s + 12345) % (2**31)
        out.append(s / (2**31) - 0.5)
    return out


def _returns(seed: int, n: int, beta: float, vol: float) -> list[float]:
    """A market factor plus idiosyncratic noise, closed-form in t."""
    noise = _lcg(seed, n)
    return [
        beta * (0.010 * math.sin(t * 0.11) + 0.004 * math.cos(t * 0.037)) + vol * noise[t] * 2
        for t in range(n)
    ]


SECTORS = ["Technology", "Healthcare", "Energy", "Financials", "Government"]
CLASSES = ["common stock", "common stock", "common stock", "common stock", "treasury"]

MANDATES = [
    "",
    "Long only.",
    "Long only and fully invested.",
    "Fully invested. Keep Technology under 40%.",
    "Long only and fully invested. Keep Technology under 30%. Minimize portfolio variance.",
    "Long only and fully invested. At least 10% in Government.",
    "Market neutral.",
    "Long only and fully invested. Maximum position of 20%.",  # infeasible at n<5
    "Long only. The portfolio should be diversified.",
    "Long only and fully invested. Keep Utilities under 10%.",  # group not in book
    "Minimize risk.",  # ambiguous -- must be rejected
    "Long only and fully invested. Minimize portfolio variance. Keep Energy under 15%.",
]


@dataclass
class Case:
    name: str
    holdings_csv: str
    mandate: str
    with_risk: bool
    convention: ReturnConvention
    periodicity: Periodicity
    n_obs: int
    risk_aversion: Optional[float] = None


def generate_corpus() -> list[Case]:
    """
    Build a corpus spanning the pipeline's decision surface, not merely its happy
    path. Roughly a third of these are expected to be rejected or to fail a gate;
    a corpus of only-passing cases would lock in nothing about the refusals, which
    are the part that carries the guarantee.
    """
    cases: list[Case] = []

    for n_assets in (2, 3, 5, 8):
        rows = ["symbol,quantity,price,asset_class,sector"]
        for i in range(n_assets):
            rows.append(
                f"A{i},{100 + 10 * i},{50 + 7 * i}.00,{CLASSES[i % 5]},{SECTORS[i % 5]}"
            )
        csv = "\n".join(rows) + "\n"

        for m_idx, mandate in enumerate(MANDATES):
            for with_risk in (True, False):
                cases.append(
                    Case(
                        name=f"n{n_assets}_m{m_idx:02d}_{'risk' if with_risk else 'norisk'}",
                        holdings_csv=csv,
                        mandate=mandate,
                        with_risk=with_risk,
                        convention=ReturnConvention.ARITHMETIC,
                        periodicity=Periodicity.DAILY,
                        n_obs=250,
                    )
                )

    # Convention-failure cases: these must stay rejected.
    base = "symbol,quantity,price,asset_class,sector\nA0,100,50.00,common stock,Technology\nA1,100,60.00,treasury,Government\n"
    for label, conv, per in [
        ("unknown_convention", ReturnConvention.UNKNOWN, Periodicity.DAILY),
        ("unknown_periodicity", ReturnConvention.ARITHMETIC, Periodicity.UNKNOWN),
        ("both_unknown", ReturnConvention.UNKNOWN, Periodicity.UNKNOWN),
        ("log_returns", ReturnConvention.LOG, Periodicity.MONTHLY),
    ]:
        cases.append(
            Case(
                name=f"conv_{label}",
                holdings_csv=base,
                mandate="Long only and fully invested.",
                with_risk=True,
                convention=conv,
                periodicity=per,
                n_obs=200,
            )
        )

    # Unmapped vocabulary: must stay rejected.
    cases.append(
        Case(
            name="unmapped_vocabulary",
            holdings_csv="symbol,quantity,price,asset_class\nX,100,98.50,Sr Secured Nts\n",
            mandate="Long only.",
            with_risk=False,
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
            n_obs=0,
        )
    )

    # Risk-aversion variants: the objective and hash must differ per lambda.
    #
    # The `None` case is the important one and was missing from the first version of
    # this corpus. Without it, a change that silently defaults lambda to 1.0 --
    # asserting an unexamined risk preference, which is precisely the defect the
    # fallback exists to prevent -- passed replay clean. The omission was found by
    # deliberately injecting that regression and watching the harness stay green.
    # A baseline never tested against a real regression is decoration.
    for lam in (None, 1.0, 3.0, 10.0):
        cases.append(
            Case(
                name=f"mean_variance_lambda_{'none' if lam is None else format(lam, 'g')}",
                holdings_csv=base,
                mandate="Long only and fully invested. Mean-variance.",
                with_risk=True,
                convention=ReturnConvention.ARITHMETIC,
                periodicity=Periodicity.DAILY,
                n_obs=200,
                risk_aversion=lam,
            )
        )

    # Small-sample cases: n < p makes Sigma singular, which must be reported not hidden.
    cases.append(
        Case(
            name="singular_covariance_n_lt_p",
            holdings_csv="\n".join(
                ["symbol,quantity,price,asset_class,sector"]
                + [f"A{i},100,50.00,{CLASSES[i % 5]},{SECTORS[i % 5]}" for i in range(8)]
            )
            + "\n",
            mandate="Long only and fully invested.",
            with_risk=True,
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
            n_obs=5,
        )
    )
    return cases


def _build(case: Case) -> PortfolioBlueprint:
    bp = from_holdings_csv(case.holdings_csv, name=case.name)
    if case.mandate:
        bp = from_mandate_text(bp, case.mandate)
    if case.with_risk and case.n_obs > 0:
        panel = {
            s: _returns(seed=1000 + 37 * i, n=case.n_obs, beta=0.6 + 0.1 * i, vol=0.008 + 0.002 * i)
            for i, s in enumerate(bp.symbols)
        }
        bp = from_returns_panel(
            bp, panel, convention=case.convention, periodicity=case.periodicity
        )
    return bp


# ===========================================================================
# Running one case
# ===========================================================================


@dataclass
class Record:
    """The locked facts for one portfolio. Deliberately small and diffable."""

    name: str
    verdict: str
    blueprint_hash: str
    program_hash: Optional[str] = None
    gates: dict[str, bool] = field(default_factory=dict)
    verified: Optional[bool] = None
    tensor_schema: Optional[str] = None
    n_constraints: Optional[int] = None
    objective: Optional[str] = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "verdict": self.verdict,
            "blueprint_hash": self.blueprint_hash,
            "program_hash": self.program_hash,
            "gates": self.gates,
            "verified": self.verified,
            "tensor_schema": self.tensor_schema,
            "n_constraints": self.n_constraints,
            "objective": self.objective,
            "error": self.error,
        }


def run_case(case: Case) -> Record:
    bp = _build(case)
    res = check(bp)
    rec = Record(name=case.name, verdict=res.verdict.value, blueprint_hash=bp.content_hash())
    if not res.ok:
        return rec

    try:
        prog, _ = translate(bp, risk_aversion=case.risk_aversion)
    except TranslationError as e:
        rec.error = str(e)[:200]
        return rec

    cert = verify(prog, bp)
    rec.program_hash = prog.content_hash()
    rec.gates = {g.code: g.passed for g in cert.gates}
    rec.verified = cert.verified
    rec.n_constraints = len(prog.constraints)
    rec.objective = prog.objective.label if prog.objective else None

    if cert.verified:
        rec.tensor_schema = export(prog, cert, bp, include_dense=False).schema_hash
    return rec


def run_all() -> list[Record]:
    """
    Run every corpus case, asserting that phi is unchanged on both sides.

    The check brackets the run rather than trusting it. Phi is the trusted base:
    if anything in the pipeline mutated it mid-corpus, every case after that point
    was measured against a different table than the cases before it, and the
    baseline would silently encode a mixture of two tables. That is worse than a
    crash, because the numbers would still look plausible.
    """
    before = PhiFin.fingerprint()
    records = [run_case(c) for c in generate_corpus()]
    assert_phi_intact(before)
    return records


# ===========================================================================
# Baseline comparison
# ===========================================================================


def _classify(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """
    Localize a difference to the stage that caused it.

    The ordering matters: an extraction change explains everything downstream, so
    reporting "program hash moved" for a case whose blueprint also moved would send
    the reader to the wrong module.
    """
    diffs: list[str] = []
    if old["blueprint_hash"] != new["blueprint_hash"]:
        diffs.append(
            f"EXTRACTION changed: blueprint {old['blueprint_hash']} -> {new['blueprint_hash']}"
        )
        return diffs  # everything downstream is explained by this
    if old["verdict"] != new["verdict"]:
        diffs.append(f"ADMISSION changed: {old['verdict']} -> {new['verdict']}")
    if old["program_hash"] != new["program_hash"]:
        diffs.append(
            f"TRANSLATION changed: program {old['program_hash']} -> {new['program_hash']}"
        )
    if old["objective"] != new["objective"]:
        diffs.append(f"OBJECTIVE changed: {old['objective']} -> {new['objective']}")
    if old["n_constraints"] != new["n_constraints"]:
        diffs.append(
            f"CONSTRAINTS changed: {old['n_constraints']} -> {new['n_constraints']}"
        )
    old_gates, new_gates = old.get("gates") or {}, new.get("gates") or {}
    for code in sorted(set(old_gates) | set(new_gates)):
        o, n = old_gates.get(code), new_gates.get(code)
        if o != n:
            diffs.append(f"GATE {code}: {o} -> {n}")
    if old["verified"] != new["verified"]:
        diffs.append(f"VERIFIED changed: {old['verified']} -> {new['verified']}")
    if old["tensor_schema"] != new["tensor_schema"]:
        diffs.append(
            f"TENSOR SCHEMA changed: {old['tensor_schema']} -> {new['tensor_schema']} "
            f"-- existing training records are no longer compatible"
        )
    return diffs


def compare(baseline: dict[str, Any], current: list[Record]) -> tuple[int, list[str]]:
    old_by_name = {r["name"]: r for r in baseline["records"]}
    new_by_name = {r.name: r.to_dict() for r in current}
    problems: list[str] = []

    missing = set(old_by_name) - set(new_by_name)
    added = set(new_by_name) - set(old_by_name)
    if missing:
        problems.append(f"{len(missing)} case(s) disappeared from the corpus: {sorted(missing)[:5]}")
    if added:
        problems.append(f"{len(added)} new case(s) not in the baseline: {sorted(added)[:5]}")

    changed = 0
    for name in sorted(set(old_by_name) & set(new_by_name)):
        diffs = _classify(old_by_name[name], new_by_name[name])
        if diffs:
            changed += 1
            problems.append(f"[{name}]")
            problems.extend(f"    {d}" for d in diffs)
    return changed, problems


# ===========================================================================
# Commands
# ===========================================================================


def cmd_generate(args: argparse.Namespace) -> int:
    cases = generate_corpus()
    CORPUS.mkdir(exist_ok=True)
    for c in cases:
        (CORPUS / f"{c.name}.csv").write_text(c.holdings_csv)
    (CORPUS / "_manifest.json").write_text(
        json.dumps(
            [
                {
                    "name": c.name,
                    "mandate": c.mandate,
                    "with_risk": c.with_risk,
                    "convention": c.convention.value,
                    "periodicity": c.periodicity.value,
                    "n_obs": c.n_obs,
                    "risk_aversion": c.risk_aversion,
                }
                for c in cases
            ],
            indent=2,
        )
    )
    print(f"generated {len(cases)} cases in {CORPUS}")
    return 0


def cmd_bless(args: argparse.Namespace) -> int:
    records = run_all()
    payload = {
        "schema_hash": schema_hash(),
        "phi_fingerprint": PhiFin.fingerprint(),
        "n_cases": len(records),
        "records": [r.to_dict() for r in records],
    }
    BASELINE.write_text(json.dumps(payload, indent=2, sort_keys=True))
    _summarize(records)
    print(f"\nbaseline written to {BASELINE}")
    print("This is a deliberate act: every future change is now measured against it.")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    if not BASELINE.exists():
        print(f"no baseline at {BASELINE}; run `bless` first", file=sys.stderr)
        return 2
    baseline = json.loads(BASELINE.read_text())
    records = run_all()
    changed, problems = compare(baseline, records)

    # A phi change is reported separately and first. It explains every downstream
    # diff, so surfacing it alongside per-case differences would bury the cause
    # under its own symptoms.
    old_phi = baseline.get("phi_fingerprint")
    new_phi = PhiFin.fingerprint()
    if old_phi and old_phi != new_phi:
        problems.insert(
            0,
            f"PHI TABLE CHANGED: {old_phi} -> {new_phi}. This is the trusted base; "
            f"every case difference below follows from it. If the change was a "
            f"deliberate audit outcome, re-bless. If not, revert it.",
        )

    _summarize(records)
    print()
    if not problems:
        print(f"REPLAY PASS -- {len(records)}/{len(records)} cases match the baseline")
        return 0

    print(f"REPLAY FAIL -- {changed} case(s) differ from the baseline")
    print("=" * 72)
    for p in problems:
        print(p)
    print("=" * 72)
    print(
        "If these changes are intended, re-run with `bless`. Do not bless without "
        "reading the diff: the point of the baseline is that regressions are loud."
    )
    return 1


def _summarize(records: list[Record]) -> None:
    verdicts: dict[str, int] = {}
    for r in records:
        verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1
    verified = sum(1 for r in records if r.verified)
    translated = sum(1 for r in records if r.program_hash)
    gate_fails: dict[str, int] = {}
    for r in records:
        for code, passed in r.gates.items():
            if not passed:
                gate_fails[code] = gate_fails.get(code, 0) + 1

    print(f"corpus           : {len(records)} cases")
    for v, n in sorted(verdicts.items()):
        print(f"  {v:<14} {n}")
    print(f"translated       : {translated}")
    print(f"verified         : {verified}")
    if gate_fails:
        print("gate failures    :")
        for code, n in sorted(gate_fails.items(), key=lambda kv: -kv[1]):
            print(f"  {code:<12} {n}")


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="fin_replay", description="Regression replay for the finance pipeline"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="write the corpus to disk").set_defaults(func=cmd_generate)
    sub.add_parser("bless", help="lock the current behaviour as the baseline").set_defaults(
        func=cmd_bless
    )
    sub.add_parser("replay", help="check current behaviour against the baseline").set_defaults(
        func=cmd_replay
    )
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
