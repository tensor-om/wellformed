#!/usr/bin/env python3
"""
CLI for the Wellformed pipeline.

    python3 fin_translate.py demo                        # three worked examples
    python3 fin_translate.py translate holdings.csv --mandate "long only, tech under 30%" --solve
    python3 fin_translate.py translate holdings.csv --risk-model vendor.json \
        --convention arithmetic --periodicity daily --measure P    # a Sigma we did not estimate
    python3 fin_translate.py profile holdings.csv --returns r.json --convention arithmetic --periodicity daily
    python3 fin_translate.py stats ["term"]              # the estimator library
    python3 fin_translate.py audit --portfolios ./books --harvest
    python3 fin_translate.py schema                      # the tensor schema

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fin.algebra import Measure  # noqa: E402
from fin.demo import run_demo  # noqa: E402
from fin.ir import Periodicity, ReturnConvention  # noqa: E402
from fin.phi_fin import CFI_ANCHOR, PhiFin  # noqa: E402
from fin.pipeline import run, to_json  # noqa: E402
from fin.tensor import SCHEMA, SCHEMA_VERSION, schema_hash  # noqa: E402


def cmd_demo(args: argparse.Namespace) -> int:
    run_demo()
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    try:
        text = Path(args.holdings).read_text()
    except OSError as e:
        print(f"holdings file could not be read: {e}", file=sys.stderr)
        return 2
    returns = None
    conv = ReturnConvention(args.convention)
    per = Periodicity(args.periodicity)
    if args.returns:
        try:
            returns = json.loads(Path(args.returns).read_text())
        except OSError as e:
            print(f"--returns file could not be read: {e}", file=sys.stderr)
            return 2

    risk_model = None
    measure = None
    mu_measure = None
    mu_per = None
    if args.risk_model:
        if args.measure is None:
            print(
                "--measure is required with --risk-model: state P (physical) or Q "
                "(risk-neutral) for the supplied covariance. Without it the MEASURE "
                "gate would pass vacuously on numbers this system did not compute.",
                file=sys.stderr,
            )
            return 2
        try:
            risk_model_text = Path(args.risk_model).read_text()
        except OSError as e:
            print(f"--risk-model file could not be read: {e}", file=sys.stderr)
            return 2
        risk_model = risk_model_text
        measure = Measure(args.measure)
        mu_measure = Measure(args.mu_measure) if args.mu_measure else None
        mu_per = Periodicity(args.mu_periodicity) if args.mu_periodicity else None
        try:
            payload = json.loads(risk_model_text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and payload.get("expected_returns") is not None:
            has_mu_p = mu_per is not None or payload.get("mu_periodicity") is not None
            has_mu_m = mu_measure is not None or payload.get("mu_measure") is not None
            if not has_mu_p or not has_mu_m:
                print(
                    "--mu-periodicity and --mu-measure are required when the risk-model "
                    "file includes expected_returns, unless both are declared inside the "
                    "JSON payload.",
                    file=sys.stderr,
                )
                return 2

    try:
        result = run(
            holdings_csv=text,
            mandate=args.mandate,
            returns=returns,
            risk_model=risk_model,
            convention=conv,
            periodicity=per,
            measure=measure,
            mu_periodicity=mu_per,
            mu_measure=mu_measure,
            source=args.risk_model_source,
            are_prices=args.prices,
            name=Path(args.holdings).stem,
            base_currency=args.base_currency,
            risk_aversion=args.risk_aversion,
            use_agent=args.agent,
        )
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    if args.json:
        print(to_json(result))
    else:
        print(result.summary())
        if result.program:
            print("\n--- LaTeX ---")
            print(result.program.latex())

    if args.solve and result.program is not None:
        from fin.solver import solve_and_report

        print("\n--- solution ---")
        if result.certificate is not None and result.certificate.verified:
            print(solve_and_report(result.program))
        else:
            failed = (
                ", ".join(g.code for g in result.certificate.failures())
                if result.certificate
                else "no certificate"
            )
            print(
                f"not solved: the program did not verify ({failed}). An unverified "
                f"program is a diagnostic; solving it would return numbers with no "
                f"statement about their quality."
            )

    if args.out:
        Path(args.out).write_text(to_json(result))
        print(f"\nwrote {args.out}", file=sys.stderr)

    if result.error:
        return 1
    return 0 if result.ok else 1


def cmd_audit(args: argparse.Namespace) -> int:
    from pathlib import Path as _P

    from fin.audit import (
        coverage_report,
        harvest,
        questionnaire,
        rank_entries,
    )

    files = []
    if args.portfolios:
        d = _P(args.portfolios)
        files = sorted(d.glob("*.csv")) if d.is_dir() else [d]

    if args.harvest:
        rep = harvest(files)
        if args.json:
            print(json.dumps(rep.to_dict(), indent=2))
            return 0
        print(f"scanned {rep.files_scanned} file(s), {rep.positions_seen} positions")
        print(f"phi covers {rep.coverage:.1%} of market value")
        if rep.files_failed:
            print(f"failed   : {rep.files_failed}")
        if rep.unknown_columns:
            print(f"unresolved columns: {sorted(rep.unknown_columns)}")
        print()
        print("UNMAPPED VOCABULARY, by market value at stake:")
        for t in rep.unmapped:
            share = t.market_value / rep.total_market_value if rep.total_market_value else 0
            print(f"  {t.surface:<32} {share:6.1%}  {t.occurrences:>3} pos  "
                  f"{t.example_symbols[:3]}")
            if t.agent_proposal:
                print(f"  {'':<32} guess: {t.agent_proposal} "
                      f"(conf {t.agent_confidence:.2f}, needs confirmation)")
        return 0

    if args.rank:
        ranks = rank_entries(files, measure_blast=args.blast)
        if args.json:
            print(json.dumps([r.to_dict() for r in ranks], indent=2))
            return 0
        print(f"{'PRIORITY':<9} {'TERM':<28} {'MAPS TO':<16} {'BOOK':>7} {'BLAST':>6}")
        print("-" * 72)
        total = sum(r.market_value_at_stake for r in ranks) or 1.0
        for r in ranks:
            if args.high_only and r.priority != "HIGH":
                continue
            print(f"{r.priority:<9} {r.surface:<28} {r.primitive:<16} "
                  f"{r.market_value_at_stake/total:6.1%} {r.corpus_cases_affected:>6}")
        return 0

    if args.questionnaire:
        doc = questionnaire(rank_entries(files), harvest(files) if files else None)
        _P(args.questionnaire).write_text(doc)
        print(f"wrote {args.questionnaire}")
        print("Take this to whoever runs the book. Section 1 is the part with money "
              "attached; start there.")
        return 0

    if args.cfi:
        cfi_cov = PhiFin.cfi_coverage()
        print("ISO 10962 (CFI) anchoring of the asset vocabulary")
        print("=" * 60)
        print(f"  standard   : {cfi_cov['standard']}")
        print(f"  anchored   : {cfi_cov['anchored']}/{cfi_cov['asset_terms']} asset terms")
        print(f"  clean      : {cfi_cov['clean']}  (single CFI category)")
        print(f"  approximate: {cfi_cov['approx']}  (spans several categories)")
        print(f"  unanchored : {cfi_cov['unanchored']}  (no clean CFI home)")
        print()
        print("primitive -> CFI category:")
        for prim, a in sorted(CFI_ANCHOR.items()):
            mark = "" if a.clean else "  ~approx" if a.letter else "  ~none"
            print(f"  {prim:12} {a.letter or '-':2} {a.category}{mark}")
            if a.note:
                print(f"  {'':12}    {a.note}")
        print()
        print("NOTE: a CFI anchor is a citable starting point, NOT a desk sign-off. It "
              "says what the standard calls the instrument, not what this desk means.")
        return 0

    if args.signoff_status:
        sc = coverage_report()
        print(f"EXACT entries      : {sc['exact_entries']}")
        print(f"signed off         : {sc['signed_off']}")
        print(f"unsigned           : {sc['unsigned']}")
        print(f"fraction confirmed : {sc['fraction_signed']:.1%}")
        print(f"function words     : {sc['function_word_count']} (grammar, fingerprinted)")
        reviewers = sc["reviewers"]
        if isinstance(reviewers, list) and reviewers:
            print(f"reviewers          : {reviewers}")
        print()
        print(sc["estimator_note"])
        unsigned_entries = sc["unsigned_entries"]
        if sc["unsigned"] and args.verbose and isinstance(unsigned_entries, list):
            print()
            print("UNSIGNED (these remain unverified assumptions):")
            for e in unsigned_entries:
                print(f"  {e}")
        return 0

    cov = PhiFin.coverage()
    print("Phi table audit")
    print("=" * 60)
    for k, v in cov.items():
        print(f"  {k:<16} {v}")
    print()
    print("Ambiguous terms (blocked by design -- the system refuses to guess):")
    for surface, entry in sorted(PhiFin.STAT_MAP.items()):
        if entry.confidence.value == "unknown":
            print(f"  {surface:<28} {entry.notes}")
    print()
    print("PARTIAL mappings (admitted, but flagged on every certificate),")
    print("grouped by WHAT the mapping falls short of:")
    print()
    groups = PhiFin.partials_by_reason()
    for reason, entries in groups.items():
        print(f"  [{reason}]  {len(entries)} term(s)")
        for entry in entries:
            req = f" requires={list(entry.requires)}" if entry.requires else ""
            print(f"    {entry.surface:<28} -> {entry.primitive}{req}")
            if entry.notes:
                print(f"    {'':<28}    {entry.notes}")
        print()
    print("EXACT is reserved for mappings that are 100% right. Every term above is "
          "admitted but\ncarries its shortfall on the certificate; each group asks the "
          "reviewer one kind of question.")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Print the estimator library: every statistical method, with its formal definition."""
    from fin.stats import AMBIGUOUS, Family, by_family, coverage

    if args.term:
        from fin.stats import resolve

        est, reason = resolve(args.term)
        print(f"query    : {args.term!r}")
        print(f"resolves : {reason}")
        if est:
            print(f"\nname     : {est.name}")
            print(f"family   : {est.family.value}")
            print(f"formula  : {est.latex}")
            print(f"meaning  : {est.description}")
            print(f"unit     : {est.dim.value}")
            print(f"scaling  : {est.scaling.value}")
            if est.requires:
                print(f"requires : {list(est.requires)}")
            if est.assumptions:
                print("assumes  :")
                for a in est.assumptions:
                    print(f"    - {a}")
            if est.breaks_when:
                print("breaks   :")
                for b in est.breaks_when:
                    print(f"    - {b}")
            if est.related:
                print(f"related  : {list(est.related)}")
        return 0 if est else 1

    cov = coverage()
    print("Estimator library")
    print("=" * 72)
    for k, v in cov.items():
        if k != "by_family":
            print(f"  {k:<22} {v}")
    print()
    for fam in Family:
        ests = by_family(fam)
        if not ests:
            continue
        print(f"--- {fam.value.replace('_', ' ').upper()} ({len(ests)}) ---")
        for e in ests:
            print(f"  {e.name:<18} {e.latex}")
            if args.verbose:
                print(f"  {'':<18} surfaces: {list(e.surfaces)}")
        print()
    print("AMBIGUOUS -- refuse to resolve until qualified:")
    for w, why in sorted(AMBIGUOUS.items()):
        print(f"  {w:<24} {why}")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """Compute every applicable estimator over a portfolio."""
    import json as _json

    from fin.extractors import from_holdings_csv, from_returns_panel
    from fin.profile import profile_portfolio

    bp = from_holdings_csv(Path(args.holdings).read_text(), name=Path(args.holdings).stem)
    rets = _json.loads(Path(args.returns).read_text())
    conv, per = ReturnConvention(args.convention), Periodicity(args.periodicity)
    bp = from_returns_panel(bp, rets, convention=conv, periodicity=per, are_prices=args.prices)

    prof = profile_portfolio(bp, rets, risk_free=args.risk_free, confidence=args.confidence)

    if args.json:
        print(_json.dumps(prof.to_dict(), indent=2, default=str))
        return 0
    if args.latex:
        print(prof.latex_report())
        return 0

    print(f"{prof.name}  --  {prof.n_observations} {prof.periodicity.value} observations "
          f"of {prof.convention.value} returns")
    print("=" * 78)
    for w in prof.warnings:
        print(f"  ! {w}")
    if prof.warnings:
        print()
    last = ""
    for m in prof.measurements:
        if m.family != last:
            print(f"\n--- {m.family.replace('_', ' ').upper()} ---")
            last = m.family
        ann = f"   annualized {m.annualized: .4f}" if m.annualized is not None else ""
        print(f"  {m.estimator:<16} {m.value: .6f}{ann}")
        if args.verbose:
            print(f"  {'':<16} {m.latex}")
            for c in m.caveats:
                print(f"  {'':<16}   caveat: {c}")
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    """
    Build a JSONL training corpus from the deterministic replay corpus.

    Uses the same 106 cases as the regression baseline, so every record is
    reproducible and the refusal cases (rejected / failed_gate splits) are the
    same ones the baseline locks. Agent use is not offered: a training corpus
    must not contain model-influenced mappings.
    """
    import benchmarks.fin_replay as replay
    from benchmarks.research_validation import study_cases
    from fin.corpus import CorpusCase, export_corpus
    from fin.extractors import from_holdings_csv

    cases = []
    for c in replay.generate_corpus():
        rets = (
            {
                s: replay._returns(
                    seed=1000 + 37 * i, n=c.n_obs, beta=0.6 + 0.1 * i, vol=0.008 + 0.002 * i
                )
                for i, s in enumerate(
                    from_holdings_csv(c.holdings_csv, name=c.name).symbols
                )
            }
            if c.with_risk and c.n_obs > 0
            else None
        )
        cases.append(
            CorpusCase(
                name=c.name,
                holdings_csv=c.holdings_csv,
                mandate=c.mandate,
                returns=rets,
                convention=c.convention if rets is not None else ReturnConvention.UNKNOWN,
                periodicity=c.periodicity if rets is not None else Periodicity.UNKNOWN,
                risk_aversion=c.risk_aversion,
            )
        )
    for rc in study_cases():
        if rc.risk_model is None:
            continue
        cases.append(
            CorpusCase(
                name=f"corpus_{rc.name}",
                holdings_csv=rc.holdings_csv,
                mandate=rc.mandate,
                risk_model=rc.risk_model,
                convention=rc.convention,
                periodicity=rc.periodicity,
                measure=rc.measure,
                mu_periodicity=rc.mu_periodicity,
                mu_measure=rc.mu_measure,
                source=rc.risk_model_source,
                risk_aversion=rc.risk_aversion,
            )
        )
    counts = export_corpus(cases, args.out)
    total = sum(counts.values())
    print(f"wrote {total} records to {args.out}")
    for split, n in sorted(counts.items()):
        print(f"  {split:<12} {n}")
    print("manifest.json locks the tensor schema hash and phi fingerprint.")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    print(f"schema_version : {SCHEMA_VERSION}")
    print(f"schema_hash    : {schema_hash()}")
    print(f"n_features     : {len(SCHEMA)}")
    print()
    for i, name in enumerate(SCHEMA):
        print(f"  [{i:>2}] {name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="fin_translate",
        description="Deterministic portfolio -> optimization algebra -> training tensor",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="run worked examples")
    p_demo.set_defaults(func=cmd_demo)

    p_corpus = sub.add_parser(
        "corpus", help="build a JSONL training corpus (verified/failed_gate/rejected splits)"
    )
    p_corpus.add_argument("--out", default="corpus_out", help="output directory")
    p_corpus.set_defaults(func=cmd_corpus)

    p_tr = sub.add_parser("translate", help="translate a holdings file")
    p_tr.add_argument("holdings", help="path to holdings CSV")
    p_tr.add_argument("--mandate", default="", help="free-text investment mandate")
    p_tr.add_argument("--returns", help="path to JSON {symbol: [returns...]}")
    p_tr.add_argument(
        "--risk-model",
        help="path to a JSON risk model this system did NOT estimate: "
        "{asset_order: [...], covariance: [[...]], expected_returns: [...] (optional), "
        "n_observations: N (optional)}. asset_order is required INSIDE the file and must "
        "match the book's order exactly. Mutually exclusive with --returns; requires "
        "--convention, --periodicity and --measure",
    )
    p_tr.add_argument(
        "--convention",
        default="unknown",
        choices=[c.value for c in ReturnConvention],
        help="REQUIRED for a risk model; 'unknown' blocks admission by design",
    )
    p_tr.add_argument(
        "--periodicity", default="unknown", choices=[p.value for p in Periodicity]
    )
    p_tr.add_argument(
        "--measure",
        choices=[Measure.PHYSICAL.value, Measure.RISK_NEUTRAL.value],
        help="probability measure of a --risk-model covariance: P (estimated from "
        "realized history) or Q (extracted from derivative prices). REQUIRED with "
        "--risk-model and deliberately without a default",
    )
    p_tr.add_argument(
        "--mu-periodicity",
        choices=[p.value for p in Periodicity],
        help="frequency of --risk-model expected_returns when it differs from "
        "--periodicity; a mismatch fails the HORIZON gate rather than being converted",
    )
    p_tr.add_argument(
        "--mu-measure",
        choices=[Measure.PHYSICAL.value, Measure.RISK_NEUTRAL.value],
        help="measure of --risk-model expected_returns when it differs from --measure; "
        "a P alpha against a Q covariance fails the MEASURE gate",
    )
    p_tr.add_argument(
        "--risk-model-source",
        default="supplied",
        metavar="LABEL",
        help="provenance label recorded on the certificate ('barra_gem3', 'desk_implied'). "
        "The payload cannot override it: origin on this path is always SUPPLIED",
    )
    p_tr.add_argument("--prices", action="store_true", help="--returns file holds prices")
    p_tr.add_argument("--base-currency", default="USD")
    p_tr.add_argument("--risk-aversion", type=float, default=None)
    p_tr.add_argument(
        "--agent",
        action="store_true",
        help="opt in to the proposal agent (off by default; proposals are audited, "
        "capped at PARTIAL confidence, and never written into Phi)",
    )
    p_tr.add_argument("--solve", action="store_true",
                      help="solve the emitted program and verify the solution via KKT")
    p_tr.add_argument("--json", action="store_true")
    p_tr.add_argument("--out", help="write full JSON result here")
    p_tr.set_defaults(func=cmd_translate)

    p_audit = sub.add_parser("audit", help="phi-table audit tooling")
    p_audit.add_argument("--portfolios", help="dir or file of REAL holdings CSVs")
    p_audit.add_argument("--harvest", action="store_true",
                         help="list vocabulary in those files that phi does not cover")
    p_audit.add_argument("--rank", action="store_true",
                         help="rank entries by how much review attention they deserve")
    p_audit.add_argument("--blast", action="store_true",
                         help="measure blast radius by disabling each entry (slow)")
    p_audit.add_argument("--high-only", action="store_true")
    p_audit.add_argument("--questionnaire", metavar="OUT.md",
                         help="write the review document")
    p_audit.add_argument("--signoff-status", action="store_true",
                         help="how much of the trusted base has been confirmed")
    p_audit.add_argument("--cfi", action="store_true",
                         help="ISO 10962 CFI anchoring of the asset vocabulary")
    p_audit.add_argument("-v", "--verbose", action="store_true")
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=cmd_audit)

    p_stats = sub.add_parser("stats", help="the estimator library: methods and formulas")
    p_stats.add_argument("term", nargs="?", help="look up one term, e.g. 'sharpe' or 'risk'")
    p_stats.add_argument("-v", "--verbose", action="store_true")
    p_stats.set_defaults(func=cmd_stats)

    p_prof = sub.add_parser("profile", help="compute every estimator over a portfolio")
    p_prof.add_argument("holdings")
    p_prof.add_argument("--returns", required=True, help="JSON {symbol: [returns...]}")
    p_prof.add_argument("--convention", default="arithmetic",
                        choices=[c.value for c in ReturnConvention])
    p_prof.add_argument("--periodicity", default="daily",
                        choices=[p.value for p in Periodicity])
    p_prof.add_argument("--prices", action="store_true")
    p_prof.add_argument("--risk-free", type=float, default=0.0)
    p_prof.add_argument("--confidence", type=float, default=0.95)
    p_prof.add_argument("-v", "--verbose", action="store_true")
    p_prof.add_argument("--json", action="store_true")
    p_prof.add_argument("--latex", action="store_true")
    p_prof.set_defaults(func=cmd_profile)

    p_schema = sub.add_parser("schema", help="print the tensor feature schema")
    p_schema.set_defaults(func=cmd_schema)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
