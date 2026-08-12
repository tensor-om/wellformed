"""
Training-corpus exporter -- JSONL records over the hardened pipeline.

This is the consumer the integrity work exists for. Every record is produced by
`pipeline.run(..., use_agent=False)`: the deterministic kernel only, no
model-influenced mappings, no admission overrides. The corpus is split by
outcome, because the refusals are training signal too:

    verified     admitted, translated, all nine gates passed; carries the
                 tensor record and the LaTeX rendering
    failed_gate  translated but at least one gate failed; carries the
                 certificate (the diagnosis) and no tensor
    rejected     refused before verification -- admission rejection or a
                 translation refusal; carries the reasons

Every record carries the hashes that bind it: `blueprint_hash` and
`program_hash` cover the numeric content (Sigma, mu, asset order, parameter
blocks), and `schema_hash` locks the tensor feature layout, so records built
under a different schema or different numbers cannot be silently mixed into one
training set. A `verified` record is by construction export-checked: the tensor
was produced by `tensor.export`, which refuses any certificate not issued for
exactly that program and blueprint.

Stdlib only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from fin.algebra import Measure
from fin.ir import Periodicity, ReturnConvention
from fin.phi_fin import PhiFin
from fin.pipeline import PipelineResult, run
from fin.tensor import SCHEMA_VERSION, schema_hash

CORPUS_FORMAT_VERSION = "fin-corpus-1.0.0"

SPLITS = ("verified", "failed_gate", "rejected")


@dataclass(frozen=True)
class CorpusCase:
    """One raw input to the pipeline. Everything needed to reproduce the record."""

    name: str
    holdings_csv: str
    mandate: str = ""
    returns: Optional[Mapping[str, Sequence[float]]] = None
    risk_model: Optional[str] = None
    convention: ReturnConvention = ReturnConvention.UNKNOWN
    periodicity: Periodicity = Periodicity.UNKNOWN
    measure: Optional[Measure] = None
    mu_periodicity: Optional[Periodicity] = None
    mu_measure: Optional[Measure] = None
    source: str = "supplied"
    are_prices: bool = False
    risk_aversion: Optional[float] = None


def _split_of(result: PipelineResult) -> str:
    if result.error or result.certificate is None:
        return "rejected"
    return "verified" if result.certificate.verified else "failed_gate"


def build_record(case: CorpusCase) -> dict[str, Any]:
    """
    Run one case through the deterministic pipeline and encode the outcome.

    `use_agent=False` is not a parameter here on purpose: a training corpus must
    not contain model-influenced mappings, so the choice is not offered.
    """
    result = run(
        holdings_csv=case.holdings_csv,
        mandate=case.mandate or None,
        returns=case.returns,
        risk_model=case.risk_model,
        convention=case.convention,
        periodicity=case.periodicity,
        measure=case.measure,
        mu_periodicity=case.mu_periodicity,
        mu_measure=case.mu_measure,
        source=case.source,
        are_prices=case.are_prices,
        name=case.name,
        risk_aversion=case.risk_aversion,
        use_agent=False,
    )
    prog, cert = result.program, result.certificate
    record: dict[str, Any] = {
        "format_version": CORPUS_FORMAT_VERSION,
        "split": _split_of(result),
        "name": case.name,
        "inputs": {
            "holdings_csv": case.holdings_csv,
            "mandate": case.mandate,
            "returns": {k: list(v) for k, v in case.returns.items()}
            if case.returns is not None
            else None,
            "risk_model": case.risk_model,
            "convention": case.convention.value,
            "periodicity": case.periodicity.value,
            "measure": case.measure.value if case.measure is not None else None,
            "mu_periodicity": case.mu_periodicity.value if case.mu_periodicity else None,
            "mu_measure": case.mu_measure.value if case.mu_measure else None,
            "source": case.source,
            "are_prices": case.are_prices,
            "risk_aversion": case.risk_aversion,
        },
        "verdict": result.check.verdict.value,
        "reasons": result.check.reasons,
        "hazards": [
            {"code": h.code, "blocking": h.blocking, "message": h.message}
            for h in result.blueprint.hazards
        ],
        "error": result.error,
        "blueprint_hash": result.blueprint.content_hash(),
        "program_hash": prog.content_hash() if prog else None,
        "latex": prog.latex() if prog else None,
        "certificate": cert.to_dict() if cert else None,
        "tensor": result.tensor.to_dict() if result.tensor else None,
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash(),
    }
    return record


def export_corpus(
    cases: Sequence[CorpusCase], out_dir: str | Path
) -> dict[str, int]:
    """
    Build every case and write one JSONL file per split, plus a manifest.

    The manifest records the tensor schema hash and the phi fingerprint the
    corpus was built under. A consumer that finds a different schema hash in a
    record than in the manifest -- or a different phi fingerprint than the table
    it audits against -- must not mix the records.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts = {s: 0 for s in SPLITS}
    handles = {s: (out / f"{s}.jsonl").open("w") for s in SPLITS}
    try:
        for case in cases:
            rec = build_record(case)
            split = str(rec["split"])
            handles[split].write(json.dumps(rec, sort_keys=True) + "\n")
            counts[split] += 1
    finally:
        for h in handles.values():
            h.close()

    manifest = {
        "format_version": CORPUS_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash(),
        "phi_fingerprint": PhiFin.fingerprint(),
        "n_cases": sum(counts.values()),
        "counts": counts,
        "splits": {s: f"{s}.jsonl" for s in SPLITS},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return counts
