"""
The corpus exporter -- the consumer the integrity work exists for.

What must hold of every corpus, and is checked here:

  * records land in exactly one of three splits, and the split matches the
    outcome (a verified record has a tensor; a rejected one has reasons);
  * every record carries the binding hashes (blueprint, program where one
    exists, tensor schema) so records from different schemas or different
    numbers cannot be silently mixed;
  * the corpus is byte-reproducible: same cases, same records;
  * the agent cannot be involved -- `build_record` does not offer the option.
"""

from __future__ import annotations

import inspect
import json

from fin.corpus import CorpusCase, build_record, export_corpus
from fin.ir import Periodicity, ReturnConvention

CLEAN_CSV = """symbol,quantity,price,asset_class,sector
A,100,50.00,common stock,Technology
B,100,60.00,treasury,Government
"""

UNMAPPED_CSV = """symbol,quantity,price,asset_class
X,100,98.50,Sr Secured Nts
"""

INFEASIBLE_CSV = """symbol,quantity,price,asset_class,sector
A,100,50.00,common stock,Technology
B,100,60.00,common stock,Technology
C,100,70.00,common stock,Healthcare
"""


def _returns(symbols, n=200):
    import math

    return {
        s: [0.01 * math.sin(t * (0.2 + 0.07 * k) + k) for t in range(n)]
        for k, s in enumerate(symbols)
    }


def _verified_case(name="clean"):
    return CorpusCase(
        name=name,
        holdings_csv=CLEAN_CSV,
        mandate="Long only and fully invested. Minimize portfolio variance.",
        returns=_returns(["A", "B"]),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )


def _rejected_case():
    return CorpusCase(name="unmapped", holdings_csv=UNMAPPED_CSV, mandate="Long only.")


def _failed_gate_case():
    # 3 positions, each capped at 20%, fully invested: FEAS fails after translation.
    return CorpusCase(
        name="infeasible",
        holdings_csv=INFEASIBLE_CSV,
        mandate="Long only and fully invested. Maximum position of 20%.",
    )


def test_verified_case_lands_in_the_verified_split_with_a_tensor():
    rec = build_record(_verified_case())
    assert rec["split"] == "verified"
    assert rec["tensor"] is not None
    assert rec["latex"]
    assert rec["program_hash"]
    assert rec["certificate"]["verified"] is True
    assert rec["tensor"]["program_hash"] == rec["program_hash"]


def test_rejected_case_lands_in_rejected_with_reasons():
    rec = build_record(_rejected_case())
    assert rec["split"] == "rejected"
    assert rec["tensor"] is None
    assert rec["certificate"] is None
    assert rec["reasons"]


def test_failed_gate_case_carries_the_diagnosis_but_no_tensor():
    rec = build_record(_failed_gate_case())
    assert rec["split"] == "failed_gate"
    assert rec["tensor"] is None
    assert rec["certificate"] is not None
    gates = {g["code"]: g["passed"] for g in rec["certificate"]["gates"]}
    assert gates["FEAS"] is False


def test_every_record_carries_the_binding_hashes():
    for case in (_verified_case(), _rejected_case(), _failed_gate_case()):
        rec = build_record(case)
        assert rec["blueprint_hash"]
        assert rec["schema_hash"]
        assert rec["format_version"]


def test_records_are_reproducible():
    a = build_record(_verified_case())
    b = build_record(_verified_case())
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_agent_is_not_an_option():
    assert "use_agent" not in inspect.signature(build_record).parameters
    assert "use_agent" not in inspect.signature(export_corpus).parameters


def test_export_writes_splits_and_manifest(tmp_path):
    cases = [_verified_case(), _rejected_case(), _failed_gate_case()]
    counts = export_corpus(cases, tmp_path)
    assert counts == {"verified": 1, "rejected": 1, "failed_gate": 1}

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["n_cases"] == 3
    assert manifest["schema_hash"]
    assert manifest["phi_fingerprint"]

    for split, n in counts.items():
        lines = (tmp_path / f"{split}.jsonl").read_text().splitlines()
        assert len(lines) == n
        for line in lines:
            rec = json.loads(line)
            assert rec["split"] == split
            assert rec["schema_hash"] == manifest["schema_hash"]
