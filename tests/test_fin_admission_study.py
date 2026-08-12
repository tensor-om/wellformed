"""
The admission study must be a measurement, not a marketing number.

Two things can go wrong with a study like this and neither is caught by reading
it: the population can drift so the artifact stops being reproducible, and the
practitioner sign-off figure can quietly become something other than what the
sign-off store actually holds. Both are checked here.
"""

from __future__ import annotations

from benchmarks.admission_study import (
    _ROOT,
    markdown,
    observations,
    signoff_block,
    summary,
)
from fin.audit import SIGNOFF_PATH, coverage_report, load_signoffs


def test_study_is_deterministic() -> None:
    """No timestamps, no RNG: two runs must produce identical artifacts."""
    first = summary(observations())
    second = summary(observations())

    assert first == second
    assert markdown(first) == markdown(second)


def test_every_case_is_counted_exactly_once() -> None:
    payload = summary(observations())
    n = payload["n_cases"]

    assert n == len(payload["cases"])
    assert sum(payload["verdicts"].values()) == n
    assert sum(payload["outcomes"].values()) == n
    assert sum(p["n_cases"] for p in payload["populations"].values()) == n


def test_all_three_populations_are_present() -> None:
    """A silently empty population would deflate every share in the report."""
    payload = summary(observations())

    assert set(payload["populations"]) == {
        "research_validation",
        "replay_corpus",
        "example_book",
    }
    assert all(p["n_cases"] > 0 for p in payload["populations"].values())


def test_refusals_are_a_real_part_of_the_population() -> None:
    """
    A study over only-admitting inputs would report a flattering number about
    nothing. The refusal codes are the half that carries the claim.
    """
    payload = summary(observations())

    assert payload["verdicts"].get("rejected", 0) > 0
    assert payload["top_blocking_hazards"]
    assert payload["top_failed_gates"]


def test_supplied_risk_model_gates_appear_in_the_failed_gate_counts() -> None:
    """HORIZON and MEASURE are only reachable through the supplied-model door."""
    codes = {row["code"] for row in summary(observations())["top_failed_gates"]}

    assert {"HORIZON", "MEASURE"} <= codes


def test_study_case_count_matches_the_three_populations() -> None:
    """131 = 20 research + 106 replay + 5 example (3 vendor + 2 legacy)."""
    payload = summary(observations())

    assert payload["n_cases"] == 131
    assert payload["populations"]["research_validation"]["n_cases"] == 20
    assert payload["populations"]["replay_corpus"]["n_cases"] == 106
    assert payload["populations"]["example_book"]["n_cases"] == 5


def test_replay_corpus_meta_and_contract_sourced_gate_failures() -> None:
    payload = summary(observations())

    assert payload["replay_corpus_meta"] == {
        "n_cases": 106,
        "distinct_holdings_templates": 7,
    }
    assert payload["contract_sourced_gate_failures"] == 5


def test_committed_report_matches_live_summary() -> None:
    """Pin the checked-in artifact so population drift is loud in CI."""
    import json

    live = summary(observations())
    committed = json.loads((_ROOT / "benchmarks" / "admission_study_report.json").read_text())

    for key in ("n_cases", "verdicts", "outcomes", "contract_sourced_gate_failures"):
        assert live[key] == committed[key], key
    assert live["replay_corpus_meta"] == committed["replay_corpus_meta"]


def test_meridian_vendor_minvar_path_verifies() -> None:
    """Supplied vendor Σ on meridian book verifies end-to-end (no return history)."""
    import subprocess
    import sys

    book = _ROOT / "examples" / "meridian_book.csv"
    vendor = _ROOT / "examples" / "meridian_vendor.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "fin_translate.py"),
            "translate",
            str(book),
            "--mandate",
            "Long only and fully invested. Minimize portfolio variance.",
            "--risk-model",
            str(vendor),
            "--convention",
            "arithmetic",
            "--periodicity",
            "daily",
            "--measure",
            "P",
            "--risk-model-source",
            "synthetic_demo",
        ],
        capture_output=True,
        text=True,
        cwd=_ROOT,
    )
    assert proc.returncode == 0
    assert "certificate      : VERIFIED" in proc.stdout


def test_meridian_vendor_horizon_mismatch_fails_gate() -> None:
    """Daily Σ + monthly μ declaration on meridian vendor model fails HORIZON."""
    import subprocess
    import sys

    book = _ROOT / "examples" / "meridian_book.csv"
    vendor = _ROOT / "examples" / "meridian_vendor.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "fin_translate.py"),
            "translate",
            str(book),
            "--mandate",
            "Long only and fully invested. Mean variance.",
            "--risk-model",
            str(vendor),
            "--convention",
            "arithmetic",
            "--periodicity",
            "daily",
            "--measure",
            "P",
            "--mu-periodicity",
            "monthly",
            "--risk-aversion",
            "2.5",
        ],
        capture_output=True,
        text=True,
        cwd=_ROOT,
    )
    assert proc.returncode == 1
    assert "[FAIL] HORIZON" in proc.stdout


def test_phi_signoff_is_read_from_the_store_not_invented() -> None:
    block = signoff_block()
    truth = coverage_report(load_signoffs(_ROOT / SIGNOFF_PATH))

    for field in ("exact_entries", "signed_off", "unsigned", "fraction_signed", "reviewers"):
        assert block[field] == truth[field], field
    assert block["signed_off"] + block["unsigned"] == block["exact_entries"]


def test_an_absent_signoff_store_reports_zero_rather_than_passing() -> None:
    """The failure to guard against: a missing file read as 'nothing to confirm'."""
    block = signoff_block()

    if not block["store_present"]:
        assert block["signed_off"] == 0
        assert block["fraction_signed"] == 0.0
        assert block["reviewers"] == []


def test_markdown_states_the_signoff_percentage() -> None:
    payload = summary(observations())
    doc = markdown(payload)
    phi = payload["phi_signoff"]

    assert f"{phi['fraction_signed']:.1%}" in doc
    assert "signed off by a practitioner" in doc
