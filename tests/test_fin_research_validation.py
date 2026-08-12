"""Regression checks for the representative research validation study."""

from __future__ import annotations

from benchmarks.research_validation import run_study, study_cases, summary


def test_research_capability_study_meets_its_safety_contract() -> None:
    results = run_study()

    assert len(results) == 20
    assert all(result.passed for result in results)
    assert {result.actual for result in results} == {
        "verified",
        "failed_gate",
        "rejected",
        "no_program",
    }


def test_research_study_summary_is_deterministic_and_balanced() -> None:
    first = summary(run_study())
    second = summary(run_study())

    assert first == second
    assert first["failed"] == 0
    assert first["outcomes"] == {
        "verified": 4,
        "failed_gate": 5,
        "rejected": 10,
        "no_program": 1,
    }


def test_supplied_risk_model_cases_cover_the_three_boundary_failures() -> None:
    """
    The supplied door is the only one through which HORIZON and MEASURE are
    reachable from an input file, and the only one where asset_order can be wrong.
    Losing any of these cases would leave those gates unexercised end to end.
    """
    results = {r.name: r for r in run_study() if r.category == "supplied_risk_model"}

    assert set(results) == {
        "verified_supplied_psd_minimum_variance",
        "supplied_horizon_mismatch_fails_gate",
        "supplied_measure_mismatch_fails_gate",
        "supplied_omitted_asset_order_refusal",
        "supplied_mismatched_asset_order_refusal",
        "supplied_non_psd_fails_psd_gate",
        "supplied_mu_metadata_omitted_refusal",
    }
    assert results["verified_supplied_psd_minimum_variance"].actual == "verified"
    assert "HORIZON" in results["supplied_horizon_mismatch_fails_gate"].codes
    assert "MEASURE" in results["supplied_measure_mismatch_fails_gate"].codes
    assert all(
        "FH-ORDER" in results[name].codes and results[name].actual == "rejected"
        for name in (
            "supplied_omitted_asset_order_refusal",
            "supplied_mismatched_asset_order_refusal",
        )
    )


def test_translation_refusal_is_distinct_from_admission_rejection() -> None:
    results = {r.name: r for r in run_study()}

    assert results["supplied_mean_variance_without_mu_no_program"].actual == "no_program"
    assert results["supplied_mean_variance_without_mu_no_program"].expected == "no_program"
    assert results["supplied_mu_metadata_omitted_refusal"].actual == "rejected"


def test_every_supplied_case_declares_its_measure() -> None:
    """A case without a declared measure could not run; the study must not add one."""
    supplied = [c for c in study_cases() if c.risk_model is not None]

    assert supplied
    assert all(c.measure is not None for c in supplied)
    assert all(c.returns is None for c in supplied)
