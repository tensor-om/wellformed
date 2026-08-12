"""
The admission checker.

Every branch here is a *refusal*, and refusals are the part of this system that
carries the guarantee. A checker that accepts something it should reject produces
a program that looks verified and is not; the failure is silent and downstream.

So these tests walk each rejection path deliberately, and each asserts on the
*reason string* as well as the verdict. A rejection with the wrong explanation is
nearly as bad as a wrong verdict, because the user acts on the explanation.
"""

from __future__ import annotations

import math

import pytest

from fin.checker import AdmissionChecker, CheckResult, Verdict, check
from fin.extractors import from_holdings_csv, from_mandate_text, from_returns_panel
from fin.ir import (
    DeclaredIntent,
    Hazard,
    MappingConfidence,
    Periodicity,
    PortfolioBlueprint,
    Position,
    ReturnConvention,
    RiskModel,
    SourceInfo,
)

CLEAN = """symbol,quantity,price,asset_class,sector
AAPL,100,190.00,common stock,Technology
MSFT,50,410.00,common stock,Technology
IEF,200,95.00,treasury,Government
"""


def _returns(symbols, n=200):
    out = {}
    for k, s in enumerate(symbols):
        out[s] = [0.01 * math.sin(t * (0.2 + 0.07 * k) + k) for t in range(n)]
    return out


def _with_risk(bp, convention=ReturnConvention.ARITHMETIC, periodicity=Periodicity.DAILY):
    return from_returns_panel(
        bp, _returns(bp.symbols), convention=convention, periodicity=periodicity
    )


# ---------------------------------------------------------------------------
# Structural preconditions
# ---------------------------------------------------------------------------


def test_empty_portfolio_is_rejected():
    bp = PortfolioBlueprint(source=SourceInfo("empty", "synthetic"))
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert not res.ok
    assert any("No positions" in r for r in res.reasons)


def test_zero_gross_market_value_is_rejected():
    """
    Weights are undefined when gross exposure is zero -- the totality condition on
    the weight map. A pair of offsetting positions has zero NET value but non-zero
    gross, so this must be triggered by genuinely worthless positions.
    """
    bp = PortfolioBlueprint(source=SourceInfo("zero", "synthetic"))
    bp.positions = [
        Position("A", 100.0, 0.0, raw_asset_class="common stock", primitive="EQUITY"),
        Position("B", 100.0, 0.0, raw_asset_class="common stock", primitive="EQUITY"),
    ]
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("Gross market value is zero" in r for r in res.reasons)


def test_long_short_book_with_zero_net_is_still_admitted():
    """Zero NET is a market-neutral book, not a degenerate one. Gross is what matters."""
    bp = PortfolioBlueprint(source=SourceInfo("ls", "synthetic"))
    bp.positions = [
        Position("A", 100.0, 10.0, raw_asset_class="common stock", primitive="EQUITY"),
        Position("B", -100.0, 10.0, raw_asset_class="common stock", primitive="EQUITY"),
    ]
    assert abs(bp.net_market_value()) < 1e-12
    assert bp.gross_market_value() > 0
    assert check(bp).ok


# ---------------------------------------------------------------------------
# Blocking hazards
# ---------------------------------------------------------------------------


def test_any_blocking_hazard_rejects():
    bp = from_holdings_csv(CLEAN)
    bp.hazards.append(Hazard("FH-TEST", "a blocking condition", blocking=True))
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("FH-TEST" in r for r in res.reasons)


def test_non_blocking_hazards_do_not_reject():
    bp = from_holdings_csv(CLEAN)
    bp.hazards.append(Hazard("FH-INFO", "informational only", blocking=False))
    assert check(bp).ok


def test_every_blocking_hazard_is_reported_not_just_the_first():
    """A user fixing one blocker at a time is a bad experience; list them all."""
    bp = from_holdings_csv(CLEAN)
    bp.hazards.append(Hazard("FH-ONE", "first", blocking=True))
    bp.hazards.append(Hazard("FH-TWO", "second", blocking=True))
    res = check(bp)
    joined = " ".join(res.reasons)
    assert "FH-ONE" in joined and "FH-TWO" in joined


# ---------------------------------------------------------------------------
# Vocabulary coverage
# ---------------------------------------------------------------------------


def test_unmapped_asset_class_rejects_and_names_the_position():
    bp = from_holdings_csv(
        "symbol,quantity,price,asset_class\nX,1,100,Structured Widget\n"
    )
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("X" in t for t in res.unmapped_terms) or any("X" in r for r in res.reasons)


def test_position_with_no_asset_class_is_unmapped():
    bp = PortfolioBlueprint(source=SourceInfo("nc", "synthetic"))
    bp.positions = [Position("A", 100.0, 10.0, raw_asset_class="", primitive="")]
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("no asset class" in t for t in res.unmapped_terms)


def test_partial_mapping_is_admitted_but_recorded():
    """
    An ETF is a wrapper, not an exposure. That is a PARTIAL mapping: usable, and
    flagged on the certificate so an auditor sees it.
    """
    bp = from_holdings_csv("symbol,quantity,price,asset_class\nVWO,100,42,ETF\n")
    res = check(bp)
    assert res.ok
    assert res.partial_terms
    assert any("VWO" in t for t in res.partial_terms)


def test_partial_terms_generate_an_audit_reason_when_admitted():
    bp = _with_risk(from_holdings_csv("symbol,quantity,price,asset_class\nVWO,100,42,ETF\n"))
    res = check(bp)
    assert res.verdict == Verdict.ADMITTED
    assert any("PARTIAL" in r for r in res.reasons)


# ---------------------------------------------------------------------------
# Declared intent
# ---------------------------------------------------------------------------


def test_ambiguous_declared_intent_rejects():
    bp = from_holdings_csv(CLEAN)
    bp.hazards.clear()  # isolate the intent path from the hazard path
    bp.declared.append(
        DeclaredIntent(
            "minimize risk", "objective", "", MappingConfidence.UNKNOWN,
            notes="variance? vol? VaR?",
        )
    )
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("ambiguous" in r.lower() for r in res.reasons)
    assert any("variance? vol? VaR?" in r for r in res.reasons)


def test_exact_declared_intent_is_admitted():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Long only and fully invested.")
    assert check(bp).ok


# ---------------------------------------------------------------------------
# Risk model conventions
# ---------------------------------------------------------------------------


def test_no_risk_model_degrades_rather_than_rejecting():
    res = check(from_holdings_csv(CLEAN))
    assert res.verdict == Verdict.DEGRADED
    assert res.ok
    assert "VAR_SAMPLE" not in res.available_objectives
    assert {"MEAN_ARITH", "HHI", "GROUP_EXPOSURE", "FEASIBILITY"} <= res.available_objectives


def test_degraded_verdict_explains_what_became_unavailable():
    res = check(from_holdings_csv(CLEAN))
    assert any("Second-moment objectives" in r for r in res.reasons)


def test_unknown_return_convention_rejects_and_names_it():
    bp = _with_risk(from_holdings_csv(CLEAN), convention=ReturnConvention.UNKNOWN)
    bp.hazards = [h for h in bp.hazards if h.code != "FH-RETCONV"]  # isolate the path
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("return_convention" in r for r in res.reasons)


def test_unknown_periodicity_rejects_and_names_it():
    bp = _with_risk(from_holdings_csv(CLEAN), periodicity=Periodicity.UNKNOWN)
    bp.hazards = [h for h in bp.hazards if h.code != "FH-PERIOD"]
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("periodicity" in r for r in res.reasons)


def test_both_conventions_missing_are_reported_together():
    bp = _with_risk(
        from_holdings_csv(CLEAN),
        convention=ReturnConvention.UNKNOWN,
        periodicity=Periodicity.UNKNOWN,
    )
    bp.hazards = [h for h in bp.hazards if h.code not in ("FH-RETCONV", "FH-PERIOD")]
    res = check(bp)
    joined = " ".join(res.reasons)
    assert "return_convention" in joined and "periodicity" in joined


def test_risk_model_covering_fewer_assets_than_the_book_rejects():
    """
    w'Sigma w over a subset is not the portfolio's variance. This is the same class
    of error as FIN-ARITY downstream, caught earlier.
    """
    bp = from_holdings_csv(CLEAN)
    bp.risk_model = RiskModel(
        asset_order=("AAPL", "MSFT"),
        covariance=((0.04, 0.01), (0.01, 0.09)),
        expected_returns=(0.001, 0.002),
        periodicity=Periodicity.DAILY,
        return_convention=ReturnConvention.ARITHMETIC,
        n_observations=200,
    )
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("covers 2 assets but the book holds 3" in r for r in res.reasons)


def test_full_risk_model_admits_with_second_moment_objectives():
    res = check(_with_risk(from_holdings_csv(CLEAN)))
    assert res.verdict == Verdict.ADMITTED
    assert {"VAR_SAMPLE", "VOL_SAMPLE", "MEAN_VARIANCE_UTILITY"} <= res.available_objectives


def test_factor_loadings_unlock_the_factor_objective():
    bp = _with_risk(from_holdings_csv(CLEAN))
    rm = bp.risk_model
    bp.risk_model = RiskModel(
        asset_order=rm.asset_order,
        covariance=rm.covariance,
        expected_returns=rm.expected_returns,
        periodicity=rm.periodicity,
        return_convention=rm.return_convention,
        n_observations=rm.n_observations,
        factor_loadings=((1.0, 0.2), (0.9, -0.1), (0.2, 0.5)),
        factor_names=("MKT", "SMB"),
    )
    assert "FACTOR_EXPOSURE" in check(bp).available_objectives


def test_no_factor_loadings_means_no_factor_objective():
    assert "FACTOR_EXPOSURE" not in check(_with_risk(from_holdings_csv(CLEAN))).available_objectives


# ---------------------------------------------------------------------------
# Rejection ordering -- the first blocker should be the most actionable
# ---------------------------------------------------------------------------


def test_structural_failure_short_circuits_before_vocabulary():
    """
    An empty book should report "no positions", not a list of unmapped terms it
    could not have produced. Ordering the checks by actionability matters.
    """
    bp = PortfolioBlueprint(source=SourceInfo("empty", "synthetic"))
    res = check(bp)
    assert len(res.reasons) == 1
    assert "No positions" in res.reasons[0]


def test_hazards_short_circuit_before_convention_checks():
    bp = _with_risk(from_holdings_csv(CLEAN))
    bp.hazards.append(Hazard("FH-BLOCK", "blocking", blocking=True))
    res = check(bp)
    assert all("periodicity" not in r for r in res.reasons)
    assert any("FH-BLOCK" in r for r in res.reasons)


# ---------------------------------------------------------------------------
# CheckResult
# ---------------------------------------------------------------------------


def test_check_result_serializes():
    d = check(_with_risk(from_holdings_csv(CLEAN))).to_dict()
    assert d["verdict"] == "admitted"
    assert isinstance(d["available_objectives"], list)
    assert d["available_objectives"] == sorted(d["available_objectives"])


def test_ok_is_true_for_admitted_and_degraded_only():
    assert CheckResult(Verdict.ADMITTED).ok
    assert CheckResult(Verdict.DEGRADED).ok
    assert not CheckResult(Verdict.REJECTED).ok


def test_checker_is_a_pure_function_of_the_blueprint():
    """Repeated checks must not mutate the blueprint or drift."""
    bp = _with_risk(from_holdings_csv(CLEAN))
    before = bp.content_hash()
    a, b = AdmissionChecker().check(bp), AdmissionChecker().check(bp)
    assert a.verdict == b.verdict
    assert a.reasons == b.reasons
    assert bp.content_hash() == before
