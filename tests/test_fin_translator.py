"""
The deterministic translator.

Two classes of test here.

**Coverage of every mandate primitive.** Each `_constraint_from` branch emits a
different algebraic object, and several were previously unreached by any test --
including the mean-variance-with-lambda path, which turned out to emit a
dimensionally invalid objective that could never verify. Untested branches in a
translator are where silent wrongness lives.

**Disclosure.** The translator is allowed to add things the mandate did not say
(a budget constraint) and to substitute one objective for another (minimum
variance for mean-variance when lambda is absent). Every such act must land in
`assumptions`. A translator that quietly improves its input is a translator whose
output no longer corresponds to the source, which is the failure the whole
project is organized against.
"""

from __future__ import annotations

import math

import pytest

from fin.algebra import BinOp, Const, Dim, Dot, Norm, Op, Quad, Rel, Sense, Sqrt
from fin.checker import Verdict
from fin.extractors import from_holdings_csv, from_mandate_text, from_returns_panel
from fin.ir import DeclaredIntent, MappingConfidence, Periodicity, ReturnConvention
from fin.translator import DeterministicTranslator, TranslationError, translate
from fin.verifier import verify

CSV = """symbol,quantity,price,asset_class,sector
AAPL,100,190.00,common stock,Technology
MSFT,50,410.00,common stock,Technology
IEF,200,95.00,treasury,Government
"""


def _returns(symbols, n=250):
    return {
        s: [0.01 * math.sin(t * (0.2 + 0.07 * k) + k) for t in range(n)]
        for k, s in enumerate(symbols)
    }


def _book(mandate="", with_risk=True):
    bp = from_holdings_csv(CSV, name="book")
    if mandate:
        bp = from_mandate_text(bp, mandate)
    if with_risk:
        bp = from_returns_panel(
            bp,
            _returns(bp.symbols),
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
        )
    return bp


def _labels(prog):
    return {c.label for c in prog.constraints}


def _constraint(prog, label):
    return next(c for c in prog.constraints if c.label == label)


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def test_rejected_blueprint_raises_with_the_checker_reason():
    bp = from_holdings_csv("symbol,quantity,price,asset_class\nX,1,100,Widgets\n")
    with pytest.raises(TranslationError) as e:
        translate(bp)
    assert "Phi entry" in str(e.value) or "guess" in str(e.value)


def test_translate_returns_the_check_result():
    _, res = translate(_book("Long only."))
    assert res.verdict in (Verdict.ADMITTED, Verdict.DEGRADED)


# ---------------------------------------------------------------------------
# Parameter binding
# ---------------------------------------------------------------------------


def test_asset_ordering_is_fixed_and_threaded_everywhere():
    """Index i must mean the same instrument in w, mu, Sigma and every indicator."""
    bp = _book("Long only.")
    prog, _ = translate(bp)
    assert prog.asset_order == tuple(bp.symbols)
    assert len(prog.param_values["mu"]) == len(prog.asset_order)
    assert len(prog.param_values["w_current"]) == len(prog.asset_order)
    for i, sym in enumerate(prog.asset_order):
        assert abs(prog.param_values["w_current"][i] - bp.weights()[sym]) < 1e-15


def test_risk_model_parameters_are_bound_when_present():
    prog, _ = translate(_book("Long only."))
    assert "mu" in prog.params and "Sigma" in prog.params
    assert len(prog.param_values["Sigma"]) == prog.n_assets


def test_risk_model_parameters_are_absent_without_history():
    prog, _ = translate(_book("Long only.", with_risk=False))
    assert "Sigma" not in prog.params
    assert "w_current" in prog.params  # always emitted as a reference point


def test_sample_estimate_provenance_is_disclosed():
    prog, _ = translate(_book("Long only."))
    assert any("sample estimates over 250 daily" in a for a in prog.assumptions)
    assert any("estimation error" in a for a in prog.assumptions)


# ---------------------------------------------------------------------------
# Constraint primitives -- one test per branch
# ---------------------------------------------------------------------------


def test_long_only_emits_a_lower_weight_bound():
    prog, _ = translate(_book("Long only."))
    c = _constraint(prog, "long_only")
    assert c.rel == Rel.GE and c.rhs.value == 0.0


def test_fully_invested_emits_a_budget_equality():
    prog, _ = translate(_book("Fully invested."))
    c = _constraint(prog, "budget")
    assert c.rel == Rel.EQ and c.rhs.value == 1.0
    assert isinstance(c.expr, Dot)


def test_market_neutral_emits_a_zero_net_exposure():
    prog, _ = translate(_book("Market neutral."))
    c = _constraint(prog, "net_exposure")
    assert c.rel == Rel.EQ and c.rhs.value == 0.0


def test_position_cap_emits_an_upper_weight_bound():
    prog, _ = translate(_book("Maximum position of 20%."))
    c = _constraint(prog, "position_cap")
    assert c.rel == Rel.LE and abs(c.rhs.value - 0.20) < 1e-12


def test_group_cap_emits_an_indicator_dot_product():
    prog, _ = translate(_book("Keep Technology under 30%."))
    c = _constraint(prog, "technology_cap")
    assert c.rel == Rel.LE and abs(c.rhs.value - 0.30) < 1e-12
    ind = prog.param_values["g_technology"]
    assert ind == [1.0, 1.0, 0.0]  # AAPL, MSFT tech; IEF not


def test_group_floor_emits_a_lower_bound():
    prog, _ = translate(_book("At least 15% in Government."))
    c = _constraint(prog, "government_floor")
    assert c.rel == Rel.GE and abs(c.rhs.value - 0.15) < 1e-12


def test_turnover_emits_an_l1_norm_constraint():
    bp = _book()
    bp.declared.append(
        DeclaredIntent(
            "turnover under 10%", "constraint", "TURNOVER_L1",
            MappingConfidence.PARTIAL, {"upper": 0.10},
        )
    )
    prog, _ = translate(bp)
    c = _constraint(prog, "turnover")
    assert isinstance(c.expr, Norm) and c.expr.p == 1
    assert abs(c.rhs.value - 0.10) < 1e-12


def test_turnover_without_a_bound_emits_nothing():
    bp = _book()
    bp.declared.append(
        DeclaredIntent("turnover", "constraint", "TURNOVER_L1", MappingConfidence.PARTIAL, {})
    )
    prog, _ = translate(bp)
    assert "turnover" not in _labels(prog)


def test_diversification_without_a_number_emits_nothing_and_says_why():
    """Picking a concentration threshold the mandate did not state is fabrication."""
    prog, _ = translate(_book("The portfolio should be diversified."))
    assert not any(c.label == "hhi" for c in prog.constraints)
    assert any("underspecified" in a for a in prog.assumptions)
    assert any("fabrication" in a for a in prog.assumptions)


def test_group_naming_a_sector_not_in_the_book_refuses_translation():
    """The old behaviour dropped the constraint and disclosed it in assumptions,
    which certified a weaker program than the mandate. Now it refuses."""
    with pytest.raises(TranslationError, match="matches no position"):
        translate(_book("Keep Utilities under 10%."))


def test_multiple_constraints_from_one_mandate():
    prog, _ = translate(
        _book("Long only and fully invested. Keep Technology under 40%. "
              "At least 10% in Government.")
    )
    assert {"long_only", "budget", "technology_cap", "government_floor"} <= _labels(prog)


def test_constraints_carry_their_provenance():
    prog, _ = translate(_book("Long only."))
    assert _constraint(prog, "long_only").provenance


# ---------------------------------------------------------------------------
# The implied budget -- an addition, therefore a disclosure
# ---------------------------------------------------------------------------


def test_budget_is_added_when_absent():
    prog, _ = translate(_book("Long only."))
    assert "budget" in _labels(prog)


def test_added_budget_is_disclosed_as_an_assumption():
    prog, _ = translate(_book("Long only."))
    assert any("No budget constraint was declared" in a for a in prog.assumptions)
    assert any("not an extraction" in a for a in prog.assumptions)


def test_declared_budget_is_not_duplicated():
    prog, _ = translate(_book("Fully invested."))
    assert sum(1 for c in prog.constraints if c.label == "budget") == 1
    assert not any("No budget constraint was declared" in a for a in prog.assumptions)


# ---------------------------------------------------------------------------
# Objectives -- one test per branch
# ---------------------------------------------------------------------------


def _with_objective(primitive, confidence=MappingConfidence.EXACT, with_risk=True):
    bp = _book("Long only and fully invested.", with_risk=with_risk)
    bp.declared.append(DeclaredIntent(primitive, "objective", primitive, confidence, {}))
    return bp


def test_minimum_variance_objective():
    prog, _ = translate(_with_objective("VAR_SAMPLE"))
    assert prog.objective.label == "minimum_variance"
    assert prog.objective.sense == Sense.MINIMIZE
    assert isinstance(prog.objective.expr, Quad)


def test_default_objective_is_minimum_variance_when_risk_is_available():
    prog, _ = translate(_book("Long only."))
    assert prog.objective.label == "minimum_variance"
    assert any("canonical objective requiring no preference parameter" in a
               for a in prog.assumptions)


def test_expected_return_objective():
    prog, _ = translate(_with_objective("MEAN_ARITH"))
    assert prog.objective.label == "expected_return"
    assert prog.objective.sense == Sense.MAXIMIZE
    assert isinstance(prog.objective.expr, Dot)


def test_sharpe_objective_is_a_ratio_and_discloses_non_convexity():
    prog, _ = translate(_with_objective("SHARPE_EXCESS", MappingConfidence.PARTIAL))
    assert prog.objective.label == "sharpe"
    assert isinstance(prog.objective.expr, BinOp)
    assert prog.objective.expr.op == Op.DIV
    assert any("non-convex" in a for a in prog.assumptions)


def test_turnover_objective():
    prog, _ = translate(_with_objective("TURNOVER_L1", MappingConfidence.PARTIAL))
    assert prog.objective.label == "min_turnover"
    assert prog.objective.sense == Sense.MINIMIZE
    assert isinstance(prog.objective.expr, Norm)


def test_mean_variance_with_lambda_is_dimensionally_valid():
    """
    Regression test for a real defect. Typing lambda as SCALAR makes the objective
    RATE - VARIANCE, which is ill-formed and can never pass the DIM gate. Lambda
    carries units of RATE/VARIANCE.
    """
    prog, _ = translate(
        _with_objective("MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL),
        risk_aversion=3.0,
    )
    assert prog.objective.label == "mean_variance_utility"
    assert prog.objective.expr.dim() == Dim.RATE
    cert = verify(prog)
    assert cert.verified, [g.to_dict() for g in cert.failures()]


def test_mean_variance_lambda_is_typed_and_disclosed():
    prog, _ = translate(
        _with_objective("MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL),
        risk_aversion=2.5,
    )
    penalty = prog.objective.expr.right.left
    assert penalty.dim() == Dim.RATE_PER_VARIANCE
    assert abs(penalty.value - 1.25) < 1e-12  # lambda / 2
    assert any("RATE/VARIANCE" in a for a in prog.assumptions)
    assert any("not a free" in a for a in prog.assumptions)


def test_mean_variance_without_lambda_is_refused():
    """
    Defaulting lambda to 1.0 would assert an unexamined risk preference.
    """
    with pytest.raises(TranslationError, match="risk-aversion"):
        translate(_with_objective("MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL))


def test_objective_requiring_risk_without_a_model_is_refused():
    with pytest.raises(TranslationError, match="requires a risk model"):
        translate(_with_objective("VAR_SAMPLE", with_risk=False))


def test_no_objective_and_no_risk_model_gives_a_feasibility_program():
    prog, _ = translate(_book("Long only.", with_risk=False))
    assert prog.objective is None
    assert prog.constraints


def test_objectives_carry_their_provenance():
    prog, _ = translate(_book("Long only. Minimize portfolio variance."))
    assert prog.objective.provenance


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_translation_is_byte_identical_across_runs():
    a, _ = translate(_book("Long only and fully invested. Minimize portfolio variance."))
    b, _ = translate(_book("Long only and fully invested. Minimize portfolio variance."))
    assert a.canonical_form() == b.canonical_form()
    assert a.content_hash() == b.content_hash()


def test_mandate_clause_order_does_not_change_the_program():
    a, _ = translate(_book("Long only. Fully invested."))
    b, _ = translate(_book("Fully invested. Long only."))
    assert a.canonical_form() == b.canonical_form()


def test_risk_aversion_changes_the_program_hash():
    a, _ = translate(
        _with_objective("MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL), risk_aversion=1.0
    )
    b, _ = translate(
        _with_objective("MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL), risk_aversion=5.0
    )
    assert a.content_hash() != b.content_hash()


def test_translator_does_not_mutate_the_blueprint():
    bp = _book("Long only and fully invested.")
    before = bp.content_hash()
    translate(bp)
    translate(bp)
    assert bp.content_hash() == before


def test_metadata_links_the_program_to_its_blueprint():
    bp = _book("Long only.")
    prog, _ = translate(bp)
    assert prog.metadata["blueprint_hash"] == bp.content_hash()
    assert prog.metadata["source"] == "book"
    assert prog.metadata["verdict"] in ("admitted", "degraded")


# ---------------------------------------------------------------------------
# Indicator construction
# ---------------------------------------------------------------------------


def test_indicator_matches_on_sector():
    prog, _ = translate(_book("Keep Technology under 50%."))
    assert prog.param_values["g_technology"] == [1.0, 1.0, 0.0]


def test_indicator_matches_on_asset_primitive():
    prog, _ = translate(_book("Keep equity under 80%."))
    assert prog.param_values["g_equity"] == [1.0, 1.0, 0.0]


def test_indicator_is_case_insensitive():
    a, _ = translate(_book("Keep TECHNOLOGY under 50%."))
    b, _ = translate(_book("Keep technology under 50%."))
    assert a.param_values["g_technology"] == b.param_values["g_technology"]


def test_indicator_refuses_substring_near_miss():
    """'tech' must NOT silently match sector 'Technology'.

    Substring matching made the constrained set depend on accidental string
    containment: 'tech' matched 'Technology', 'stock' matched every raw class
    'common stock'. A near-miss is a refusal with the real group names listed,
    not a guess."""
    with pytest.raises(TranslationError, match="Technology"):
        translate(_book("Keep tech under 50%."))


def test_indicator_refusal_lists_known_groups():
    with pytest.raises(TranslationError) as e:
        translate(_book("Keep utilities under 10%."))
    msg = str(e.value)
    assert "Technology" in msg and "Government" in msg


def test_indicator_does_not_match_on_raw_class_substring():
    """Group 'stock' must not match positions via raw class 'common stock'."""
    with pytest.raises(TranslationError, match="matches no position"):
        translate(_book("Keep stock under 50%."))


# ---------------------------------------------------------------------------
# End-to-end verification of emitted programs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mandate",
    [
        "Long only and fully invested.",
        "Long only and fully invested. Minimize portfolio variance.",
        "Long only and fully invested. Keep Technology under 60%.",
        "Long only and fully invested. At least 5% in Government.",
        "Market neutral.",
    ],
)
def test_emitted_programs_verify(mandate):
    bp = _book(mandate)
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert cert.verified, [g.to_dict() for g in cert.failures()]


def test_contradictory_mandate_translates_but_fails_feasibility():
    """Translation succeeds; the gate is what catches the contradiction."""
    bp = _book("Long only and fully invested. Maximum position of 20%.")
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert not cert.verified
    assert any(g.code == "FEAS" and not g.passed for g in cert.gates)
