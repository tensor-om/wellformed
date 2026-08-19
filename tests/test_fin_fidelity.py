"""
Mandate and data fidelity -- nothing the user said may silently vanish.

The defects these tests lock out share one shape: input that states policy or
carries information was dropped without trace, and the pipeline then certified a
program that was weaker than (or different from) what the user asked for.

  1. A mandate fragment matching no intent rule was ignored entirely --
     "Technology exposure must not exceed 30%" produced no constraint, no hazard,
     and a verified certificate for an unconstrained program.
  2. A group constraint whose group matched no position was omitted into
     `assumptions`, so a typo in a sector name deleted a compliance limit.
  3. A non-positive price got an invented 0.0 return, corrupting the covariance
     while looking like a real observation.
"""

from __future__ import annotations

import pytest

from fin.checker import Verdict, check
from fin.demo import CLEAN_CSV, _synthetic_returns
from fin.extractors import (
    _to_returns,
    from_holdings_csv,
    from_mandate_text,
    from_returns_panel,
)
from fin.ir import Periodicity, ReturnConvention
from fin.pipeline import run
from fin.translator import TranslationError, translate

CSV = """symbol,quantity,price,asset_class,sector
A,100,50.00,common stock,Technology
B,100,60.00,treasury,Government
"""


def _codes(bp):
    return {h.code for h in bp.hazards}


# ---------------------------------------------------------------------------
# 1. Unparsed mandate fragments block
# ---------------------------------------------------------------------------


def test_unparsed_mandate_fragment_is_a_blocking_hazard():
    """The review repro: this phrasing matches no intent rule. It used to vanish."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Technology exposure must not exceed 30%")
    assert "FH-UNPARSED" in _codes(bp)
    assert check(bp).verdict == Verdict.REJECTED


def test_covered_vocabulary_still_parses_without_hazard():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(
        bp, "Long only and fully invested. Keep Technology under 30%."
    )
    assert "FH-UNPARSED" not in _codes(bp)
    assert check(bp).ok


def test_copula_is_is_grammar_not_unparsed_policy():
    """Demo Case A: grammar residue ('is') must not block a well-posed mandate."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(
        bp,
        "The portfolio is long only and fully invested. "
        "Keep Technology under 40%. At least 10% in Government. "
        "Minimize portfolio variance.",
    )
    assert "FH-UNPARSED" not in _codes(bp)
    assert "FH-GRAMMAR" in _codes(bp)
    assert check(bp).ok


def test_grammar_only_residue_is_nonblocking_fh_grammar():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "The portfolio is long only and fully invested.")
    grammar = [h for h in bp.hazards if h.code == "FH-GRAMMAR"]
    assert grammar
    assert all(not h.blocking for h in grammar)
    assert "FH-UNPARSED" not in _codes(bp)


def test_connective_and_is_not_recorded_as_grammar():
    """'Long only and fully invested' leftover 'and' is clause glue, not an audit fact."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Long only and fully invested.")
    assert "FH-GRAMMAR" not in _codes(bp)
    assert "FH-UNPARSED" not in _codes(bp)
    assert {d.primitive for d in bp.declared} == {"WEIGHT_BOX", "WEIGHT_SUM"}


def test_numeric_residue_is_unparsed_not_grammar():
    """A bare quantity is policy residue, not English grammar."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Long only. 30.")
    assert "FH-UNPARSED" in _codes(bp)
    assert "FH-GRAMMAR" not in _codes(bp)
    assert check(bp).verdict == Verdict.REJECTED
    unparsed = [h for h in bp.hazards if h.code == "FH-UNPARSED"]
    assert any("30" in h.subject for h in unparsed)


def test_decimal_percent_cap_is_not_split_on_dot():
    """12.5% must stay one fragment; splitting on the decimal dot broke caps."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Keep Technology under 12.5%. Long only.")
    assert "FH-UNPARSED" not in _codes(bp)
    assert "FH-GRAMMAR" not in _codes(bp)
    groups = [d for d in bp.declared if d.primitive == "GROUP_EXPOSURE"]
    assert len(groups) == 1
    assert groups[0].params["group"] == "technology"
    assert groups[0].params["upper"] == pytest.approx(0.125)


def test_demo_case_a_is_admitted_and_verified():
    """The documented Case A path: copula 'is' must not reject a well-posed mandate."""
    symbols = ["AAPL", "MSFT", "JNJ", "XOM", "IEF", "CASH"]
    result = run(
        holdings_csv=CLEAN_CSV,
        mandate=(
            "The portfolio is long only and fully invested. "
            "Keep Technology under 40%. At least 10% in Government. "
            "Minimize portfolio variance."
        ),
        returns=_synthetic_returns(symbols),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        name="balanced_book",
    )
    assert "FH-UNPARSED" not in {h.code for h in result.blueprint.hazards}
    assert result.ok
    assert result.certificate is not None and result.certificate.verified


def test_mandate_paraphrases_admit_and_emit_same_structure():
    """English surface form must not block admission or change program structure."""
    shared = (
        "Keep Technology under 40%. At least 10% in Government. "
        "Minimize portfolio variance."
    )
    mandates = [
        f"Long only and fully invested. {shared}",
        f"The portfolio is long only and fully invested. {shared}",
        f"The portfolio must be long only and fully invested. {shared}",
        f"We are long only and fully invested. {shared}",
        f"Portfolio will be long only and fully invested. {shared}",
        f"Please keep Technology under 40%. At least 10% in Government. "
        f"Minimize portfolio variance. Long only and fully invested.",
        f"Long only, and fully invested. {shared}",
        f"Long only, fully invested, keep technology under 40%. "
        f"at least 10% in government. minimize portfolio variance.",
    ]
    symbols = ["AAPL", "MSFT", "JNJ", "XOM", "IEF", "CASH"]
    returns = _synthetic_returns(symbols)
    structures: set[tuple[str, tuple[str, ...]]] = set()
    for mandate in mandates:
        result = run(
            holdings_csv=CLEAN_CSV,
            mandate=mandate,
            returns=returns,
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
            name="balanced_book",
        )
        assert result.program is not None, mandate
        assert "FH-UNPARSED" not in {h.code for h in result.blueprint.hazards}, mandate
        assert result.ok, mandate
        obj = result.program.objective.label if result.program.objective else ""
        labels = tuple(sorted(c.label for c in result.program.constraints))
        structures.add((obj, labels))
    assert len(structures) == 1


def test_mixed_mandate_blocks_on_the_unparsed_clause():
    """One parseable clause does not excuse an unparseable one in the same text."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Long only. Hedge duration with futures overlays.")
    assert "FH-UNPARSED" in _codes(bp)
    assert check(bp).verdict == Verdict.REJECTED
    # The parseable clause was still recorded.
    assert any(d.primitive == "WEIGHT_BOX" for d in bp.declared)


def test_ambiguous_word_still_blocks_as_ambiguous_not_unparsed():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Minimize risk.")
    assert "FH-AMBIG" in _codes(bp)
    assert "FH-UNPARSED" not in _codes(bp)


def test_empty_mandate_is_a_no_op():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "")
    assert not bp.hazards or "FH-UNPARSED" not in _codes(bp)


# ---------------------------------------------------------------------------
# 2. Unmatched group constraints refuse translation
# ---------------------------------------------------------------------------


def test_unmatched_group_constraint_refuses_translation():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Keep Utilities under 10%.")
    with pytest.raises(TranslationError, match="matches no position"):
        translate(bp)


def test_matched_group_constraint_still_translates():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Keep Technology under 30%.")
    prog, _ = translate(bp)
    assert any(c.label == "technology_cap" for c in prog.constraints)


# ---------------------------------------------------------------------------
# 3. Prices that cannot yield returns block
# ---------------------------------------------------------------------------


def test_nonpositive_price_is_a_blocking_hazard():
    bp = from_holdings_csv(CSV)
    bp = from_returns_panel(
        bp,
        {"A": [100.0, 0.0, 101.0], "B": [50.0, 51.0, 52.0]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        are_prices=True,
    )
    assert "FH-BADPRICE" in _codes(bp)
    assert bp.risk_model is None
    assert check(bp).verdict == Verdict.REJECTED


def test_nan_price_is_a_blocking_hazard():
    bp = from_holdings_csv(CSV)
    bp = from_returns_panel(
        bp,
        {"A": [100.0, float("nan"), 101.0], "B": [50.0, 51.0, 52.0]},
        convention=ReturnConvention.LOG,
        periodicity=Periodicity.DAILY,
        are_prices=True,
    )
    assert "FH-BADPRICE" in _codes(bp)
    assert bp.risk_model is None


def test_valid_prices_still_build_a_risk_model():
    bp = from_holdings_csv(CSV)
    bp = from_returns_panel(
        bp,
        {"A": [100.0, 101.0, 99.0, 102.0], "B": [50.0, 51.0, 50.5, 50.0]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        are_prices=True,
    )
    assert bp.risk_model is not None
    assert bp.risk_model.n_observations == 3


def test_to_returns_never_invents_a_zero_return():
    """The old code appended 0.0 for prev <= 0, indistinguishable from a real
    flat day. It must refuse instead (callers validate first)."""
    with pytest.raises(ValueError, match="undefined"):
        _to_returns([100.0, 0.0, 101.0], ReturnConvention.ARITHMETIC)
    with pytest.raises(ValueError, match="undefined"):
        _to_returns([0.0, 100.0], ReturnConvention.LOG)


# ---------------------------------------------------------------------------
# 4. Extraction bugs found by runtime debugging (session 47100d)
# ---------------------------------------------------------------------------


def test_unbalanced_paren_cell_is_refused_not_sign_flipped():
    """'(400' (truncated paren-negative) used to parse as POSITIVE 400 -- a
    short silently became a long. Unbalanced parens are unparseable; the row
    dies with FH-NOVAL instead."""
    from fin.extractors import _to_float

    assert _to_float("(400") is None
    assert _to_float("400)") is None
    assert _to_float("(400)") == -400.0  # balanced still parses as negative

    bp = from_holdings_csv(
        'symbol,quantity,price,asset_class\nXOM,"(400",114.30,common stock\n'
    )
    assert not bp.positions
    assert "FH-NOVAL" in _codes(bp)


def test_coupon_rate_column_is_not_an_fx_rate():
    """A 'rate' column (how bond files label the coupon) used to resolve as
    fx_rate and silently multiply every market value by the coupon."""
    bp = from_holdings_csv(
        "symbol,quantity,price,rate,asset_class\nT2034,250,96.50,4.25,corporate bond\n"
    )
    (pos,) = bp.positions
    assert pos.fx_rate_to_base == 1.0
    assert pos.market_value == pytest.approx(24_125.0)


def test_header_with_parenthesized_units_still_resolves():
    """'Market Value ($)' normalized to 'market value ' (trailing space) and the
    column silently vanished. Whitespace is now collapsed after punctuation
    removal."""
    bp = from_holdings_csv(
        "Ticker,Shares,Mark,Market Value ($),Type\n"
        "AAPL,100,190.00,19000.00,common stock\n"
    )
    (pos,) = bp.positions
    assert pos.market_value == pytest.approx(19_000.0)
    assert "FH-NOVAL" not in _codes(bp)


def test_mandate_comma_splits_only_before_and_or_then():
    """The comma-split lookahead was optional, so EVERY comma split its clause.
    'Keep Technology, Energy under 40%' must stay one (unparsed) fragment."""
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(bp, "Keep Technology, Energy under 40%. Long only.")
    unparsed = [h for h in bp.hazards if h.code == "FH-UNPARSED"]
    assert len(unparsed) == 1
    assert unparsed[0].blocking
    assert "technology" in unparsed[0].subject and "energy" in unparsed[0].subject
    # The comma-before-'and' split still works.
    bp2 = from_holdings_csv(CSV)
    bp2 = from_mandate_text(bp2, "Long only, and fully invested.")
    assert {d.primitive for d in bp2.declared} == {"WEIGHT_BOX", "WEIGHT_SUM"}


def test_repeated_intent_rules_and_unmatched_text_are_not_silently_dropped():
    bp = from_holdings_csv(CSV)
    bp = from_mandate_text(
        bp,
        "Keep Technology under 30% and keep Government under 40%. Long only and exclude tobacco.",
    )
    groups = [d.params["group"] for d in bp.declared if d.primitive == "GROUP_EXPOSURE"]
    assert groups == ["technology", "government"]
    assert "FH-UNPARSED" in _codes(bp)
    assert any(h.subject == "exclude tobacco" for h in bp.hazards)


def test_derivative_and_one_observation_risk_model_block_admission():
    derivative = from_holdings_csv(
        "symbol,quantity,price,asset_class\nOPT,1,10,option\n"
    )
    assert "FH-DERIV" in _codes(derivative)
    assert check(derivative).verdict == Verdict.REJECTED

    bp = from_holdings_csv(CSV)
    bp = from_returns_panel(
        bp,
        {"A": [0.01], "B": [0.02]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert "FH-EMPTYHIST" in _codes(bp)
    assert bp.risk_model is None


def test_undersampled_covariance_and_multiple_objectives_refuse():
    bp = from_holdings_csv(
        "symbol,quantity,price,asset_class\n"
        "A,1,10,common stock\nB,1,10,common stock\nC,1,10,treasury\n"
    )
    bp = from_returns_panel(
        bp,
        {"A": [0.01, 0.02], "B": [0.02, 0.01], "C": [0.00, 0.01]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert "FH-SMALLN" in _codes(bp)
    assert check(bp).verdict == Verdict.REJECTED

    objective_bp = from_holdings_csv(CSV)
    objective_bp = from_mandate_text(
        objective_bp, "Minimize portfolio variance. Maximize the sharpe."
    )
    with pytest.raises(TranslationError, match="multiple optimization objectives"):
        translate(objective_bp)


def test_malformed_json_is_a_structured_rejection():
    from fin.extractors import from_holdings_json

    bp = from_holdings_json("{not valid json")
    assert "FH-JSONPARSE" in _codes(bp)
    assert check(bp).verdict == Verdict.REJECTED
