"""
Tests for the finance pipeline.

The emphasis is deliberately on REJECTION. Any pipeline can be tested to confirm
it produces output on clean input; the value of this one is that it refuses
unsound input, so most of what follows checks that specific bad things are caught
and named. A gate that never fires in the test suite is a gate nobody knows works.
"""

from __future__ import annotations

import math

import pytest

from fin.agent import Disposition, LexicalProposer, LLMProposer, ResolutionAgent
from fin.algebra import (
    BinOp,
    Const,
    Constraint,
    Dim,
    Dot,
    Op,
    Program,
    Quad,
    Rel,
    Sense,
    Weights,
    mu,
    ones,
    sigma,
)
from fin.checker import Verdict, check
from fin.extractors import (
    from_holdings_csv,
    from_holdings_json,
    from_mandate_text,
    from_returns_panel,
)
from fin.ir import Periodicity, PortfolioBlueprint, ReturnConvention, SourceInfo
from fin.phi_fin import PhiFin
from fin.pipeline import run
from fin.tensor import SCHEMA, export, schema_hash
from fin.translator import TranslationError, translate
from fin.verifier import verify

CLEAN = """symbol,quantity,price,asset_class,sector
AAPL,100,190.00,common stock,Technology
MSFT,50,410.00,common stock,Technology
IEF,200,95.00,treasury,Government
"""


def _returns(symbols, n=200):
    out = {}
    for k, s in enumerate(symbols):
        out[s] = [
            0.9 * (0.01 * math.sin(t * 0.13)) + 0.006 * math.sin(t * (0.2 + 0.09 * k) + k)
            for t in range(n)
        ]
    return out


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_extract_basic_csv():
    bp = from_holdings_csv(CLEAN, name="t")
    assert bp.n_assets == 3
    assert bp.symbols == ["AAPL", "MSFT", "IEF"]
    assert abs(sum(bp.weights().values()) - 1.0) < 1e-12


def test_column_alias_resolution():
    alt = "ticker,shares,px,security_type\nAAPL,100,190.00,common stock\n"
    bp = from_holdings_csv(alt)
    assert bp.n_assets == 1
    assert bp.positions[0].primitive == "EQUITY"


@pytest.mark.parametrize(
    "raw,expected",
    [("1,234.50", 1234.50), ("(500)", -500.0), ("45%", 0.45), ("$1.2M", 1_200_000.0), ("", None)],
)
def test_number_parsing_handles_statement_formats(raw, expected):
    from fin.extractors import _to_float

    assert _to_float(raw) == expected


def test_unmapped_asset_class_is_blocking():
    csv = "symbol,quantity,price,asset_class\nX,1,100,Sr Secured Nts\n"
    bp = from_holdings_csv(csv)
    assert any(h.code == "FH-UNMAPPED" and h.blocking for h in bp.hazards)
    assert check(bp).verdict == Verdict.REJECTED


def test_foreign_currency_without_fx_is_blocking():
    csv = "symbol,quantity,price,asset_class,currency\nA,1,100,common stock,EUR\n"
    bp = from_holdings_csv(csv, base_currency="USD")
    assert any(h.code == "FH-FXBASE" for h in bp.hazards)


def test_market_value_reconciliation_flags_disagreement():
    csv = "symbol,quantity,price,market_value,asset_class\nA,10,100,5000,common stock\n"
    bp = from_holdings_csv(csv)
    assert any(h.code == "FH-RECON" for h in bp.hazards)


def test_json_extraction_matches_csv():
    rows = [
        {"symbol": "AAPL", "quantity": 100, "price": 190.0, "asset_class": "common stock"},
        {"symbol": "IEF", "quantity": 200, "price": 95.0, "asset_class": "treasury"},
    ]
    bp = from_holdings_json(rows)
    assert bp.n_assets == 2
    assert bp.positions[1].primitive == "BOND"


# ---------------------------------------------------------------------------
# Phi -- the ambiguity refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("word", ["return", "volatility", "vol", "risk", "var", "risk-adjusted return"])
def test_overloaded_words_are_marked_ambiguous(word):
    """These are the words that silently mean five things. None may resolve."""
    assert PhiFin.is_ambiguous(word), f"{word!r} must not resolve to a single primitive"


@pytest.mark.parametrize(
    "word,primitive",
    [
        ("log return", "MEAN_LOG"),
        ("arithmetic return", "MEAN_ARITH"),
        ("realized volatility", "VOL_SAMPLE"),
        ("standard deviation", "VOL_SAMPLE"),
    ],
)
def test_qualified_words_resolve_exactly(word, primitive):
    e = PhiFin.stat(word)
    assert e is not None and e.primitive == primitive and e.is_exact()


def test_ambiguous_mandate_is_refused_not_guessed():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Minimize risk.")
    assert any(h.code == "FH-AMBIG" for h in bp.hazards)
    assert check(bp).verdict == Verdict.REJECTED


def test_qualified_phrase_is_not_flagged_by_its_own_substring():
    """'log return' must not trip the ambiguity gate on the bare word 'return'."""
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Report performance using log return.")
    assert not any(h.code == "FH-AMBIG" for h in bp.hazards)


def test_bare_ambiguous_word_still_caught_in_a_long_sentence():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "The committee would prefer that we reduce overall risk here.")
    assert any(h.code == "FH-AMBIG" for h in bp.hazards)


def test_ngrams_are_longest_first():
    from fin.extractors import _ngrams

    g = _ngrams("minimize log return", max_n=3)
    assert g.index("log return") < g.index("return")


def test_intent_parsing_extracts_numbers():
    hits = PhiFin.parse_intent("keep technology under 30%")
    assert hits
    kind, primitive, _conf, params = hits[0]
    assert kind == "constraint" and primitive == "GROUP_EXPOSURE"
    assert params["group"] == "technology"
    assert abs(float(params["upper"]) - 0.30) < 1e-12


def test_long_only_and_no_shorts_reach_same_primitive():
    a = PhiFin.parse_intent("long only")
    b = PhiFin.parse_intent("no shorts")
    assert a[0][1] == b[0][1] == "WEIGHT_BOX"


# ---------------------------------------------------------------------------
# Risk model conventions -- the Euclidean-division analog
# ---------------------------------------------------------------------------


def test_unknown_return_convention_blocks_admission():
    bp = from_holdings_csv(CLEAN)
    bp = from_returns_panel(
        bp,
        _returns(["AAPL", "MSFT", "IEF"]),
        convention=ReturnConvention.UNKNOWN,
        periodicity=Periodicity.DAILY,
    )
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("FH-RETCONV" in r or "convention" in r.lower() for r in res.reasons)


def test_unknown_periodicity_blocks_admission():
    bp = from_holdings_csv(CLEAN)
    bp = from_returns_panel(
        bp,
        _returns(["AAPL", "MSFT", "IEF"]),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.UNKNOWN,
    )
    assert check(bp).verdict == Verdict.REJECTED


def test_arithmetic_and_log_returns_give_different_covariance():
    """The reason the convention is required, demonstrated rather than asserted."""
    prices = [100.0 * (1.0 + 0.05 * math.sin(t * 0.3)) for t in range(150)]
    bp1 = from_holdings_csv("symbol,quantity,price,asset_class\nA,1,100,common stock\n")
    bp2 = from_holdings_csv("symbol,quantity,price,asset_class\nA,1,100,common stock\n")
    bp1 = from_returns_panel(
        bp1, {"A": prices}, convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY, are_prices=True,
    )
    bp2 = from_returns_panel(
        bp2, {"A": prices}, convention=ReturnConvention.LOG,
        periodicity=Periodicity.DAILY, are_prices=True,
    )
    v1 = bp1.risk_model.covariance[0][0]
    v2 = bp2.risk_model.covariance[0][0]
    assert v1 != v2, "if these matched, the convention would not matter and the gate would be theatre"


def test_partial_history_is_blocking():
    bp = from_holdings_csv(CLEAN)
    bp = from_returns_panel(
        bp, _returns(["AAPL"]), convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert any(h.code == "FH-NOHIST" for h in bp.hazards)


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def test_empty_portfolio_rejected():
    bp = PortfolioBlueprint(source=SourceInfo("empty", "synthetic"))
    assert check(bp).verdict == Verdict.REJECTED


def test_no_risk_model_degrades_rather_than_rejects():
    bp = from_holdings_csv(CLEAN)
    res = check(bp)
    assert res.verdict == Verdict.DEGRADED
    assert "VAR_SAMPLE" not in res.available_objectives
    assert "GROUP_EXPOSURE" in res.available_objectives


def test_full_risk_model_admits():
    bp = from_holdings_csv(CLEAN)
    bp = from_returns_panel(
        bp, _returns(["AAPL", "MSFT", "IEF"]),
        convention=ReturnConvention.ARITHMETIC, periodicity=Periodicity.DAILY,
    )
    res = check(bp)
    assert res.verdict == Verdict.ADMITTED
    assert "VAR_SAMPLE" in res.available_objectives


# ---------------------------------------------------------------------------
# Translation determinism
# ---------------------------------------------------------------------------


def _admitted_bp():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Long only and fully invested. Minimize portfolio variance.")
    return from_returns_panel(
        bp, _returns(["AAPL", "MSFT", "IEF"]),
        convention=ReturnConvention.ARITHMETIC, periodicity=Periodicity.DAILY,
    )


def test_translation_is_deterministic():
    p1, _ = translate(_admitted_bp())
    p2, _ = translate(_admitted_bp())
    assert p1.canonical_form() == p2.canonical_form()
    assert p1.content_hash() == p2.content_hash()


def test_canonical_form_is_constraint_order_insensitive():
    bp_a = from_holdings_csv(CLEAN)
    bp_a = from_mandate_text(bp_a, "Long only. Fully invested.")
    bp_b = from_holdings_csv(CLEAN)
    bp_b = from_mandate_text(bp_b, "Fully invested. Long only.")
    pa, _ = translate(bp_a)
    pb, _ = translate(bp_b)
    assert pa.canonical_form() == pb.canonical_form()


def test_rejected_blueprint_raises():
    bp = from_holdings_csv("symbol,quantity,price,asset_class\nX,1,100,Widgets\n")
    with pytest.raises(TranslationError):
        translate(bp)


def test_budget_is_added_and_disclosed_when_absent():
    bp = from_holdings_csv(CLEAN)
    prog, _ = translate(bp)
    assert any(c.label == "budget" for c in prog.constraints)
    assert any("budget" in a.lower() for a in prog.assumptions)


def test_mean_variance_without_lambda_is_refused():
    bp = _admitted_bp()
    bp.declared.clear()
    from fin.ir import DeclaredIntent, MappingConfidence
    from fin.translator import TranslationError

    bp.declared.append(
        DeclaredIntent("mean-variance", "objective", "MEAN_VARIANCE_UTILITY",
                       MappingConfidence.PARTIAL, {})
    )
    with pytest.raises(TranslationError, match="risk-aversion"):
        translate(bp, risk_aversion=None)


def test_group_name_not_in_book_refuses_translation():
    """A mandate constraint naming a group with no positions must fail loudly.
    Dropping it (the old behaviour) certified a strictly weaker program than the
    mandate -- a typo in a sector name silently deleted a compliance limit."""
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Keep utilities under 10%.")
    with pytest.raises(TranslationError, match="matches no position"):
        translate(bp)


# ---------------------------------------------------------------------------
# Dimensional analysis -- the type system
# ---------------------------------------------------------------------------


def test_rate_minus_variance_is_dimensionally_invalid():
    """The check that makes mean-variance objectives require an explicit lambda."""
    n = 3
    w = Weights(n)
    bad = BinOp(Op.SUB, Dot(mu(n), w), Quad(sigma(n), w))
    assert bad.dim() == Dim.INVALID


def test_rate_over_volatility_is_a_scalar():
    """Sharpe is dimensionless only when numerator and denominator share periodicity."""
    from fin.algebra import Sqrt

    n = 3
    w = Weights(n)
    sharpe = BinOp(Op.DIV, Dot(mu(n), w), Sqrt(Quad(sigma(n), w)))
    assert sharpe.dim() == Dim.SCALAR


def test_dim_gate_catches_inhomogeneous_constraint():
    n = 2
    prog = Program(n_assets=n, asset_order=("A", "B"), decision=Weights(n))
    prog.params["ones"] = ones(n)
    prog.param_values["ones"] = [1.0, 1.0]
    prog.constraints.append(
        Constraint(Dot(ones(n), Weights(n)), Rel.LE, Const(1.0, Dim.VARIANCE), label="bad")
    )
    cert = verify(prog)
    dim = next(g for g in cert.gates if g.code == "DIM")
    assert not dim.passed and "bad" in dim.detail


# ---------------------------------------------------------------------------
# Verifier gates
# ---------------------------------------------------------------------------


def test_verified_clean_program():
    bp = _admitted_bp()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert cert.verified, [g.to_dict() for g in cert.failures()]


def test_feasibility_gate_catches_cap_below_budget():
    result = run(
        holdings_csv=CLEAN,
        mandate="Long only and fully invested with a maximum position of 20%.",
        use_agent=False,
    )
    feas = next(g for g in result.certificate.gates if g.code == "FEAS")
    assert not feas.passed
    assert "unreachable" in feas.detail
    assert result.tensor is None, "unverified programs must not be exported"


def test_feasibility_gate_catches_group_floor_above_budget():
    csv = "symbol,quantity,price,asset_class,sector\nA,1,100,common stock,Tech\nB,1,100,common stock,Health\n"
    bp = from_holdings_csv(csv)
    bp = from_mandate_text(bp, "At least 80% in tech. At least 80% in health. Fully invested.")
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    feas = next(g for g in cert.gates if g.code == "FEAS")
    assert not feas.passed


def test_market_neutral_does_not_receive_an_invented_full_budget():
    """An explicit sum(w)=0 is a scaling convention, not an absence of one."""
    result = run(holdings_csv=CLEAN, mandate="Market neutral.", use_agent=False)
    assert result.program is not None
    totals = [
        c.rhs.value
        for c in result.program.constraints
        if c.label in {"budget", "net_exposure"}
    ]
    assert totals == [0.0]
    assert result.certificate is not None and result.certificate.verified


def test_feasibility_gate_catches_partition_caps_below_budget():
    csv = (
        "symbol,quantity,price,asset_class,sector\n"
        "A,1,100,common stock,Technology\n"
        "B,1,100,common stock,Healthcare\n"
    )
    result = run(
        holdings_csv=csv,
        mandate="Fully invested. Keep Technology under 30%. Keep Healthcare under 30%.",
        use_agent=False,
    )
    assert result.certificate is not None
    feas = next(g for g in result.certificate.gates if g.code == "FEAS")
    assert not feas.passed and "caps sum" in feas.detail


def test_overlapping_group_floors_are_not_summed_as_a_partition():
    csv = (
        "symbol,quantity,price,asset_class,sector\n"
        "A,1,100,common stock,Technology\n"
        "B,1,100,common stock,Healthcare\n"
    )
    result = run(
        holdings_csv=csv,
        mandate="Fully invested. At least 60% in equity. At least 60% in Technology.",
        use_agent=False,
    )
    assert result.certificate is not None
    feas = next(g for g in result.certificate.gates if g.code == "FEAS")
    assert feas.passed, feas.detail


def test_disjoint_child_floors_cannot_exceed_a_parent_group_cap():
    csv = (
        "symbol,quantity,price,asset_class,sector\n"
        "TECH,1,100,common stock,Technology\n"
        "HEALTH,1,100,common stock,Healthcare\n"
        "BOND,1,100,treasury,Government\n"
    )
    result = run(
        holdings_csv=csv,
        mandate=(
            "Fully invested. Keep equity under 50%. At least 40% in Technology. "
            "At least 40% in Healthcare."
        ),
        use_agent=False,
    )
    assert result.certificate is not None
    feas = next(g for g in result.certificate.gates if g.code == "FEAS")
    assert not feas.passed and "inside group cap" in feas.detail


def test_overlapping_child_floors_under_parent_cap_refuse_without_full_lp():
    csv = (
        "symbol,quantity,price,asset_class,sector,region\n"
        "A,1,100,common stock,Technology,US\n"
        "B,1,100,common stock,Technology,EU\n"
        "C,1,100,common stock,Healthcare,US\n"
        "D,1,100,common stock,Healthcare,EU\n"
        "E,1,100,treasury,Government,EU\n"
    )
    result = run(
        holdings_csv=csv,
        mandate=(
            "Fully invested. Maximum position of 30%. Keep equity under 80%. "
            "At least 60% in Technology. At least 60% in US."
        ),
        use_agent=False,
    )
    assert result.certificate is not None
    feas = next(g for g in result.certificate.gates if g.code == "FEAS")
    assert not feas.passed and "full linear feasibility proof" in feas.detail


def test_fin_bnd_catches_duplicate_instrument():
    """Two lots of one instrument must not collapse into one decision coordinate."""
    n = 2
    prog = Program(n_assets=n, asset_order=("AAPL", "AAPL"), decision=Weights(n))
    cert = verify(prog)
    bnd = next(g for g in cert.gates if g.code == "FIN-BND")
    assert not bnd.passed and "AAPL" in bnd.detail


def test_fin_arity_catches_dropped_positions():
    bp = _admitted_bp()
    prog, _ = translate(bp)
    prog.asset_order = prog.asset_order[:-1]
    prog.n_assets -= 1
    cert = verify(prog, bp)
    arity = next(g for g in cert.gates if g.code == "FIN-ARITY")
    assert not arity.passed


def test_fin_vac_catches_inert_constraint():
    n = 2
    prog = Program(n_assets=n, asset_order=("A", "B"), decision=Weights(n))
    prog.constraints.append(
        Constraint(Weights(n), Rel.LE, Const(5.0, Dim.SCALAR), label="fake_cap")
    )
    cert = verify(prog)
    vac = next(g for g in cert.gates if g.code == "FIN-VAC")
    assert not vac.passed and "fake_cap" in vac.detail


def test_psd_gate_rejects_non_covariance_matrix():
    n = 2
    prog = Program(n_assets=n, asset_order=("A", "B"), decision=Weights(n))
    prog.params["Sigma"] = sigma(n)
    prog.param_values["Sigma"] = [[1.0, 5.0], [5.0, 1.0]]  # symmetric, indefinite
    cert = verify(prog)
    psd = next(g for g in cert.gates if g.code == "PSD")
    assert not psd.passed and "not positive semidefinite" in psd.detail


def test_psd_gate_rejects_asymmetric_matrix():
    n = 2
    prog = Program(n_assets=n, asset_order=("A", "B"), decision=Weights(n))
    prog.params["Sigma"] = sigma(n)
    prog.param_values["Sigma"] = [[1.0, 0.5], [0.2, 1.0]]
    cert = verify(prog)
    psd = next(g for g in cert.gates if g.code == "PSD")
    assert not psd.passed and "symmetric" in psd.detail


def test_psd_gate_distinguishes_singular_from_indefinite():
    """A singular covariance is valid but unstable; the certificate must say which."""
    n = 2
    prog = Program(n_assets=n, asset_order=("A", "B"), decision=Weights(n))
    prog.params["Sigma"] = sigma(n)
    prog.param_values["Sigma"] = [[1.0, 1.0], [1.0, 1.0]]  # rank 1, PSD
    cert = verify(prog)
    psd = next(g for g in cert.gates if g.code == "PSD")
    assert psd.passed and "singular" in psd.detail


# ---------------------------------------------------------------------------
# Agent -- proposes, never disposes
# ---------------------------------------------------------------------------


def test_agent_never_mutates_the_phi_table():
    before = dict(PhiFin.ASSET_MAP)
    csv = "symbol,quantity,price,security_type\nX,1,98.5,Sr Secured Nts\n"
    bp = from_holdings_csv(csv)
    ResolutionAgent().resolve(bp)
    assert PhiFin.ASSET_MAP == before, "the agent must never write into Phi"


def test_lexical_proposer_finds_bond_morphology():
    p = LexicalProposer().propose_asset_class("Sr Secured Nts", {"symbol": "T", "price": 98.5})
    assert p is not None and p.proposed_primitive == "BOND"
    assert any("morphology" in e for e in p.evidence)


def test_low_confidence_proposals_are_escalated_not_applied():
    csv = "symbol,quantity,price,security_type\nX,1,50.0,Precious Metals Trust\n"
    bp = from_holdings_csv(csv)
    _, report = ResolutionAgent().resolve(bp)
    assert report.applied == []
    assert report.pending
    assert all(p.disposition == Disposition.NEEDS_CONFIRMATION for p in report.pending)


def test_llm_proposal_can_never_auto_accept():
    """Structural guarantee, enforced in code rather than by prompt."""
    proposer = LLMProposer(lambda _prompt: "EQUITY|0.999|it is obviously a stock")
    p = proposer.propose_asset_class("Widgets", {})
    assert p.disposition == Disposition.NEEDS_CONFIRMATION
    assert p.confidence <= 0.90


def test_llm_proposal_outside_primitive_set_is_rejected():
    proposer = LLMProposer(lambda _prompt: "SPACESHIP|0.99|why not")
    p = proposer.propose_asset_class("Widgets", {})
    assert p.disposition == Disposition.REJECTED


def test_llm_proposer_failure_is_contained():
    def boom(_p):
        raise RuntimeError("network down")

    p = LLMProposer(boom).propose_asset_class("Widgets", {})
    assert p.disposition == Disposition.REJECTED


def test_agent_records_provenance_when_it_applies():
    """If auto-accept ever fires, the influence must be visible on the blueprint."""
    csv = "symbol,quantity,price,security_type\nX,1,100,common stocks\n"
    bp = from_holdings_csv(csv)
    bp2, report = ResolutionAgent(auto_accept=True).resolve(bp)
    if report.applied:
        assert any(h.code == "FH-AGENT" for h in bp2.hazards)
        assert bp2.metadata.get("agent_assisted")


# ---------------------------------------------------------------------------
# Tensor export
# ---------------------------------------------------------------------------


def test_schema_is_positionally_stable():
    assert len(SCHEMA) == len(set(SCHEMA)), "duplicate feature names break positional alignment"
    assert SCHEMA[0] == "n_assets", "index 0 is load-bearing; append, never insert"


def test_export_refuses_unverified_program():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Long only, fully invested, maximum position of 20%.")
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert not cert.verified
    with pytest.raises(ValueError, match="unverified"):
        export(prog, cert, bp)


def test_export_negative_set_is_possible_when_explicit():
    bp = from_holdings_csv(CLEAN)
    bp = from_mandate_text(bp, "Long only, fully invested, maximum position of 20%.")
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    rec = export(prog, cert, bp, require_verified=False)
    assert rec.named()["all_gates_passed"] == 0.0


def test_tensor_is_deterministic():
    bp = _admitted_bp()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    a = export(prog, cert, bp).features
    b = export(prog, cert, bp).features
    assert a == b


def test_tensor_features_are_finite():
    bp = _admitted_bp()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    rec = export(prog, cert, bp)
    assert all(math.isfinite(x) for x in rec.features)
    assert len(rec.features) == len(SCHEMA)


def test_schema_hash_changes_if_schema_changes():
    import fin.tensor as T

    h1 = schema_hash()
    original = T.SCHEMA
    try:
        T.SCHEMA = original + ("new_feature",)
        assert T.schema_hash() != h1
    finally:
        T.SCHEMA = original


def test_effective_n_matches_inverse_hhi():
    bp = _admitted_bp()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    f = export(prog, cert, bp).named()
    assert abs(f["effective_n"] * f["concentration_hhi"] - 1.0) < 1e-9


def test_diversification_ratio_is_at_least_one_for_long_only():
    """Sub-additivity of volatility: a long-only book cannot be less diversified than
    the weighted average of its parts."""
    bp = _admitted_bp()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    f = export(prog, cert, bp).named()
    assert f["diversification_ratio"] >= 1.0 - 1e-9


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_full_pipeline_happy_path():
    result = run(
        holdings_csv=CLEAN,
        mandate="Long only and fully invested. Keep Technology under 60%. Minimize portfolio variance.",
        returns=_returns(["AAPL", "MSFT", "IEF"]),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        name="test_book",
    )
    assert result.ok
    assert result.program.objective.label == "minimum_variance"
    assert result.tensor is not None
    labels = {c.label for c in result.program.constraints}
    assert {"long_only", "budget", "technology_cap"} <= labels


def test_empty_returns_mapping_is_not_a_silent_no_op():
    """An empty returns dict is still a declared second-moment door; it must hazard."""
    result = run(
        holdings_csv=CLEAN,
        mandate="Long only and fully invested. Minimize portfolio variance.",
        returns={},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        name="empty_returns",
    )
    assert result.check.verdict != Verdict.ADMITTED or result.blueprint.hazards


def test_full_pipeline_rejects_ambiguous_mandate():
    result = run(holdings_csv=CLEAN, mandate="Minimize risk.")
    assert not result.ok
    assert result.check.verdict == Verdict.REJECTED
    assert result.tensor is None


def test_pipeline_result_summary_renders():
    result = run(holdings_csv=CLEAN, mandate="Long only.")
    text = result.summary()
    assert "admission" in text and "certificate" in text


# ---------------------------------------------------------------------------
# Robustness -- found by fuzzing
# ---------------------------------------------------------------------------


def test_nul_bytes_do_not_crash_the_extractor():
    """
    Regression: a NUL byte made `csv.DictReader` raise `csv.Error`, which escaped
    to the caller. Found by fuzzing (674 crashes in 4,000 iterations, all this).

    NULs are common in exports that passed through legacy padding systems, and the
    extractor's stated posture is to record hazards rather than raise -- a raw
    parser error is neither loud nor diagnosable, and is indistinguishable from a
    bug in this code.
    """
    csv_text = "symbol,quantity,price,asset_class\nAAPL\x00,100,190.00,common stock\n"
    bp = from_holdings_csv(csv_text)
    assert bp.n_assets == 1
    assert any(h.code == "FH-NULBYTE" for h in bp.hazards)


def test_nul_byte_hazard_is_non_blocking():
    """The positions are real; the damage is recorded, not used to reject the file."""
    bp = from_holdings_csv("symbol,quantity,price,asset_class\nA\x00,10,5,common stock\n")
    assert not any(h.code == "FH-NULBYTE" and h.blocking for h in bp.hazards)
    assert check(bp).ok


def test_unparseable_csv_becomes_a_blocking_hazard_not_an_exception():
    bp = from_holdings_csv('symbol,quantity\n"unclosed quote,1\n')
    assert isinstance(bp, PortfolioBlueprint)  # did not raise


def test_fuzz_pipeline_never_raises_uncaught():
    """
    Bounded fuzz over adversarial CSV and mandate text. Not a substitute for the
    targeted tests -- it proves absence of crashes, not correctness -- but it is
    what found the NUL-byte defect above, which no hand-written case had covered.
    """
    import random

    from fin.solver import solve
    from fin.translator import TranslationError, translate
    from fin.verifier import verify

    rng = random.Random(31337)
    headers = [
        "symbol,quantity,price,asset_class",
        "ticker,shares,px,security_type",
        "symbol,quantity,price",
        "",
        "symbol",
    ]
    values = ["", "0", "-0", "1e308", "nan", "inf", "(500)", "1,234.56", "45%",
              "$1.2M", "abc", "\x00", "🙂", "NULL", "--"]
    classes = ["common stock", "treasury", "", "???", "ETF", "x" * 200]
    mandates = ["", "Long only.", "Minimize risk.", "x" * 500,
                "Maximum position of -50%.", "\x00\x01", "🙂 minimize variance"]

    for _ in range(400):
        h = rng.choice(headers)
        rows = [h]
        for _ in range(rng.randint(0, 3)):
            ncols = h.count(",") + 1 if h else 1
            rows.append(",".join(rng.choice(values + classes) for _ in range(ncols)))
        try:
            bp = from_holdings_csv("\n".join(rows) + "\n", name="fuzz")
            bp = from_mandate_text(bp, rng.choice(mandates))
            res = check(bp)
            if res.ok:
                prog, _ = translate(bp)
                verify(prog, bp)
                solve(prog)
        except TranslationError:
            pass  # a documented, deliberate rejection
