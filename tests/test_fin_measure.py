"""
The measure type system.

`Dim` catches "you added a rate to a variance". `Measure` catches "you added a
real-world expectation to a risk-neutral one". Both are category errors that
produce a well-formed, plausible, wrong number -- but only the first was
detectable before this layer existed.

The central test in this file is `test_dimensionally_valid_but_measure_invalid`.
It builds an expression that passes DIM, SHAPE, PSD and FEAS, and is nonetheless
a silent mixture of two distributions. That expression is the entire reason the
gate exists: nothing else in the pipeline can see it.
"""

from __future__ import annotations

import pytest

from fin.algebra import (
    BinOp,
    Const,
    Constraint,
    Dim,
    Dot,
    Measure,
    Norm,
    Objective,
    Op,
    Param,
    Program,
    Quad,
    Rel,
    Sense,
    Sqrt,
    Weights,
    combine_measures,
    group_indicator,
    mu,
    mu_q,
    ones,
    sigma,
    sigma_q,
)
from fin.stats import REGISTRY, Family, by_measure
from fin.verifier import verify

N = 3
COV = [[0.04 if i == j else 0.01 for j in range(N)] for i in range(N)]


def _program(objective=None, constraints=(), params=None):
    prog = Program(n_assets=N, asset_order=("A", "B", "C"), decision=Weights(N))
    prog.params["ones"] = ones(N)
    prog.param_values["ones"] = [1.0] * N
    for name, p in (params or {}).items():
        prog.params[name] = p
        prog.param_values[name] = COV if len(p.shape) == 2 else [0.01] * N
    prog.objective = objective
    prog.constraints = list(constraints)
    return prog


# ---------------------------------------------------------------------------
# The combination lattice
# ---------------------------------------------------------------------------


def test_neutral_is_the_identity():
    """A weight vector times a physical covariance is physical, not neutral."""
    for m in Measure:
        assert combine_measures(Measure.NEUTRAL, m) == m
        assert combine_measures(m, Measure.NEUTRAL) == m


def test_same_measure_is_preserved():
    assert combine_measures(Measure.PHYSICAL, Measure.PHYSICAL) == Measure.PHYSICAL
    assert combine_measures(Measure.RISK_NEUTRAL, Measure.RISK_NEUTRAL) == Measure.RISK_NEUTRAL


def test_crossing_measures_is_invalid():
    assert combine_measures(Measure.PHYSICAL, Measure.RISK_NEUTRAL) == Measure.INVALID
    assert combine_measures(Measure.RISK_NEUTRAL, Measure.PHYSICAL) == Measure.INVALID


def test_invalid_is_absorbing():
    for m in Measure:
        assert combine_measures(Measure.INVALID, m) == Measure.INVALID


def test_mixed_stays_mixed_rather_than_becoming_invalid():
    """
    Once a quantity is an explicit cross-measure diagnostic, further arithmetic on
    it stays a diagnostic. It is barred from programs by the gate, not by the
    algebra -- so you can still compute and report it.
    """
    assert combine_measures(Measure.MIXED, Measure.PHYSICAL) == Measure.MIXED
    assert combine_measures(Measure.MIXED, Measure.RISK_NEUTRAL) == Measure.MIXED


def test_combination_is_commutative():
    for a in Measure:
        for b in Measure:
            assert combine_measures(a, b) == combine_measures(b, a)


def test_is_measured_only_for_p_and_q():
    assert Measure.PHYSICAL.is_measured() and Measure.RISK_NEUTRAL.is_measured()
    assert not Measure.NEUTRAL.is_measured()
    assert not Measure.MIXED.is_measured()
    assert not Measure.INVALID.is_measured()


# ---------------------------------------------------------------------------
# Propagation through the AST
# ---------------------------------------------------------------------------


def test_weights_are_measure_free():
    assert Weights(N).measure() == Measure.NEUTRAL


def test_constants_default_to_neutral():
    assert Const(1.0).measure() == Measure.NEUTRAL


def test_historical_parameters_are_physical():
    assert mu(N).measure() == Measure.PHYSICAL
    assert sigma(N).measure() == Measure.PHYSICAL


def test_implied_parameters_are_risk_neutral():
    assert mu_q(N).measure() == Measure.RISK_NEUTRAL
    assert sigma_q(N).measure() == Measure.RISK_NEUTRAL


def test_group_indicators_are_measure_free():
    assert group_indicator("tech", N).measure() == Measure.NEUTRAL


def test_quadratic_form_inherits_the_matrix_measure():
    w = Weights(N)
    assert Quad(sigma(N), w).measure() == Measure.PHYSICAL
    assert Quad(sigma_q(N), w).measure() == Measure.RISK_NEUTRAL


def test_dot_product_inherits_the_vector_measure():
    w = Weights(N)
    assert Dot(mu(N), w).measure() == Measure.PHYSICAL
    assert Dot(mu_q(N), w).measure() == Measure.RISK_NEUTRAL
    assert Dot(ones(N), w).measure() == Measure.NEUTRAL


def test_sqrt_and_norm_preserve_measure():
    w = Weights(N)
    assert Sqrt(Quad(sigma(N), w)).measure() == Measure.PHYSICAL
    assert Norm(Dot(mu_q(N), w), p=1).measure() == Measure.RISK_NEUTRAL


def test_measure_propagates_through_nesting():
    """Three levels deep, the conflict must still surface."""
    w = Weights(N)
    deep = BinOp(
        Op.ADD,
        Sqrt(Quad(sigma(N), w)),
        Norm(BinOp(Op.MUL, Const(2.0), Sqrt(Quad(sigma_q(N), w))), p=2),
    )
    assert deep.measure() == Measure.INVALID


def test_pure_physical_expression_stays_valid():
    w = Weights(N)
    e = BinOp(Op.SUB, Dot(mu(N), w), BinOp(Op.MUL, Const(0.5), Quad(sigma(N), w)))
    assert e.measure() == Measure.PHYSICAL


def test_pure_risk_neutral_expression_stays_valid():
    """Q composes with Q -- an all-implied risk model is internally coherent."""
    w = Weights(N)
    assert Quad(sigma_q(N), w).measure() == Measure.RISK_NEUTRAL


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def test_dimensionally_valid_but_measure_invalid():
    """
    THE test this whole layer exists for.

    Adding a historical variance to an implied variance is dimensionally perfect --
    both sides are VARIANCE, so DIM passes. Both matrices are symmetric and
    positive definite, so PSD passes. Shapes agree. Nothing is infeasible. Every
    gate that existed before this one reports success.

    It is still a silent mixture of two distributions that answer different
    questions, and an optimizer built on it will systematically over-hedge because
    implied volatility exceeds realized by the variance risk premium.
    """
    w = Weights(N)
    expr = BinOp(Op.ADD, Quad(sigma(N), w), Quad(sigma_q(N), w))

    assert expr.dim() == Dim.VARIANCE  # dimensionally impeccable
    assert expr.measure() == Measure.INVALID  # and a category error

    prog = _program(
        objective=Objective(Sense.MINIMIZE, expr, label="blend"),
        params={"Sigma": sigma(N), "Sigma_Q": sigma_q(N)},
    )
    cert = verify(prog)
    gates = {g.code: g for g in cert.gates}
    assert gates["DIM"].passed, "the point is that DIM cannot see this"
    assert gates["SHAPE"].passed
    assert gates["PSD"].passed
    assert gates["FEAS"].passed
    assert not gates["MEASURE"].passed
    assert not cert.verified


def test_measure_failure_names_the_offending_parameters():
    """A gate that says 'something is mixed' leaves the user to hunt for it."""
    w = Weights(N)
    prog = _program(
        objective=Objective(
            Sense.MINIMIZE,
            BinOp(Op.ADD, Quad(sigma(N), w), Quad(sigma_q(N), w)),
            label="blend",
        ),
        params={"Sigma": sigma(N), "Sigma_Q": sigma_q(N)},
    )
    detail = next(g for g in verify(prog).gates if g.code == "MEASURE").detail
    assert "Sigma:P" in detail and "Sigma_Q:Q" in detail
    assert "blend" in detail


def test_pure_physical_program_passes_the_gate():
    w = Weights(N)
    prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(sigma(N), w), label="min_var"),
        params={"Sigma": sigma(N)},
    )
    g = next(x for x in verify(prog).gates if x.code == "MEASURE")
    assert g.passed and "Sigma" in g.detail


def test_pure_risk_neutral_program_passes_the_gate():
    """
    An all-implied risk model is coherent. The gate blocks MIXING, not the use of
    risk-neutral inputs -- which is the distinction that makes it useful rather
    than merely restrictive.
    """
    w = Weights(N)
    prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(sigma_q(N), w), label="min_implied_var"),
        params={"Sigma_Q": sigma_q(N)},
    )
    assert next(x for x in verify(prog).gates if x.code == "MEASURE").passed


def test_gate_catches_mixing_in_a_constraint():
    w = Weights(N)
    prog = _program(
        constraints=[
            Constraint(
                BinOp(Op.ADD, Quad(sigma(N), w), Quad(sigma_q(N), w)),
                Rel.LE,
                Const(0.04, Dim.VARIANCE),
                label="risk_budget",
            )
        ],
        params={"Sigma": sigma(N), "Sigma_Q": sigma_q(N)},
    )
    g = next(x for x in verify(prog).gates if x.code == "MEASURE")
    assert not g.passed and "risk_budget" in g.detail


def test_gate_catches_comparing_across_measures():
    """
    A physical variance bounded by an implied one is not a mixture inside a single
    expression -- each side is internally clean -- but the comparison is still
    cross-measure and the gate must catch it separately.
    """
    w = Weights(N)
    rhs = Param("var_Q_budget", (), Dim.VARIANCE, meas=Measure.RISK_NEUTRAL)
    prog = _program(
        constraints=[Constraint(Quad(sigma(N), w), Rel.LE, rhs, label="cross_bound")],
        params={"Sigma": sigma(N)},
    )
    g = next(x for x in verify(prog).gates if x.code == "MEASURE")
    assert not g.passed
    assert "compares" in g.detail


def test_gate_rejects_mixed_diagnostics_as_program_inputs():
    """
    You may compute the variance risk premium and report it. You may not optimize
    against it. MIXED encodes exactly that asymmetry.
    """
    w = Weights(N)
    vrp = Param("VRP", (N, N), Dim.VARIANCE, meas=Measure.MIXED)
    prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(vrp, w), label="optimize_vrp"),
        params={"VRP": vrp},
    )
    g = next(x for x in verify(prog).gates if x.code == "MEASURE")
    assert not g.passed and "diagnostic" in g.detail


def test_measure_gate_runs_on_every_program():
    """Regression guard: the gate must not be droppable by omission."""
    prog = _program()
    assert any(g.code == "MEASURE" for g in verify(prog).gates)


# ---------------------------------------------------------------------------
# Estimator tagging
# ---------------------------------------------------------------------------


def test_every_estimator_has_a_measure():
    for name, e in REGISTRY.items():
        assert isinstance(e.measure, Measure), name
        assert e.measure != Measure.INVALID, name


def test_forward_looking_estimators_are_risk_neutral():
    for e in REGISTRY.values():
        if e.family == Family.IMPLIED and e.name not in ("VRP", "PC_PARITY_GAP"):
            assert e.measure == Measure.RISK_NEUTRAL, e.name


def test_pricer_output_measure_follows_its_vol_input():
    """
    The structural hole the review flagged: BS_PRICE / BS_VEGA are Q formulas, but the
    measure of their OUTPUT depends on the vol they are fed. An implied (Q) vol yields a
    Q price; a historical (P) vol yields MIXED -- a Q formula at a P parameter. Tagging
    the output RISK_NEUTRAL unconditionally launders a physical input into a Q result.
    """
    for name in ("BS_PRICE", "BS_VEGA"):
        e = REGISTRY[name]
        assert e.output_measure(Measure.RISK_NEUTRAL) == Measure.RISK_NEUTRAL
        assert e.output_measure(Measure.PHYSICAL) == Measure.MIXED     # the hole, closed
        assert e.output_measure(Measure.NEUTRAL) == Measure.RISK_NEUTRAL
        # with no input measure supplied, fall back to the declared default
        assert e.output_measure() == e.measure == Measure.RISK_NEUTRAL


def test_non_pricing_estimators_keep_a_constant_measure():
    """Estimators without a measure_fn ignore any input measure -- their tag is fixed."""
    sharpe = REGISTRY["SHARPE"]
    assert sharpe.measure_fn is None
    assert sharpe.output_measure(Measure.RISK_NEUTRAL) == sharpe.measure == Measure.PHYSICAL


def test_physical_vol_priced_output_is_refused_as_a_program_input():
    """
    End-to-end: a Black-Scholes price built from a historical vol is MIXED, and the
    MEASURE gate refuses MIXED as a program input -- so the laundered value provably
    cannot reach an optimizer.
    """
    priced = REGISTRY["BS_PRICE"].output_measure(Measure.PHYSICAL)
    assert priced == Measure.MIXED
    w = Weights(N)
    p = Param("BSPRICE", (N, N), Dim.VARIANCE, meas=priced)  # carry the MIXED tag in
    prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(p, w), label="optimize_on_priced_vol"),
        params={"BSPRICE": p},
    )
    g = next(x for x in verify(prog).gates if x.code == "MEASURE")
    assert not g.passed and "diagnostic" in g.detail


def test_historical_estimators_are_physical():
    for name in ("VOL_SAMPLE", "VAR_SAMPLE", "COV_SAMPLE", "SKEW", "KURT",
                 "CVAR_HIST", "MAX_DD", "SHARPE", "BETA_OLS", "VOL_EWMA"):
        assert REGISTRY[name].measure == Measure.PHYSICAL, name


def test_weight_only_estimators_are_measure_free():
    """
    HHI and its relatives describe the portfolio's shape, not the distribution of
    its returns, so they compose with anything.
    """
    for name in ("HHI", "EFF_N", "ENTROPY", "ACTIVE_SHARE", "TURNOVER_L1"):
        assert REGISTRY[name].measure == Measure.NEUTRAL, name


def test_put_call_parity_is_measure_free():
    """A static-arbitrage identity holds under every measure -- that is what
    'model-free' means here."""
    assert REGISTRY["PC_PARITY_GAP"].measure == Measure.NEUTRAL


def test_variance_risk_premium_is_mixed_by_definition():
    """It is DEFINED as a difference across measures, so it can be neither P nor Q."""
    assert REGISTRY["VRP"].measure == Measure.MIXED


def test_composes_with_blocks_historical_and_implied():
    assert not REGISTRY["VOL_SAMPLE"].composes_with(REGISTRY["IMPLIED_VOL"])
    assert not REGISTRY["COV_SAMPLE"].composes_with(REGISTRY["MFIV"])


def test_composes_with_allows_same_measure():
    assert REGISTRY["VOL_SAMPLE"].composes_with(REGISTRY["VAR_SAMPLE"])
    assert REGISTRY["IMPLIED_VOL"].composes_with(REGISTRY["MFIV"])


def test_composes_with_allows_neutral_against_anything():
    for other in ("VOL_SAMPLE", "IMPLIED_VOL", "MFIV", "SHARPE"):
        assert REGISTRY["HHI"].composes_with(REGISTRY[other]), other


def test_composes_with_is_symmetric():
    names = ["VOL_SAMPLE", "IMPLIED_VOL", "HHI", "VRP", "MFIV"]
    for a in names:
        for b in names:
            assert REGISTRY[a].composes_with(REGISTRY[b]) == REGISTRY[b].composes_with(
                REGISTRY[a]
            )


def test_measure_counts_are_reported_in_coverage():
    from fin.stats import coverage

    bm = coverage()["by_measure"]
    assert bm["Q"] >= 6
    assert bm["mixed"] == 1
    assert bm["invalid"] == 0


def test_surface_index_survives_the_measure_rewrite():
    """
    The registry objects are replaced wholesale when measures are assigned. If the
    surface index were not rebuilt it would point at stale objects and every
    lookup would silently return an untagged estimator.
    """
    from fin.stats import lookup

    e = lookup("realized volatility")
    assert e is not None and e.measure == Measure.PHYSICAL
    q = lookup("black-scholes implied volatility")
    assert q is not None and q.measure == Measure.RISK_NEUTRAL


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_measure_appears_in_serialized_params():
    d = sigma_q(N).to_dict()
    assert d["measure"] == "Q"
    assert sigma(N).to_dict()["measure"] == "P"


def test_measure_appears_in_serialized_constants():
    assert Const(1.0, Dim.RATE, meas=Measure.RISK_NEUTRAL).to_dict()["measure"] == "Q"


def test_measure_is_part_of_the_canonical_form():
    """
    Two otherwise identical programs differing only in measure must not collide.
    If they hashed the same, a P and a Q program would be indistinguishable in the
    regression baseline and in any training corpus keyed on the hash.
    """
    w = Weights(N)
    p_prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(sigma(N), w), label="mv"),
        params={"Sigma": sigma(N)},
    )
    q_prog = _program(
        objective=Objective(Sense.MINIMIZE, Quad(sigma_q(N), w), label="mv"),
        params={"Sigma_Q": sigma_q(N)},
    )
    assert p_prog.canonical_form() != q_prog.canonical_form()
    assert p_prog.content_hash() != q_prog.content_hash()
