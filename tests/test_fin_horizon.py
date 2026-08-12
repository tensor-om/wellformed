"""
The horizon type system -- the third axis.

`Dim` catches "you added a rate to a variance". `Measure` catches "you added a
real-world expectation to a risk-neutral one". Neither can see a daily-estimated
volatility added to a monthly-estimated one: both are VOLATILITY, both are
PHYSICAL, and they differ by a factor of sqrt(21).

The central test here is `test_dimensionally_and_measure_valid_but_horizon_invalid`.
It builds an expression that passes DIM, MEASURE, SHAPE, PSD and FEAS and is still
a silent mixture of two estimation frequencies -- which is the entire reason this
axis exists.
"""

from __future__ import annotations

from fin.algebra import (
    BinOp,
    Const,
    Constraint,
    Dim,
    Dot,
    Horizon,
    Measure,
    Objective,
    Op,
    Param,
    Program,
    Quad,
    Rel,
    Sense,
    Weights,
    combine_horizons,
    mu,
    ones,
    sigma,
)
from fin.ir import Periodicity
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


def test_unspecified_is_the_identity():
    """A weight vector has no frequency and must not change the one it multiplies."""
    for h in Horizon:
        assert combine_horizons(Horizon.UNSPECIFIED, h) == h
        assert combine_horizons(h, Horizon.UNSPECIFIED) == h


def test_same_frequency_is_preserved():
    assert combine_horizons(Horizon.DAILY, Horizon.DAILY) == Horizon.DAILY
    assert combine_horizons(Horizon.MONTHLY, Horizon.MONTHLY) == Horizon.MONTHLY


def test_mixing_frequencies_is_invalid():
    assert combine_horizons(Horizon.DAILY, Horizon.MONTHLY) == Horizon.INVALID
    assert combine_horizons(Horizon.MONTHLY, Horizon.ANNUAL) == Horizon.INVALID


def test_invalid_is_absorbing():
    for h in Horizon:
        assert combine_horizons(Horizon.INVALID, h) == Horizon.INVALID


def test_combination_is_commutative():
    for a in Horizon:
        for b in Horizon:
            assert combine_horizons(a, b) == combine_horizons(b, a)


def test_is_dated_marks_only_real_frequencies():
    assert Horizon.DAILY.is_dated() and Horizon.ANNUAL.is_dated()
    assert not Horizon.UNSPECIFIED.is_dated()
    assert not Horizon.INVALID.is_dated()


def test_maps_from_periodicity_and_degrades_unknown():
    assert Horizon.from_periodicity(Periodicity.DAILY) == Horizon.DAILY
    assert Horizon.from_periodicity(Periodicity.MONTHLY) == Horizon.MONTHLY
    # UNKNOWN periodicity must not fabricate a frequency
    assert Horizon.from_periodicity(Periodicity.UNKNOWN) == Horizon.UNSPECIFIED
    assert Horizon.from_periodicity(None) == Horizon.UNSPECIFIED


# ---------------------------------------------------------------------------
# Propagation through the AST
# ---------------------------------------------------------------------------


def test_horizon_propagates_through_expressions():
    daily = Const(1.0, Dim.VOLATILITY, horiz=Horizon.DAILY)
    plain = Const(2.0, Dim.SCALAR)
    assert BinOp(Op.MUL, daily, plain).horizon() == Horizon.DAILY
    assert Dot(mu(N, Horizon.DAILY), Weights(N)).horizon() == Horizon.DAILY
    assert Quad(sigma(N, Horizon.MONTHLY), Weights(N)).horizon() == Horizon.MONTHLY


def test_weights_carry_no_frequency():
    assert Weights(N).horizon() == Horizon.UNSPECIFIED
    assert ones(N).horizon() == Horizon.UNSPECIFIED


def test_adding_two_frequencies_is_invalid_in_the_algebra():
    d = Const(1.0, Dim.VOLATILITY, horiz=Horizon.DAILY)
    m = Const(1.0, Dim.VOLATILITY, horiz=Horizon.MONTHLY)
    assert BinOp(Op.ADD, d, m).horizon() == Horizon.INVALID


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def test_dimensionally_and_measure_valid_but_horizon_invalid():
    """
    THE test this axis exists for.

    A monthly mu and a daily Sigma: same dimensions where it matters, both PHYSICAL,
    correctly shaped, PSD and feasible. DIM and MEASURE both pass. The program is
    still a silent mixture of two estimation frequencies that differ by sqrt(21).
    """
    w = Weights(N)
    m = mu(N, Horizon.MONTHLY)
    s = sigma(N, Horizon.DAILY)
    obj = BinOp(
        Op.SUB,
        Dot(m, w),
        BinOp(Op.MUL, Const(1.5, Dim.RATE_PER_VARIANCE), Quad(s, w)),
    )
    prog = _program(
        objective=Objective(Sense.MAXIMIZE, obj, label="mean_variance"),
        params={"mu": m, "Sigma": s},
    )
    gates = {g.code: g for g in verify(prog).gates}
    assert gates["DIM"].passed, "the point is that DIM cannot see this"
    assert gates["MEASURE"].passed, "and neither can MEASURE"
    assert not gates["HORIZON"].passed
    assert "mixes estimation frequencies" in gates["HORIZON"].detail


def test_gate_names_the_offending_parameters():
    """A failure must point at the parameters, not report an abstract conflict."""
    w = Weights(N)
    m = mu(N, Horizon.MONTHLY)
    s = sigma(N, Horizon.DAILY)
    obj = BinOp(Op.SUB, Dot(m, w), Quad(s, w))
    prog = _program(
        objective=Objective(Sense.MAXIMIZE, obj, label="mixed"),
        params={"mu": m, "Sigma": s},
    )
    detail = next(g for g in verify(prog).gates if g.code == "HORIZON").detail
    assert "mu:monthly" in detail and "Sigma:daily" in detail


def test_matching_frequencies_pass_and_are_reported():
    w = Weights(N)
    m = mu(N, Horizon.DAILY)
    s = sigma(N, Horizon.DAILY)
    obj = BinOp(Op.SUB, Dot(m, w), Quad(s, w))
    prog = _program(
        objective=Objective(Sense.MAXIMIZE, obj, label="consistent"),
        params={"mu": m, "Sigma": s},
    )
    g = next(x for x in verify(prog).gates if x.code == "HORIZON")
    assert g.passed
    assert "daily" in g.detail


def test_gate_catches_a_constraint_comparing_two_frequencies():
    w = Weights(N)
    lhs = Dot(mu(N, Horizon.DAILY), w)
    rhs = Const(0.01, Dim.RATE, horiz=Horizon.ANNUAL)
    prog = _program(
        constraints=[Constraint(lhs, Rel.GE, rhs, label="return_floor")],
        params={"mu": mu(N, Horizon.DAILY)},
    )
    g = next(x for x in verify(prog).gates if x.code == "HORIZON")
    assert not g.passed
    assert "return_floor" in g.detail and "compares" in g.detail


def test_unspecified_horizons_do_not_trip_the_gate():
    """Programs with no frequency-bearing data must be unaffected by this axis."""
    w = Weights(N)
    prog = _program(
        constraints=[Constraint(Dot(ones(N), w), Rel.EQ, Const(1.0), label="budget")]
    )
    assert next(x for x in verify(prog).gates if x.code == "HORIZON").passed


def test_horizon_gate_runs_on_every_program():
    """Regression guard: the gate must not be droppable by omission."""
    assert any(g.code == "HORIZON" for g in verify(_program()).gates)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_real_pipeline_tags_parameters_with_the_declared_periodicity():
    """
    The translator must carry the blueprint's periodicity onto mu and Sigma, or the
    gate has nothing real to check.
    """
    import math

    from fin.extractors import from_holdings_csv, from_mandate_text, from_returns_panel
    from fin.ir import ReturnConvention
    from fin.translator import translate

    csv = "symbol,quantity,price,asset_class\nA,10,100,common stock\nB,10,100,common stock\n"
    bp = from_holdings_csv(csv, name="x")
    bp = from_mandate_text(bp, "Long only and fully invested. Minimize portfolio variance.")
    panel = {s: [0.01 * math.sin(t * 0.3 + i) for t in range(60)] for i, s in enumerate(bp.symbols)}
    bp = from_returns_panel(
        bp, panel, convention=ReturnConvention.ARITHMETIC, periodicity=Periodicity.MONTHLY
    )
    prog, _ = translate(bp)
    assert prog.params["Sigma"].horiz == Horizon.MONTHLY
    g = next(x for x in verify(prog, bp).gates if x.code == "HORIZON")
    assert g.passed and "monthly" in g.detail
