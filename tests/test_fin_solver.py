"""
The solver, and the KKT verification that carries its guarantee.

A solver is a large trusted component, so the tests here are weighted toward
checking the *answer* rather than the search. Three kinds:

  1. **Against closed-form optima.** The budget-constrained minimum-variance
     portfolio has the analytic solution w = Σ⁻¹1 / (1ᵀΣ⁻¹1). Any solver that
     cannot reproduce it on a well-conditioned problem is broken.
  2. **Against symmetry.** Exchangeable assets must produce equal weights; if they
     do not, the solver has a bias.
  3. **Against KKT.** For a convex QP these conditions are sufficient, so a point
     satisfying them is a global optimum -- and a point failing them must be
     reported as unverified rather than returned as an answer.

The last is the one that matters most. The design position of this module is that
the solver is not trusted and the verifier is, so a test suite that only checked
solver output would be testing the wrong thing.
"""

from __future__ import annotations

import math

import pytest

from fin.algebra import (
    Const,
    Constraint,
    Dim,
    Dot,
    Norm,
    Objective,
    Op,
    BinOp,
    Program,
    Quad,
    Rel,
    Sense,
    Param,
    Sqrt,
    Weights,
    mu,
    ones,
    sigma,
)
from fin.extractors import from_holdings_csv, from_mandate_text, from_returns_panel
from fin.ir import Periodicity, ReturnConvention
from fin.linalg import solve as linsolve
from fin.solver import (
    SolveResult,
    solve,
    solve_and_report,
    to_standard_form,
    verify_solution,
)
from fin.translator import translate

CSV = """symbol,quantity,price,asset_class,sector
AAPL,500,190.00,common stock,Technology
MSFT,300,410.00,common stock,Technology
JNJ,400,155.00,common stock,Healthcare
IEF,800,95.00,treasury,Government
"""


def _lcg(seed, n):
    out, s = [], seed
    for _ in range(n):
        s = (1103515245 * s + 12345) % (2**31)
        out.append(s / (2**31) - 0.5)
    return out


def _book(mandate="Long only and fully invested. Minimize portfolio variance."):
    bp = from_holdings_csv(CSV, name="b")
    bp = from_mandate_text(bp, mandate)
    panel = {
        s: [0.6 * (0.01 * math.sin(t * 0.11)) + 0.01 * _lcg(7 + i * 13, 260)[t] for t in range(260)]
        for i, s in enumerate(bp.symbols)
    }
    return from_returns_panel(
        bp, panel, convention=ReturnConvention.ARITHMETIC, periodicity=Periodicity.DAILY
    )


def _manual_program(Q, *, budget=True, long_only=False, c=None):
    """Build a Program directly, bypassing the translator, for controlled cases."""
    n = len(Q)
    w = Weights(n)
    prog = Program(n_assets=n, asset_order=tuple(f"A{i}" for i in range(n)), decision=w)
    prog.params["ones"] = ones(n)
    prog.param_values["ones"] = [1.0] * n
    prog.params["Sigma"] = sigma(n)
    prog.param_values["Sigma"] = [list(r) for r in Q]
    expr = Quad(sigma(n), w)
    if c is not None:
        prog.params["mu"] = mu(n)
        prog.param_values["mu"] = list(c)
        expr = BinOp(Op.SUB, expr, Dot(mu(n), w))
    prog.objective = Objective(Sense.MINIMIZE, expr, label="test")
    if budget:
        prog.constraints.append(
            Constraint(Dot(ones(n), w), Rel.EQ, Const(1.0), label="budget")
        )
    if long_only:
        prog.constraints.append(Constraint(w, Rel.GE, Const(0.0), label="long_only"))
    return prog


def _analytic_min_variance(Q):
    """w = Σ⁻¹1 / (1ᵀΣ⁻¹1) -- the closed-form budget-constrained minimum-variance."""
    n = len(Q)
    z = linsolve([list(r) for r in Q], [1.0] * n)
    s = sum(z)
    return [v / s for v in z]


# ---------------------------------------------------------------------------
# Lowering to standard form
# ---------------------------------------------------------------------------


def test_quadratic_objective_lowers_to_Q():
    """w'Mw corresponds to ½w'Qw with Q = 2M."""
    M = [[0.04, 0.01], [0.01, 0.09]]
    sf = to_standard_form(_manual_program(M, budget=False))
    assert abs(sf.Q[0][0] - 0.08) < 1e-15
    assert abs(sf.Q[0][1] - 0.02) < 1e-15


def test_linear_term_lowers_to_c():
    sf = to_standard_form(_manual_program([[0.04, 0.0], [0.0, 0.09]], c=[0.01, 0.02]))
    assert abs(sf.c[0] + 0.01) < 1e-15  # subtracted in the objective
    assert abs(sf.c[1] + 0.02) < 1e-15


def test_equality_constraint_lowers_to_A_b():
    sf = to_standard_form(_manual_program([[0.04, 0.0], [0.0, 0.09]]))
    assert sf.A == [[1.0, 1.0]] and sf.b == [1.0]


def test_box_constraint_expands_to_n_rows():
    sf = to_standard_form(_manual_program([[0.04, 0.0], [0.0, 0.09]], long_only=True))
    assert len(sf.G) == 2
    assert sf.G == [[-1.0, 0.0], [0.0, -1.0]]
    assert sf.h == [0.0, 0.0]


def test_ge_constraint_is_negated_into_le_form():
    n = 2
    w = Weights(n)
    prog = _manual_program([[0.04, 0.0], [0.0, 0.09]], budget=False)
    prog.params["g"] = Param("g", (n,), Dim.SCALAR)
    prog.param_values["g"] = [1.0, 0.0]
    prog.constraints.append(
        Constraint(Dot(prog.params["g"], w), Rel.GE, Const(0.2), label="floor")
    )
    sf = to_standard_form(prog)
    assert sf.G[0] == [-1.0, -0.0] or sf.G[0] == [-1.0, 0.0]
    assert abs(sf.h[0] + 0.2) < 1e-15


def test_maximization_is_negated_and_the_sense_retained():
    prog = _manual_program([[0.04, 0.0], [0.0, 0.09]], budget=False)
    prog.objective = Objective(Sense.MAXIMIZE, Quad(sigma(2), Weights(2)), label="max")
    sf = to_standard_form(prog)
    assert sf.sense == Sense.MAXIMIZE
    assert sf.Q[0][0] < 0  # negated for minimization


def test_nonlinear_constraint_is_reported_not_silently_dropped():
    prog = _manual_program([[0.04, 0.0], [0.0, 0.09]])
    prog.params["w_current"] = ones(2)
    prog.param_values["w_current"] = [0.5, 0.5]
    prog.constraints.append(
        Constraint(
            Norm(BinOp(Op.SUB, Weights(2), prog.params["w_current"]), p=1),
            Rel.LE,
            Const(0.1),
            label="turnover",
        )
    )
    sf = to_standard_form(prog)
    assert any("turnover" in u for u in sf.unsupported)
    assert any("not a linear constraint" in u for u in sf.unsupported)


def test_sqrt_objective_is_reported_as_unsupported():
    prog = _manual_program([[0.04, 0.0], [0.0, 0.09]])
    prog.objective = Objective(Sense.MINIMIZE, Sqrt(Quad(sigma(2), Weights(2))), label="vol")
    sf = to_standard_form(prog)
    assert any("not quadratic" in u for u in sf.unsupported)


# ---------------------------------------------------------------------------
# Against closed-form optima
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "Q",
    [
        [[0.04, 0.01], [0.01, 0.09]],
        [[0.04, 0.0], [0.0, 0.09]],
        [[0.0256, 0.0016], [0.0016, 0.0016]],
        [[0.04, 0.012, 0.006], [0.012, 0.09, 0.015], [0.006, 0.015, 0.0225]],
    ],
)
def test_minimum_variance_matches_the_analytic_solution(Q):
    """w = Σ⁻¹1 / (1ᵀΣ⁻¹1). This is the test that would catch a broken solver."""
    res = solve(_manual_program(Q))
    expected = _analytic_min_variance(Q)
    assert res.kkt_verified
    for i, e in enumerate(expected):
        assert abs(res.weights[i] - e) < 1e-5, f"asset {i}: {res.weights[i]} vs {e}"


def test_equal_variance_uncorrelated_gives_equal_weights():
    """Exchangeable assets must produce equal weights, or the solver has a bias."""
    n = 4
    Q = [[0.04 if i == j else 0.0 for j in range(n)] for i in range(n)]
    res = solve(_manual_program(Q))
    for x in res.weights:
        assert abs(x - 0.25) < 1e-6


def test_lower_variance_asset_receives_more_weight():
    Q = [[0.01, 0.0], [0.0, 0.09]]  # first asset is 3x less volatile
    res = solve(_manual_program(Q))
    assert res.weights[0] > res.weights[1]
    # Analytic: weights proportional to inverse variance -> 0.9, 0.1
    assert abs(res.weights[0] - 0.9) < 1e-5


def test_budget_constraint_is_satisfied_exactly():
    res = solve(_manual_program([[0.04, 0.01], [0.01, 0.09]]))
    assert abs(sum(res.weights) - 1.0) < 1e-9


def test_long_only_constraint_is_respected():
    """A negatively-correlated pair wants a short leg; the constraint must bind."""
    Q = [[0.04, -0.035], [-0.035, 0.09]]
    res = solve(_manual_program(Q, long_only=True))
    assert all(x >= -1e-9 for x in res.weights)
    assert abs(sum(res.weights) - 1.0) < 1e-8


def test_objective_value_matches_the_quadratic_form():
    Q = [[0.04, 0.01], [0.01, 0.09]]
    res = solve(_manual_program(Q))
    w = res.weights
    manual = sum(w[i] * Q[i][j] * w[j] for i in range(2) for j in range(2))
    assert abs(res.objective_value - manual) < 1e-9


def test_solution_is_no_worse_than_equal_weights():
    """A minimum-variance optimum must beat the naive starting point."""
    Q = [[0.04, 0.01], [0.01, 0.09]]
    res = solve(_manual_program(Q))
    ew = [0.5, 0.5]
    ew_var = sum(ew[i] * Q[i][j] * ew[j] for i in range(2) for j in range(2))
    assert res.objective_value <= ew_var + 1e-12


# ---------------------------------------------------------------------------
# KKT verification
# ---------------------------------------------------------------------------


def test_kkt_verifies_on_a_well_posed_problem():
    res = solve(_manual_program([[0.04, 0.01], [0.01, 0.09]]))
    assert res.kkt_verified
    assert all(v < 1e-5 for v in res.kkt_residuals.values())


def test_kkt_reports_every_component():
    res = solve(_manual_program([[0.04, 0.01], [0.01, 0.09]]))
    assert set(res.kkt_residuals) == {
        "stationarity", "primal_equality", "primal_inequality", "dual_feasibility",
    }


def test_kkt_rejects_a_point_that_violates_the_budget():
    """The verifier must not bless a point the solver did not produce."""
    prog = _manual_program([[0.04, 0.01], [0.01, 0.09]])
    sf = to_standard_form(prog)
    bad = SolveResult(weights=[0.9, 0.9], objective_value=0.0, solved=True,
                      asset_order=sf.asset_order)
    verify_solution(sf, bad)
    assert not bad.kkt_verified
    assert bad.kkt_residuals["primal_equality"] > 0.5
    assert "not satisfied" in bad.note


def test_kkt_rejects_a_feasible_but_suboptimal_point():
    """
    Feasibility is not optimality. A point on the budget hyperplane that is not the
    minimum must fail stationarity.
    """
    prog = _manual_program([[0.01, 0.0], [0.0, 0.09]])
    sf = to_standard_form(prog)
    suboptimal = SolveResult(weights=[0.1, 0.9], objective_value=0.0, solved=True,
                             asset_order=sf.asset_order)
    verify_solution(sf, suboptimal)
    assert abs(sum(suboptimal.weights) - 1.0) < 1e-12  # feasible
    assert not suboptimal.kkt_verified  # but not optimal
    assert suboptimal.kkt_residuals["stationarity"] > 1e-5


def test_kkt_note_states_global_optimality_for_convex_problems():
    res = solve(_manual_program([[0.04, 0.01], [0.01, 0.09]]))
    assert "global optimum" in res.note
    assert "convex" in res.note


def test_dropped_elements_are_disclosed_in_the_note():
    """
    Solving a relaxation and calling it the answer is the failure mode this
    disclosure exists to prevent.
    """
    prog = _manual_program([[0.04, 0.01], [0.01, 0.09]])
    prog.params["w_current"] = ones(2)
    prog.param_values["w_current"] = [0.5, 0.5]
    prog.constraints.append(
        Constraint(
            Norm(BinOp(Op.SUB, Weights(2), prog.params["w_current"]), p=1),
            Rel.LE, Const(0.1), label="turnover",
        )
    )
    res = solve(prog)
    assert res.assumptions
    assert "RELAXATION" in res.note


# ---------------------------------------------------------------------------
# Through the full pipeline
# ---------------------------------------------------------------------------


def test_translated_program_solves_and_verifies():
    prog, _ = translate(_book())
    res = solve(prog)
    assert res.kkt_verified, res.note
    assert abs(sum(res.weights) - 1.0) < 1e-8
    assert all(x >= -1e-9 for x in res.weights)


def test_allocation_maps_weights_to_symbols():
    bp = _book()
    prog, _ = translate(bp)
    alloc = solve(prog).allocation()
    assert set(alloc) == set(bp.symbols)
    assert abs(sum(alloc.values()) - 1.0) < 1e-8


def test_group_constraint_binds_when_it_should():
    prog, _ = translate(
        _book("Long only and fully invested. Keep Technology under 20%. "
              "Minimize portfolio variance.")
    )
    res = solve(prog)
    alloc = res.allocation()
    tech = alloc["AAPL"] + alloc["MSFT"]
    assert tech <= 0.20 + 1e-6
    assert res.kkt_verified, res.note


def test_solving_is_deterministic():
    prog, _ = translate(_book())
    a, b = solve(prog), solve(prog)
    assert a.weights == b.weights
    assert a.objective_value == b.objective_value


def test_report_renders():
    prog, _ = translate(_book())
    out = solve_and_report(prog)
    assert "KKT verified" in out and "allocation" in out
    for sym in prog.asset_order:
        assert sym in out


def test_result_serializes():
    prog, _ = translate(_book())
    d = solve(prog).to_dict()
    assert set(d["allocation"]) == set(prog.asset_order)
    assert isinstance(d["kkt_verified"], bool)
    assert "kkt_residuals" in d


# ---------------------------------------------------------------------------
# Degenerate input
# ---------------------------------------------------------------------------


def test_empty_program_does_not_crash():
    prog = Program(n_assets=0, asset_order=(), decision=Weights(0))
    res = solve(prog)
    assert not res.solved and res.weights == []


def test_singular_covariance_still_produces_a_feasible_point():
    """
    A rank-deficient Sigma has no unique minimum-variance solution. The solver must
    still return something feasible, and KKT stationarity may legitimately fail --
    what matters is that it does not claim optimality it cannot support.
    """
    Q = [[0.04, 0.04], [0.04, 0.04]]  # rank 1
    res = solve(_manual_program(Q))
    assert abs(sum(res.weights) - 1.0) < 1e-6


def test_single_asset_program():
    res = solve(_manual_program([[0.04]]))
    assert abs(res.weights[0] - 1.0) < 1e-9


def test_feasibility_only_program_has_no_objective_to_minimize():
    prog = _manual_program([[0.04, 0.01], [0.01, 0.09]])
    prog.objective = None
    res = solve(prog)
    assert abs(sum(res.weights) - 1.0) < 1e-9
