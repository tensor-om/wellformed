"""
Solver honesty -- `solved` must mean what a caller would assume it means.

The defect these tests lock out: `solve()` returned `solved=True` after dropping
constraints it could not lower (an L1 turnover limit, say), and `kkt_verified`
could be True for the RELAXATION. A caller keying off the booleans -- which is
what programmatic callers do -- would trade a problem the mandate never stated.

The contract now:

  * `solved=True`  <=>  the original program lowered in full AND the point
    passed KKT verification. Anything less leaves `solved=False` with the
    weights still available as a labelled candidate.
  * `solve()` refuses unverified programs by default, because the KKT
    global-optimality argument borrows the PSD gate's guarantee.
"""

from __future__ import annotations

import pytest

from fin.algebra import (
    BinOp,
    Const,
    Constraint,
    Dot,
    Norm,
    Objective,
    Op,
    Program,
    Quad,
    Rel,
    Sense,
    Weights,
    ones,
    sigma,
)
from fin.solver import solve, to_standard_form

NAN = float("nan")


def _program(Q=((0.04, 0.01), (0.01, 0.09))):
    n = len(Q)
    w = Weights(n)
    prog = Program(n_assets=n, asset_order=tuple(f"A{i}" for i in range(n)), decision=w)
    prog.params["ones"] = ones(n)
    prog.param_values["ones"] = [1.0] * n
    prog.params["Sigma"] = sigma(n)
    prog.param_values["Sigma"] = [list(r) for r in Q]
    prog.objective = Objective(Sense.MINIMIZE, Quad(sigma(n), w), label="mv")
    prog.constraints.append(
        Constraint(Dot(ones(n), w), Rel.EQ, Const(1.0), label="budget")
    )
    return prog


def _with_turnover(prog):
    n = prog.n_assets
    prog.params["w_current"] = ones(n)
    prog.param_values["w_current"] = [1.0 / n] * n
    prog.constraints.append(
        Constraint(
            Norm(BinOp(Op.SUB, Weights(n), prog.params["w_current"]), p=1),
            Rel.LE,
            Const(0.05),
            label="turnover",
        )
    )
    return prog


# ---------------------------------------------------------------------------
# solved semantics
# ---------------------------------------------------------------------------


def test_clean_program_is_solved():
    res = solve(_program())
    assert res.solved
    assert res.kkt_verified
    assert not res.assumptions


def test_dropped_constraint_means_not_solved():
    """KKT may hold for the relaxation; `solved` must still be False, because the
    relaxation is not the program the mandate stated."""
    res = solve(_with_turnover(_program()))
    assert not res.solved
    assert res.assumptions  # the drop is disclosed
    assert any("turnover" in a for a in res.assumptions)
    assert res.weights  # the candidate remains available
    assert "RELAXATION" in res.note


def test_unsupported_list_and_solved_agree():
    prog = _with_turnover(_program())
    sf = to_standard_form(prog)
    res = solve(prog)
    assert bool(sf.unsupported) == (not res.solved) or not res.kkt_verified


# ---------------------------------------------------------------------------
# refusal of unverified programs
# ---------------------------------------------------------------------------


def test_solve_refuses_a_nan_covariance():
    prog = _program(Q=((NAN, 0.0), (0.0, NAN)))
    with pytest.raises(ValueError, match="unverified"):
        solve(prog)


def test_solve_refuses_an_infeasible_program():
    """Three assets, each capped at 20%, budget 100%: FEAS fails, solve refuses."""
    prog = _program(Q=((0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04)))
    prog.constraints.append(
        Constraint(Weights(3), Rel.LE, Const(0.2), label="position_cap")
    )
    with pytest.raises(ValueError, match="FEAS"):
        solve(prog)


def test_require_verified_false_is_an_explicit_escape_hatch():
    prog = _program(Q=((0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04)))
    prog.constraints.append(
        Constraint(Weights(3), Rel.LE, Const(0.2), label="position_cap")
    )
    res = solve(prog, require_verified=False)  # diagnostics only
    assert not res.solved or res.kkt_verified  # no silent success claim
