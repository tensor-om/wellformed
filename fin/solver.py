"""
Solver backend -- and, more importantly, solution verification.

Until now the pipeline emitted programs and never solved them, which is defensible
but leaves a user with a formal problem statement and no allocation. This module
closes that gap for the convex quadratic programs the translator actually produces.

The design decision that matters
--------------------------------
A solver is a *large* piece of trusted machinery. Adding one naively would undo
much of what the rest of this project is for: the certificate would say "verified"
about a program, and then an unverified black box would hand back numbers with no
statement about their quality.

So this module is built around the opposite emphasis. The solver is a hill-climber
of no particular sophistication, and the interesting part is `verify_solution`,
which checks the returned point against the **Karush-Kuhn-Tucker conditions** --
the first-order necessary conditions for optimality of a constrained problem.

That inverts the usual trust relationship. We do not trust the solver and report
its answer; we let it produce a candidate and then check the candidate
independently. A solution that fails KKT is reported as unverified rather than
returned as an optimum, exactly as an unverified program is reported rather than
exported.

For a convex QP  min  ½wᵀQw + cᵀw  s.t.  Aw = b,  Gw ≤ h,  the KKT conditions are

    stationarity      Qw + c + Aᵀν + Gᵀλ = 0
    primal feasible   Aw = b,  Gw ≤ h
    dual feasible     λ ≥ 0
    complementary     λᵢ(Gw − h)ᵢ = 0

Because the problems here are convex (Q is PSD by the PSD gate, constraints are
linear), KKT is sufficient as well as necessary -- so a point that satisfies them
IS a global optimum, not merely a stationary point. That is a real guarantee and it
is worth more than a faster solver.

Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fin.algebra import (
    BinOp,
    Const,
    Dot,
    Norm,
    Op,
    Param,
    Program,
    Quad,
    Rel,
    Sense,
    Sqrt,
    Weights,
)
from fin.linalg import Matrix, Vector
from fin.verifier import _is_psd, verify as _verify_program

# ---------------------------------------------------------------------------
# Standard form
# ---------------------------------------------------------------------------


@dataclass
class StandardForm:
    """
    A `Program` lowered to  min ½wᵀQw + cᵀw  s.t.  Aw = b, Gw ≤ h.

    `unsupported` lists anything the lowering could not express. It is a field
    rather than an exception because a program with one nonlinear constraint is
    still worth solving *with that constraint reported as dropped* -- provided the
    caller is told, which is what `SolveResult.assumptions` is for. Silently
    dropping it would produce an answer to a different problem.
    """

    n: int
    Q: Matrix
    c: Vector
    A: Matrix = field(default_factory=list)
    b: Vector = field(default_factory=list)
    G: Matrix = field(default_factory=list)
    h: Vector = field(default_factory=list)
    sense: Sense = Sense.MINIMIZE
    unsupported: list[str] = field(default_factory=list)
    asset_order: tuple[str, ...] = ()


def to_standard_form(prog: Program) -> StandardForm:
    """
    Lower a `Program` to matrix form.

    Maximization is converted to minimization by negating the objective, and the
    original sense is retained so the reported objective value is in the user's
    terms rather than the solver's.
    """
    n = prog.n_assets
    Q: Matrix = [[0.0] * n for _ in range(n)]
    c: Vector = [0.0] * n
    sf = StandardForm(n=n, Q=Q, c=c, asset_order=prog.asset_order)

    # --- objective ---------------------------------------------------------
    obj = prog.objective
    if obj is not None:
        sf.sense = obj.sense
        sign = 1.0 if obj.sense == Sense.MINIMIZE else -1.0
        _lower_objective(obj.expr, prog, sf, sign)

    # --- constraints -------------------------------------------------------
    for con in prog.constraints:
        if not isinstance(con.rhs, Const):
            sf.unsupported.append(f"{con.label}: non-constant right-hand side")
            continue
        rhs = con.rhs.value

        if isinstance(con.expr, Dot) and isinstance(con.expr.left, Param):
            vec = prog.param_values.get(con.expr.left.name)
            if vec is None or len(vec) != n:
                sf.unsupported.append(f"{con.label}: unbound parameter")
                continue
            row = [float(v) for v in vec]
            if con.rel == Rel.EQ:
                sf.A.append(row)
                sf.b.append(rhs)
            elif con.rel == Rel.LE:
                sf.G.append(row)
                sf.h.append(rhs)
            else:  # GE  ->  -row w <= -rhs
                sf.G.append([-v for v in row])
                sf.h.append(-rhs)

        elif isinstance(con.expr, Weights):
            # A box constraint on the whole vector expands to n rows.
            for i in range(n):
                row = [0.0] * n
                if con.rel == Rel.LE:
                    row[i] = 1.0
                    sf.G.append(row)
                    sf.h.append(rhs)
                elif con.rel == Rel.GE:
                    row[i] = -1.0
                    sf.G.append(row)
                    sf.h.append(-rhs)
                else:
                    sf.A.append([1.0 if j == i else 0.0 for j in range(n)])
                    sf.b.append(rhs)

        elif isinstance(con.expr, Norm):
            sf.unsupported.append(
                f"{con.label}: L{con.expr.p} norm is not a linear constraint; it needs "
                f"auxiliary variables and is dropped from the solved problem"
            )
        else:
            sf.unsupported.append(f"{con.label}: unsupported constraint form")

    return sf


def _lower_objective(expr: Any, prog: Program, sf: StandardForm, sign: float) -> None:
    """Accumulate an expression into (Q, c). Recurses through +/- and scalar *."""
    n = sf.n

    if isinstance(expr, Quad) and isinstance(expr.matrix, Param):
        M = prog.param_values.get(expr.matrix.name)
        if M is None:
            sf.unsupported.append(f"objective: unbound matrix {expr.matrix.name}")
            return
        # w'Mw corresponds to  ½w'Qw  with Q = 2M.
        for i in range(n):
            for j in range(n):
                sf.Q[i][j] += sign * 2.0 * float(M[i][j])
        return

    if isinstance(expr, Dot) and isinstance(expr.left, Param):
        v = prog.param_values.get(expr.left.name)
        if v is None:
            sf.unsupported.append(f"objective: unbound vector {expr.left.name}")
            return
        for i in range(n):
            sf.c[i] += sign * float(v[i])
        return

    if isinstance(expr, BinOp):
        if expr.op in (Op.ADD, Op.SUB):
            _lower_objective(expr.left, prog, sf, sign)
            _lower_objective(expr.right, prog, sf, sign if expr.op == Op.ADD else -sign)
            return
        if expr.op == Op.MUL:
            if isinstance(expr.left, Const):
                _lower_objective(expr.right, prog, sf, sign * expr.left.value)
                return
            if isinstance(expr.right, Const):
                _lower_objective(expr.left, prog, sf, sign * expr.right.value)
                return
        sf.unsupported.append(f"objective: unsupported operator {expr.op.value}")
        return

    if isinstance(expr, (Sqrt, Norm)):
        sf.unsupported.append(
            f"objective: {type(expr).__name__} is not quadratic; the Sharpe and "
            f"turnover objectives need a reformulation this solver does not perform"
        )
        return

    if isinstance(expr, Const):
        return  # a constant shifts the objective and not the argmin

    sf.unsupported.append(f"objective: unsupported node {type(expr).__name__}")


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------


@dataclass
class SolveResult:
    """
    A candidate solution plus an independent statement about its quality.

    `solved` is a strict claim: the ORIGINAL program was lowered in full (nothing
    in `assumptions` was dropped) AND the returned point passed KKT verification.
    A relaxation that optimizes beautifully is still not the user's problem, and a
    point where the search merely stopped is not an optimum. Callers that key off
    this boolean get the conservative answer; the weights remain available as a
    candidate either way.
    """

    weights: Vector
    objective_value: float
    solved: bool
    kkt_verified: bool = False
    kkt_residuals: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    assumptions: list[str] = field(default_factory=list)
    note: str = ""
    asset_order: tuple[str, ...] = ()

    def allocation(self) -> dict[str, float]:
        return dict(zip(self.asset_order, self.weights))

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "allocation": self.allocation(),
            "objective_value": self.objective_value,
            "solved": self.solved,
            "kkt_verified": self.kkt_verified,
            "kkt_residuals": self.kkt_residuals,
            "iterations": self.iterations,
            "assumptions": self.assumptions,
            "note": self.note,
        }


def _objective(sf: StandardForm, w: Vector) -> float:
    n = sf.n
    quad = 0.5 * sum(w[i] * sf.Q[i][j] * w[j] for i in range(n) for j in range(n))
    lin = sum(sf.c[i] * w[i] for i in range(n))
    return quad + lin


def _project(sf: StandardForm, w: Vector, iters: int = 200) -> Vector:
    """
    Project onto the constraint set by alternating projections (Dykstra-lite).

    Equalities are projected exactly; inequalities are projected only when
    violated. Alternating projection converges for convex sets, which these are.
    It is slow and it is simple enough to reason about, which is the right trade
    when the *verifier* rather than the solver carries the guarantee.
    """
    x = list(w)
    n = sf.n
    for _ in range(iters):
        moved = 0.0
        for row, rhs in zip(sf.A, sf.b):
            nrm = sum(v * v for v in row)
            if nrm < 1e-15:
                continue
            gap = (sum(row[i] * x[i] for i in range(n)) - rhs) / nrm
            if abs(gap) > 1e-15:
                for i in range(n):
                    x[i] -= gap * row[i]
                moved += abs(gap)
        for row, rhs in zip(sf.G, sf.h):
            nrm = sum(v * v for v in row)
            if nrm < 1e-15:
                continue
            viol = (sum(row[i] * x[i] for i in range(n)) - rhs) / nrm
            if viol > 1e-15:
                for i in range(n):
                    x[i] -= viol * row[i]
                moved += viol
        if moved < 1e-14:
            break
    return x


def solve(
    prog: Program,
    *,
    max_iter: int = 20000,
    tol: float = 1e-10,
    require_verified: bool = True,
) -> SolveResult:
    """
    Projected-gradient solve of the emitted program.

    Deliberately unsophisticated. The guarantee comes from `verify_solution`, not
    from this routine -- so the priority here is that it be simple enough to audit,
    not that it be fast.

    By default the program must pass the verification gates before it is solved.
    The KKT sufficiency argument ("this point is a global optimum") leans on Q
    being PSD, which is established by the PSD gate -- solving an unverified
    program and then citing that argument would borrow a guarantee that was never
    issued. Pass require_verified=False only for diagnostics.
    """
    if require_verified:
        cert = _verify_program(prog)
        if not cert.verified:
            failed = ", ".join(g.code for g in cert.failures())
            raise ValueError(
                f"refusing to solve an unverified program (failed gates: {failed}). "
                f"The KKT optimality claim relies on properties the gates establish "
                f"(PSD Sigma, consistent shapes); solving without them would return "
                f"numbers with no statement about their quality. Pass "
                f"require_verified=False only for diagnostics."
            )

    sf = to_standard_form(prog)
    q_psd, q_detail = _is_psd(sf.Q)
    if not q_psd:
        if require_verified:
            raise ValueError(
                f"refusing to solve a non-convex lowered QP: {q_detail}. The PSD gate "
                "must cover the actual objective matrix before KKT can imply a global optimum."
            )
        sf.unsupported.append(f"non-convex lowered Q: {q_detail}")
    n = sf.n
    if n == 0:
        return SolveResult([], 0.0, False, note="empty program")

    result_assumptions = list(sf.unsupported)

    # Step size from the spectral radius bound: 1/L where L is the largest
    # eigenvalue of Q, approximated by the max absolute row sum (Gershgorin).
    L = max(
        (sum(abs(sf.Q[i][j]) for j in range(n)) for i in range(n)), default=1.0
    ) or 1.0
    step = 1.0 / L

    w = _project(sf, [1.0 / n] * n)
    it = 0
    for it in range(1, max_iter + 1):
        grad = [
            sum(sf.Q[i][j] * w[j] for j in range(n)) + sf.c[i] for i in range(n)
        ]
        nxt = _project(sf, [w[i] - step * grad[i] for i in range(n)])
        # Stop on movement in w, NOT on change in the objective.
        #
        # The objective of a quadratic is flat near its optimum: a weight error of
        # 1e-5 changes the objective by order 1e-10. Testing objective change
        # therefore halts while the weights are still visibly wrong, and the error
        # is invisible in the reported objective value. Portfolio variances are
        # around 1e-5 in daily units, which makes this failure particularly easy to
        # miss -- the objective looks converged to ten significant figures.
        delta = max(abs(nxt[i] - w[i]) for i in range(n))
        w = nxt
        if delta < tol:
            break

    reported = _objective(sf, w)
    if sf.sense == Sense.MAXIMIZE:
        reported = -reported

    res = SolveResult(
        weights=w,
        objective_value=reported,
        solved=False,
        iterations=it,
        assumptions=result_assumptions,
        asset_order=sf.asset_order,
    )
    verify_solution(sf, res)
    # `solved` is earned, not assumed: the full program must have lowered (no
    # dropped constraints or objective terms) and the point must pass KKT. A
    # relaxation's optimum answers a different question than the user asked.
    res.solved = res.kkt_verified and not sf.unsupported
    return res


# ---------------------------------------------------------------------------
# KKT verification -- where the guarantee actually lives
# ---------------------------------------------------------------------------


def verify_solution(sf: StandardForm, res: SolveResult, tol: float = 1e-5) -> SolveResult:
    """
    Check the candidate against the KKT conditions.

    The multipliers are not returned by the solver, so they are recovered by
    least squares on the stationarity condition over the *active* set. That
    recovery is itself approximate, which is why `kkt_residuals` reports every
    component rather than a single boolean -- a reader can see which condition is
    slack and by how much.

    Convexity note: Q is PSD (guaranteed by the PSD gate upstream) and the
    constraints are linear, so the problem is convex and KKT is sufficient as well
    as necessary. A point satisfying these conditions is a GLOBAL optimum. Without
    convexity it would only be stationary, and the distinction is the difference
    between "this is the answer" and "the search stopped here".
    """
    q_psd, q_detail = _is_psd(sf.Q)
    if not q_psd:
        res.kkt_verified = False
        res.note = f"KKT is not sufficient: lowered objective is non-convex ({q_detail})"
        return res

    n, w = sf.n, res.weights
    if n == 0:
        return res

    # --- primal feasibility ------------------------------------------------
    eq_res = max(
        (abs(sum(row[i] * w[i] for i in range(n)) - rhs) for row, rhs in zip(sf.A, sf.b)),
        default=0.0,
    )
    ineq_res = max(
        (sum(row[i] * w[i] for i in range(n)) - rhs for row, rhs in zip(sf.G, sf.h)),
        default=0.0,
    )

    # --- active set --------------------------------------------------------
    active: list[int] = [
        k
        for k, (row, rhs) in enumerate(zip(sf.G, sf.h))
        if abs(sum(row[i] * w[i] for i in range(n)) - rhs) < 1e-7
    ]

    # --- stationarity: Qw + c + A'nu + G_act'lambda = 0 ---------------------
    grad = [sum(sf.Q[i][j] * w[j] for j in range(n)) + sf.c[i] for i in range(n)]
    cols: list[Vector] = [list(r) for r in sf.A] + [list(sf.G[k]) for k in active]

    stat_res = max((abs(g) for g in grad), default=0.0)
    dual_res = 0.0
    if cols:
        # Solve min || grad + sum_k mult_k * col_k ||^2 via the normal equations.
        m = len(cols)
        M = [[sum(cols[a][i] * cols[b][i] for i in range(n)) for b in range(m)] for a in range(m)]
        rhs_vec = [-sum(cols[a][i] * grad[i] for i in range(n)) for a in range(m)]
        mults = _least_squares(M, rhs_vec)
        resid = [
            grad[i] + sum(mults[a] * cols[a][i] for a in range(m)) for i in range(n)
        ]
        stat_res = max((abs(v) for v in resid), default=0.0)
        # Dual feasibility applies only to the inequality multipliers, which sit
        # after the equality ones. Their sign convention: for G w <= h written as
        # an active equality, the multiplier must be non-negative.
        n_eq = len(sf.A)
        ineq_mults = mults[n_eq:]
        dual_res = max((-mu for mu in ineq_mults), default=0.0)

    # --- complementary slackness -------------------------------------------
    #
    # Not computed as a separate residual, and the reason is worth stating rather
    # than leaving as a silent omission: multipliers are recovered only over the
    # active set, so every inactive constraint has multiplier exactly zero by
    # construction and lambda_i(Gw - h)_i vanishes identically. Complementary
    # slackness is therefore satisfied by how the multipliers are built, not
    # verified independently -- which is a weaker position than the other three
    # conditions and is flagged here so it is not mistaken for a check.
    scale = max(1.0, max((abs(g) for g in grad), default=1.0))
    res.kkt_residuals = {
        "stationarity": stat_res / scale,
        "primal_equality": eq_res,
        "primal_inequality": max(ineq_res, 0.0),
        "dual_feasibility": max(dual_res, 0.0),
    }
    res.kkt_verified = (
        stat_res / scale < tol
        and eq_res < tol
        and ineq_res < tol
        and dual_res < tol
    )
    if not res.kkt_verified:
        worst = max(res.kkt_residuals.items(), key=lambda kv: kv[1])
        res.note = (
            f"KKT conditions not satisfied to {tol:g}; largest residual is "
            f"{worst[0]} at {worst[1]:.3e}. The returned point is where the search "
            f"stopped, not a certified optimum."
        )
    else:
        res.note = (
            "KKT conditions satisfied. The problem is convex (PSD Q, linear "
            "constraints), so these conditions are sufficient and this point is a "
            "global optimum of the program as lowered."
        )
    if sf.unsupported:
        res.note += (
            f" NOTE: {len(sf.unsupported)} program element(s) could not be lowered and "
            f"were dropped, so this optimizes a RELAXATION of the emitted program."
        )
    return res


def _least_squares(M: Matrix, rhs: Vector) -> Vector:
    """Solve M x = rhs with Tikhonov damping; M is a Gram matrix and may be singular."""
    m = len(M)
    if m == 0:
        return []
    damped = [[M[i][j] + (1e-12 if i == j else 0.0) for j in range(m)] for i in range(m)]
    # Gaussian elimination with partial pivoting.
    aug = [damped[i] + [rhs[i]] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-14:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(col + 1, m):
            f = aug[r][col] / aug[col][col]
            for c2 in range(col, m + 1):
                aug[r][c2] -= f * aug[col][c2]
    x = [0.0] * m
    for i in range(m - 1, -1, -1):
        if abs(aug[i][i]) < 1e-14:
            continue
        x[i] = (aug[i][m] - sum(aug[i][j] * x[j] for j in range(i + 1, m))) / aug[i][i]
    return x


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def solve_and_report(prog: Program) -> str:
    res = solve(prog)
    lines = [
        f"solved       : {res.solved} in {res.iterations} iterations",
        f"KKT verified : {res.kkt_verified}",
        f"objective    : {res.objective_value:.8f}",
        "allocation   :",
    ]
    for sym, wt in res.allocation().items():
        lines.append(f"    {sym:<10} {wt: .6f}")
    lines.append("KKT residuals:")
    for k, v in sorted(res.kkt_residuals.items()):
        lines.append(f"    {k:<20} {v:.3e}")
    if res.assumptions:
        lines.append("dropped from the solved problem:")
        for a in res.assumptions:
            lines.append(f"    ! {a}")
    lines.append(res.note)
    return "\n".join(lines)
