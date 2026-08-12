"""
The machine-checked shell. Nine gates, each re-run on every program:

    DIM       dimensional homogeneity           rate + variance is ill-formed
    MEASURE   physical vs risk-neutral          P and Q do not mix
    HORIZON   estimation frequency              a daily vol and a monthly vol do not mix
    SHAPE     parameter shapes agree with n
    PSD       covariance is a real covariance   symmetric, positive semidefinite
    FIN-VAC   no vacuous constraints            a bound that cannot bind
    FIN-BND   no collapsed coordinates          two lots under one variable
    FIN-ARITY no dropped positions              the program covers the whole book
    FEAS      no detectable contradiction       necessary conditions only

What this shell does NOT check, and what therefore sits in the trusted base, is
stated in DESIGN_FINANCE.md section 4. Briefly: it cannot check that a Phi entry
denotes what it claims, that the extractor read the source correctly, or that the
estimated Sigma resembles the future. A certificate means the program is a
well-formed, dimensionally sound, measure-consistent, feasible, non-degenerate
encoding of the blueprint -- a claim about the STATEMENT of the allocation problem,
not about its answer.

Stdlib only: the linear algebra below is implemented directly so the guarantee
does not depend on a numerical library's version-dependent behaviour.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from fin.algebra import (
    Const,
    Dim,
    Dot,
    Expr,
    Horizon,
    Measure,
    Param,
    Program,
    Rel,
    Weights,
)
from fin.ir import MappingConfidence, PortfolioBlueprint
from fin.phi_fin import PhiFin


@dataclass
class GateResult:
    code: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "passed": self.passed, "detail": self.detail}


@dataclass
class Certificate:
    """
    The audit artifact: it records what was checked, what passed, and --
    explicitly -- what was assumed rather than verified.
    """

    program_hash: str
    blueprint_hash: str
    verified: bool
    gates: list[GateResult] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    trusted_base: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_hash": self.program_hash,
            "blueprint_hash": self.blueprint_hash,
            "verified": self.verified,
            "gates": [g.to_dict() for g in self.gates],
            "assumptions": self.assumptions,
            "trusted_base": self.trusted_base,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def failures(self) -> list[GateResult]:
        return [g for g in self.gates if not g.passed]


TRUSTED_BASE = [
    "Phi-table entry semantic correctness (fin/phi_fin.py): the shell checks that a "
    "mapping exists and is EXACT; it does not and cannot check that 'realized volatility' "
    "denotes the estimator the desk actually used. A single wrong EXACT entry yields "
    "programs that are dimensionally sound, feasible, gate-passing, and false.",
    "Extractor fidelity (fin/extractors.py): everything downstream is consistent with the "
    "extracted blueprint. A dropped position or mis-parsed currency propagates silently; "
    "there is no round trip back to the source document.",
    "Statistical adequacy of the estimates: Sigma and mu are moments whose "
    "construction is recorded in program assumptions (sample estimate or supplied). "
    "The shell checks that Sigma is a valid covariance matrix, not that it is a good "
    "forecast. Stationarity is assumed and is routinely false in the tails.",
    "Solver behaviour: fin/solver.py solves verified programs and checks the result "
    "against the KKT conditions independently of the search, but a verified program "
    "certificate by itself says nothing about any allocation. Only SolveResult.solved "
    "-- full lowering plus KKT -- carries the optimality claim, and it is a claim "
    "about the program as written, not about the market.",
]


class ProgramVerifier:
    """Runs all gates. Deterministic; no I/O; no randomness."""

    def verify(
        self, prog: Program, bp: Optional[PortfolioBlueprint] = None
    ) -> Certificate:
        gates: list[GateResult] = [
            self._gate_dim(prog),
            self._gate_measure(prog),
            self._gate_horizon(prog),
            self._gate_shape(prog),
            self._gate_psd(prog),
            self._gate_vacuous(prog),
            self._gate_binder(prog),
            self._gate_arity(prog, bp),
            self._gate_feasible(prog),
        ]
        return Certificate(
            program_hash=prog.content_hash(),
            blueprint_hash=str(prog.metadata.get("blueprint_hash", "")),
            verified=all(g.passed for g in gates),
            gates=gates,
            assumptions=list(prog.assumptions),
            trusted_base=TRUSTED_BASE,
            metadata={
                "n_assets": prog.n_assets,
                "n_constraints": len(prog.constraints),
                "objective": prog.objective.label if prog.objective else None,
                "nonblocking_hazards": (
                    [
                        {
                            "code": h.code,
                            "message": h.message,
                            "subject": h.subject,
                        }
                        for h in bp.hazards
                        if not h.blocking
                    ]
                    if bp
                    else []
                ),
                "partial_mappings": (
                    [
                        f"{position.symbol}: {position.raw_asset_class!r} -> {entry.primitive}"
                        for position in bp.positions
                        if (entry := PhiFin.asset(position.raw_asset_class)) is not None
                        and entry.confidence == MappingConfidence.PARTIAL
                    ]
                    if bp
                    else []
                ),
            },
        )

    # -- DIM: dimensional homogeneity ---------------------------------------

    def _gate_dim(self, prog: Program) -> GateResult:
        problems: list[str] = []

        if prog.objective is not None:
            d = prog.objective.expr.dim()
            if d == Dim.INVALID:
                problems.append(
                    f"objective {prog.objective.label!r} is dimensionally inhomogeneous "
                    f"(an addition or subtraction mixes incompatible units)"
                )

        for c in prog.constraints:
            ld, rd = c.expr.dim(), c.rhs.dim()
            if Dim.INVALID in (ld, rd):
                problems.append(f"constraint {c.label!r} contains an invalid subexpression")
            elif ld != rd:
                problems.append(
                    f"constraint {c.label!r} compares {ld.value} to {rd.value}"
                )

        return GateResult(
            "DIM",
            not problems,
            "; ".join(problems) or "all expressions dimensionally homogeneous",
        )

    # -- MEASURE: physical vs risk-neutral -----------------------------------

    def _gate_measure(self, prog: Program) -> GateResult:
        """
        Reject programs that mix probability measures.

        A historical covariance matrix answers "how have these assets co-moved?".
        An implied covariance answers "what does the option market charge to insure
        against their co-movement?". Both are legitimate; combining them in one
        expression answers neither question.

        This is the only gate that can see that error. A Sigma with implied
        volatilities on the diagonal and historical correlations off it is
        symmetric, positive definite, correctly shaped and dimensionally
        homogeneous -- DIM, SHAPE, PSD and FEAS all pass. The resulting optimizer
        systematically over-hedges, because implied volatility exceeds realized by
        the variance risk premium, and nothing in the output says so.

        MIXED quantities (a deliberate crossing such as the variance risk premium
        itself) are rejected here too. They are valid diagnostics and invalid
        program inputs, and the distinction is the point: you may compute
        sigma_Q^2 - sigma_P^2 and report it; you may not optimize against it.
        """
        problems: list[str] = []

        def describe(e: Expr, where: str) -> None:
            m = e.measure()
            if m == Measure.INVALID:
                problems.append(
                    f"{where} mixes physical and risk-neutral quantities "
                    f"({_measure_inventory(e)}); the result belongs to neither "
                    f"distribution"
                )
            elif m == Measure.MIXED:
                problems.append(
                    f"{where} is an explicit cross-measure diagnostic "
                    f"({_measure_inventory(e)}); valid to report, invalid to "
                    f"optimize against"
                )

        if prog.objective is not None:
            describe(prog.objective.expr, f"objective {prog.objective.label!r}")
        for c in prog.constraints:
            describe(c.expr, f"constraint {c.label!r} (lhs)")
            describe(c.rhs, f"constraint {c.label!r} (rhs)")
            lm, rm = c.expr.measure(), c.rhs.measure()
            if lm.is_measured() and rm.is_measured() and lm != rm:
                problems.append(
                    f"constraint {c.label!r} compares a {lm.value}-measure quantity "
                    f"to a {rm.value}-measure one"
                )

        measures = {
            p.name: p.meas.value
            for p in prog.params.values()
            if p.meas.is_measured()
        }
        detail = "; ".join(problems) or (
            "all expressions live under a single measure"
            + (f" (params: {measures})" if measures else "")
        )
        return GateResult("MEASURE", not problems, detail)

    # -- HORIZON: estimation frequency ---------------------------------------

    def _gate_horizon(self, prog: Program) -> GateResult:
        """
        Reject programs that mix estimation frequencies.

        A volatility estimated from daily returns and one estimated from monthly
        returns are both VOLATILITY and both PHYSICAL. DIM cannot see the difference;
        neither can MEASURE. They differ by a factor of sqrt(21), and combining them
        produces a program that is dimensionally homogeneous, single-measure,
        correctly shaped, positive definite and feasible -- and wrong.

        Horizon mismatch causes more real desk errors than P/Q mixing does, and it is
        the root cause of the xP-versus-sqrt(P) family of bugs. `Scaling` in
        fin/stats.py says how to CONVERT between frequencies; this gate checks that a
        conversion which never happened cannot be silently assumed.
        """
        problems: list[str] = []

        def describe(e: Expr, where: str) -> None:
            if e.horizon() == Horizon.INVALID:
                problems.append(
                    f"{where} mixes estimation frequencies ({_horizon_inventory(e)}); "
                    f"the quantities were measured over different periods and were "
                    f"never converted to a common one"
                )

        if prog.objective is not None:
            describe(prog.objective.expr, f"objective {prog.objective.label!r}")
        for c in prog.constraints:
            describe(c.expr, f"constraint {c.label!r} (lhs)")
            describe(c.rhs, f"constraint {c.label!r} (rhs)")
            lh, rh = c.expr.horizon(), c.rhs.horizon()
            if lh.is_dated() and rh.is_dated() and lh != rh:
                problems.append(
                    f"constraint {c.label!r} compares a {lh.value} quantity to a "
                    f"{rh.value} one"
                )

        horizons = {
            p.name: p.horiz.value for p in prog.params.values() if p.horiz.is_dated()
        }
        detail = "; ".join(problems) or (
            "all expressions share one estimation frequency"
            + (f" (params: {horizons})" if horizons else "")
        )
        return GateResult("HORIZON", not problems, detail)

    # -- shape consistency --------------------------------------------------

    def _gate_shape(self, prog: Program) -> GateResult:
        n = prog.n_assets
        problems: list[str] = []
        for name, p in prog.params.items():
            if p.shape == (n,):
                v = prog.param_values.get(name)
                if v is not None and len(v) != n:
                    problems.append(f"{name}: declared ({n},) but bound length {len(v)}")
            elif p.shape == (n, n):
                v = prog.param_values.get(name)
                if v is not None and (len(v) != n or any(len(r) != n for r in v)):
                    problems.append(f"{name}: declared ({n},{n}) but bound value is ragged")
            else:
                problems.append(f"{name}: shape {p.shape} incompatible with n={n}")
        if len(prog.asset_order) != n:
            problems.append(f"asset_order has {len(prog.asset_order)} names for n={n}")

        # Every bound value must be a finite number. NaN passes every comparison
        # gate silently (NaN < x is False), so an unchecked NaN here would emerge
        # inside a verified certificate. This gate fails closed instead.
        for name in sorted(prog.param_values):
            if not _all_finite(prog.param_values[name]):
                problems.append(f"{name}: bound value contains non-finite entries (NaN/Inf)")
        for label, expr in _program_expressions(prog):
            for value in _constant_values(expr):
                if not math.isfinite(value):
                    problems.append(f"{label}: AST constant is non-finite (NaN/Inf)")

        return GateResult("SHAPE", not problems, "; ".join(problems) or "all parameter shapes agree")

    # -- PSD: is Sigma a covariance matrix at all ---------------------------

    def _gate_psd(self, prog: Program) -> GateResult:
        matrices = [
            (name, value)
            for name, param in prog.params.items()
            if param.shape == (prog.n_assets, prog.n_assets)
            and param.unit == Dim.VARIANCE
            and (value := prog.param_values.get(name)) is not None
        ]
        if not matrices:
            return GateResult("PSD", True, "no covariance matrix in program (vacuously passes)")
        details: list[str] = []
        for name, S in matrices:
            n = len(S)
            # Explicit non-finite rejection BEFORE any comparison. NaN makes every
            # comparison below evaluate False, which without this check reads as
            # "no violation found" -- the classic false accept.
            for i in range(n):
                for j in range(len(S[i])):
                    if not math.isfinite(S[i][j]):
                        return GateResult(
                            "PSD",
                            False,
                            f"{name} contains a non-finite entry at ({i},{j}); it is not a "
                            f"covariance matrix",
                        )
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(S[i][j] - S[j][i]) > 1e-9 * max(1.0, abs(S[i][j])):
                        return GateResult("PSD", False, f"{name} is not symmetric at ({i},{j})")
            for i in range(n):
                if S[i][i] < -1e-12:
                    return GateResult(
                        "PSD", False, f"{name} has negative variance at asset {i}"
                    )
            ok, detail = _is_psd(S)
            if not ok:
                return GateResult("PSD", False, detail.replace("Sigma", name))
            details.append(detail.replace("Sigma", name))
        return GateResult("PSD", True, "; ".join(details))

    # -- FIN-VAC: vacuous constraint (EQ-VAC analog) ------------------------

    def _gate_vacuous(self, prog: Program) -> GateResult:
        """
        A constraint that cannot bind is not a constraint. `sum(w) <= 1e9` under a
        budget of 1 looks like risk control on a compliance report and constrains
        nothing. A vacuous constraint is the economic twin of a tautology.
        """
        vac: list[str] = []
        for c in prog.constraints:
            rhs = c.rhs
            if not isinstance(rhs, Const):
                continue
            # A weight box or group cap at or beyond total gross exposure is inert.
            if c.rel == Rel.LE and rhs.value >= 1.0 and _touches_weights(c.expr):
                if isinstance(c.expr, (Weights, Dot)):
                    vac.append(f"{c.label!r}: upper bound {rhs.value:g} >= 1 cannot bind")
            if c.rel == Rel.GE and rhs.value <= -1.0 and _touches_weights(c.expr):
                vac.append(f"{c.label!r}: lower bound {rhs.value:g} <= -1 cannot bind")
        return GateResult(
            "FIN-VAC", not vac, "; ".join(vac) or "no vacuous constraints"
        )

    # -- FIN-BND: collapsed decision coordinates (EQ-BND analog) ------------

    def _gate_binder(self, prog: Program) -> GateResult:
        """
        Two distinct instruments must not share a coordinate of w. Duplicate
        symbols in the asset order silently sum two books into one variable,
        producing a strictly weaker program that still looks complete.
        """
        seen: dict[str, int] = {}
        dups: list[str] = []
        for s in prog.asset_order:
            seen[s] = seen.get(s, 0) + 1
        for s, k in seen.items():
            if k > 1:
                dups.append(f"{s} appears {k}x")
        return GateResult(
            "FIN-BND",
            not dups,
            "; ".join(dups) or f"{len(seen)} distinct instruments over {prog.n_assets} coordinates",
        )

    # -- FIN-ARITY: dimension loss (EQ-ARITY analog) ------------------------

    def _gate_arity(self, prog: Program, bp: Optional[PortfolioBlueprint]) -> GateResult:
        """
        The program must range over the whole book. If translation dropped
        positions, the emitted program optimizes a sub-portfolio while claiming to
        describe the portfolio -- strictly weaker, and invisible once the blueprint
        is out of scope.
        """
        if bp is None:
            return GateResult("FIN-ARITY", True, "no blueprint supplied for comparison")
        if prog.n_assets != bp.n_assets:
            return GateResult(
                "FIN-ARITY",
                False,
                f"program ranges over {prog.n_assets} assets but the book holds "
                f"{bp.n_assets}; the emitted program is strictly weaker than the portfolio "
                f"it claims to describe",
            )
        missing = set(bp.symbols) - set(prog.asset_order)
        if missing:
            return GateResult("FIN-ARITY", False, f"positions dropped: {sorted(missing)}")
        return GateResult("FIN-ARITY", True, f"all {bp.n_assets} positions represented")

    # -- FEAS: the constraint set is non-empty ------------------------------

    def _gate_feasible(self, prog: Program) -> GateResult:
        """
        Necessary-condition feasibility check over the linear constraints.

        This is not a full LP solve -- deliberately, since a full simplex in stdlib
        would be a large trusted component of its own. It checks the conditions that
        catch common mandate contradictions:

          (a) budget vs box:      n * upper >= total >= n * lower
          (b) partition group caps: sum of group caps >= total
          (c) partition group floors: sum of group floors <= total
          (d) direct contradiction: same group capped below its own floor

        A pass here means "no contradiction detected among these conditions", which
        is weaker than "feasible". The certificate says so rather than overclaiming.
        """
        n = prog.n_assets
        totals: list[float] = []
        lower: Optional[float] = None
        upper: Optional[float] = None
        caps: dict[str, float] = {}
        floors: dict[str, float] = {}
        groups: dict[str, list[float]] = {}
        problems: list[str] = []

        for c in prog.constraints:
            if not isinstance(c.rhs, Const):
                continue
            v = c.rhs.value
            if isinstance(c.expr, Dot) and isinstance(c.expr.left, Param):
                pname = c.expr.left.name
                if pname == "ones" and c.rel == Rel.EQ:
                    totals.append(v)
                elif pname.startswith("g_"):
                    key = pname[2:]
                    raw_group = prog.param_values.get(pname)
                    if isinstance(raw_group, list) and all(
                        isinstance(x, (int, float)) for x in raw_group
                    ):
                        groups[key] = [float(x) for x in raw_group]
                    if c.rel == Rel.LE:
                        caps[key] = min(caps.get(key, math.inf), v)
                    elif c.rel == Rel.GE:
                        floors[key] = max(floors.get(key, -math.inf), v)
            elif isinstance(c.expr, Weights):
                if c.rel == Rel.GE:
                    lower = max(lower, v) if lower is not None else v
                elif c.rel == Rel.LE:
                    upper = min(upper, v) if upper is not None else v

        total: Optional[float] = totals[0] if totals else None
        if total is not None and any(abs(v - total) > 1e-9 for v in totals[1:]):
            problems.append(
                "conflicting weight-sum equalities: "
                + ", ".join(f"{v:g}" for v in sorted(set(totals)))
            )

        if total is not None:
            if upper is not None and n * upper < total - 1e-9:
                problems.append(
                    f"budget {total:g} unreachable: {n} assets capped at {upper:g} each "
                    f"sum to at most {n * upper:g}"
                )
            if lower is not None and n * lower > total + 1e-9:
                problems.append(
                    f"budget {total:g} unreachable: {n} assets floored at {lower:g} each "
                    f"sum to at least {n * lower:g}"
                )
            # Floors/caps can be combined only where their indicators form a
            # partition. Summing overlapping groups is unsound: Technology may
            # be a subset of Equity. Conversely, caps on a partition directly
            # bound every coordinate and catch the common "30% + 30% < 100%"
            # mandate contradiction.
            floor_groups = [k for k in floors if k in groups]
            cap_groups = [k for k in caps if k in groups]
            if _partition(groups, floor_groups, n) and sum(floors[k] for k in floor_groups) > total + 1e-9:
                problems.append(
                    f"partition group floors sum to {sum(floors[k] for k in floor_groups):g} "
                    f"> budget {total:g}"
                )
            if _partition(groups, cap_groups, n) and sum(caps[k] for k in cap_groups) < total - 1e-9:
                problems.append(
                    f"partition group caps sum to {sum(caps[k] for k in cap_groups):g} "
                    f"< budget {total:g}"
                )
            # A parent cap also conflicts with floors on disjoint children.
            # Example: Equity <= 50%, Technology >= 40%, Healthcare >= 40%.
            # The child floors overlap the parent but not each other, forcing at
            # least 80% Equity. We intentionally do not sum overlapping floors:
            # that would reject feasible nested mandates.
            for cap_name, cap in caps.items():
                if cap_name not in groups:
                    continue
                child_floors = [
                    name
                    for name in floors
                    if name in groups and _subset(groups[name], groups[cap_name])
                ]
                if _overlap(groups, child_floors):
                    problems.append(
                        f"overlapping floors inside group cap {cap_name!r} require a full "
                        "linear feasibility proof; bounded FEAS refuses to certify them"
                    )
                elif sum(floors[name] for name in child_floors) > cap + 1e-9:
                    problems.append(
                        f"disjoint floors inside group cap {cap_name!r} sum to "
                        f"{sum(floors[name] for name in child_floors):g} > cap {cap:g}"
                    )

        if lower is not None and upper is not None and lower > upper + 1e-9:
            problems.append(f"weight box is empty: lower {lower:g} > upper {upper:g}")

        for k in set(caps) & set(floors):
            if floors[k] > caps[k] + 1e-9:
                problems.append(
                    f"group {k!r} floored at {floors[k]:g} but capped at {caps[k]:g}"
                )

        detail = "; ".join(problems) or (
            "no contradiction detected among budget, box, and group conditions "
            "(necessary conditions only -- not a full feasibility proof)"
        )
        return GateResult("FEAS", not problems, detail)


def _partition(groups: dict[str, list[float]], names: list[str], n: int) -> bool:
    """Whether named 0/1 group indicators are a disjoint cover of all assets."""
    if not names:
        return False
    vectors = [groups[name] for name in names]
    if any(len(vector) != n for vector in vectors):
        return False
    return all(
        abs(sum(vector[i] for vector in vectors) - 1.0) <= 1e-12
        and all(value in (0.0, 1.0) for value in (vector[i] for vector in vectors))
        for i in range(n)
    )


def _subset(child: list[float], parent: list[float]) -> bool:
    return len(child) == len(parent) and all(
        value <= container + 1e-12 for value, container in zip(child, parent)
    )


def _disjoint(groups: dict[str, list[float]], names: list[str]) -> bool:
    if not names:
        return False
    vectors = [groups[name] for name in names]
    return all(sum(vector[i] for vector in vectors) <= 1.0 + 1e-12 for i in range(len(vectors[0])))


def _overlap(groups: dict[str, list[float]], names: list[str]) -> bool:
    return bool(names) and not _disjoint(groups, names)


# ---------------------------------------------------------------------------
# Numerical helpers -- explicit, stdlib, deterministic
# ---------------------------------------------------------------------------


def _is_psd(S: Sequence[Sequence[float]], tol: float = 1e-10) -> tuple[bool, str]:
    """
    Positive-semidefiniteness by attempted Cholesky with a jitter fallback.

    A pure-Cholesky test rejects the boundary case of a genuinely singular but
    valid covariance matrix (which arises whenever n_obs <= n_assets, i.e. very
    often). So: try plain Cholesky; on failure, retry with a small diagonal jitter,
    and report the distinction rather than collapsing it. A matrix that needs
    jitter is PSD-but-singular, which is a legitimate covariance matrix and an
    illegitimate input to an unregularized minimum-variance solve. The certificate
    records which case obtained.
    """
    n = len(S)
    if n == 0:
        return True, "empty matrix"
    if _cholesky_ok(S, 0.0, tol):
        return True, f"Sigma is positive definite ({n}x{n}, Cholesky succeeded)"
    scale = max((abs(S[i][i]) for i in range(n)), default=1.0) or 1.0
    if _cholesky_ok(S, scale * 1e-10, tol):
        return (
            True,
            f"Sigma is positive semidefinite but singular ({n}x{n}); minimum-variance "
            f"solutions are not unique and require regularization or a shrinkage "
            f"estimator to be stable",
        )
    return False, f"Sigma is not positive semidefinite ({n}x{n}); it is not a covariance matrix"


def _cholesky_ok(S: Sequence[Sequence[float]], jitter: float, tol: float) -> bool:
    n = len(S)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                d = S[i][i] + jitter - s
                if d < -tol:
                    return False
                L[i][j] = math.sqrt(max(d, 0.0))
                if L[i][j] == 0.0 and jitter == 0.0:
                    return False
            else:
                if L[j][j] == 0.0:
                    return False
                L[i][j] = (S[i][j] - s) / L[j][j]
    return True


def _measure_inventory(e: Expr) -> str:
    """
    Name the measured leaves inside an expression, so a MEASURE failure points at
    the actual parameters rather than reporting an abstract conflict. Without this
    the gate says "something is mixed" and leaves the user to find it.
    """
    found: list[str] = []

    def walk(node: Any) -> None:
        m = getattr(node, "meas", None)
        name = getattr(node, "name", None)
        if isinstance(m, Measure) and m.is_measured() and name:
            found.append(f"{name}:{m.value}")
        for attr in ("left", "right", "inner", "matrix", "vector", "expr"):
            sub = getattr(node, attr, None)
            if sub is not None:
                walk(sub)

    walk(e)
    return ", ".join(sorted(set(found))) or "no named measured parameters"


def _horizon_inventory(e: Expr) -> str:
    """Name the frequency-bearing leaves, so a HORIZON failure points at the params."""
    found: list[str] = []

    def walk(node: Any) -> None:
        h = getattr(node, "horiz", None)
        name = getattr(node, "name", None)
        if isinstance(h, Horizon) and h.is_dated() and name:
            found.append(f"{name}:{h.value}")
        for attr in ("left", "right", "inner", "matrix", "vector", "expr"):
            sub = getattr(node, attr, None)
            if sub is not None:
                walk(sub)

    walk(e)
    return ", ".join(sorted(set(found))) or "no named frequency-bearing parameters"


def _touches_weights(e: Expr) -> bool:
    return "w" in e.leaves() or isinstance(e, Weights)


def _all_finite(v: Any) -> bool:
    """True if every numeric leaf of a (nested) bound value is a finite float."""
    if isinstance(v, (int, float)):
        return math.isfinite(float(v))
    if isinstance(v, (list, tuple)):
        return all(_all_finite(x) for x in v)
    return True


def _program_expressions(prog: Program) -> list[tuple[str, Expr]]:
    out: list[tuple[str, Expr]] = []
    if prog.objective is not None:
        out.append((f"objective {prog.objective.label!r}", prog.objective.expr))
    for constraint in prog.constraints:
        out.append((f"constraint {constraint.label!r} lhs", constraint.expr))
        out.append((f"constraint {constraint.label!r} rhs", constraint.rhs))
    return out


def _constant_values(expr: Expr) -> list[float]:
    """Collect numeric AST constants without relying on a particular node name."""
    out: list[float] = []
    if isinstance(expr, Const):
        out.append(expr.value)
    for attr in ("left", "right", "inner", "matrix", "vector", "expr"):
        child = getattr(expr, attr, None)
        if isinstance(child, Expr):
            out.extend(_constant_values(child))
    return out


def verify(prog: Program, bp: Optional[PortfolioBlueprint] = None) -> Certificate:
    return ProgramVerifier().verify(prog, bp)
