"""
The optimization algebra -- the target language.

A formal language whose well-formedness is machine-checkable, into which the
source object is translated by a structure-preserving map. A portfolio becomes a
`Program`: decision variables, an objective, and constraints, over named parameter
blocks.

Design commitments
------------------
1. **Every expression carries a Dim.** Dimensional analysis is this project's
   type checker. A term that adds a rate to a variance is rejected the way a
   badly-typed term is rejected in any typed language. Finance is full of silent
   dimensional errors -- a Sharpe ratio computed with an annual rf and daily vol
   is the canonical one -- and this is the cheapest place to catch them.

2. **Expressions are immutable and hashable**, so canonical forms and content
   hashes are stable.

3. **Three renderings from one AST**: LaTeX for humans, a solver-agnostic dict for
   execution, and (via fin/tensor.py) a fixed-width numeric encoding for model
   training. The AST is the single source of truth; nothing is written twice.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union


class Dim(Enum):
    """
    Dimension of an expression, in units of return.

    SCALAR              dimensionless (weights, ratios, counts)
    RATE                first moment: a return per period
    VARIANCE            second moment: return^2 per period
    VOLATILITY          sqrt(VARIANCE): return per sqrt(period)
    MONEY               currency amount
    RATE_PER_VARIANCE   the risk-aversion coefficient lambda

    RATE_PER_VARIANCE exists for exactly one reason, and it is the reason the
    lattice needed a compound dimension at all. The mean-variance objective

        maximize  mu'w - (lambda/2) w'Sigma w

    subtracts a VARIANCE term from a RATE term, which is ill-formed -- unless
    lambda itself carries units of RATE/VARIANCE, which is precisely what makes
    the trade-off meaningful. Without this dimension the objective can never be
    expressed validly, and lambda looks like a free dimensionless knob rather than
    the exchange rate between return and risk that it actually is.

    The multiplication rule RATE_PER_VARIANCE x VARIANCE -> RATE is what closes it.
    """

    SCALAR = "scalar"
    RATE = "rate"
    VARIANCE = "variance"
    VOLATILITY = "volatility"
    MONEY = "money"
    RATE_PER_VARIANCE = "rate_per_variance"
    # An option Greek: money per unit of volatility (vega = d price / d sigma). Like
    # RATE_PER_VARIANCE, a compound dimension that keeps a derivative from being added
    # to the price it differentiates. The rule MONEY_PER_VOLATILITY x VOLATILITY -> MONEY
    # closes it (a vega P&L from a vol move).
    MONEY_PER_VOLATILITY = "money_per_volatility"
    INVALID = "invalid"


class Measure(Enum):
    """
    The probability measure a quantity lives under.

    This is the second axis of the type system, orthogonal to `Dim`. Dimensional
    analysis catches "you added a rate to a variance"; measure analysis catches
    "you added a real-world expectation to a risk-neutral one". Both are category
    errors that produce a well-formed, plausible, wrong number.

    PHYSICAL (P)
        Estimated from realized history. Sample means, sample covariance, EWMA and
        GARCH volatility, betas, drawdowns -- everything derived from what actually
        happened.

    RISK_NEUTRAL (Q)
        Extracted from derivative prices. Implied volatility, the risk-neutral
        density, model-free implied variance. These are the market's *pricing*
        distribution, which is the physical distribution reweighted by investors'
        marginal utility. Under Q the drift of every asset is the risk-free rate,
        which is not a claim about the world.

    NEUTRAL
        Measure-free: portfolio weights, asset counts, indicator vectors, budget
        totals, concentration indices. These combine with anything and inherit the
        other operand's measure -- which is what makes w'Sigma w a P-measure
        variance when Sigma is P.

    MIXED
        The result of a *deliberate* crossing, such as the variance risk premium
        sigma_Q^2 - sigma_P^2. Legitimate as a diagnostic and meaningless as an
        input to an optimization program, so it is representable but not composable.

    INVALID
        An accidental crossing. This is the error state the gate exists to catch.

    Why this matters concretely
    --------------------------
    Implied volatility exceeds subsequent realized volatility on equity indices
    essentially always -- the variance risk premium, typically 2 to 4 volatility
    points. Putting implied vols on the diagonal of a historical covariance matrix
    produces a matrix that is symmetric, positive definite, correctly shaped and
    dimensionally sound. It passes every other gate in this system. It is also a
    silent mixture of two distributions that answer different questions, and the
    optimizer built on it will systematically over-hedge.

    No other check in the pipeline can see that error. This one can.
    """

    PHYSICAL = "P"
    RISK_NEUTRAL = "Q"
    NEUTRAL = "neutral"
    MIXED = "mixed"
    INVALID = "invalid"

    def is_measured(self) -> bool:
        """True for quantities that carry a real probability measure."""
        return self in (Measure.PHYSICAL, Measure.RISK_NEUTRAL)


def combine_measures(a: "Measure", b: "Measure") -> "Measure":
    """
    Measure of a binary combination.

    NEUTRAL is the identity: a weight vector times a physical covariance is
    physical. Two quantities under the same measure stay there. Two under
    *different* measures are INVALID -- and that is the whole point, because the
    alternative is silently producing a number that belongs to neither
    distribution.

    MIXED is absorbing rather than infectious-to-invalid: once a quantity is
    explicitly a cross-measure diagnostic, further arithmetic on it stays a
    diagnostic. It is barred from programs by the gate, not by the algebra.
    """
    if Measure.INVALID in (a, b):
        return Measure.INVALID
    if a == Measure.NEUTRAL:
        return b
    if b == Measure.NEUTRAL:
        return a
    if Measure.MIXED in (a, b):
        return Measure.MIXED
    if a == b:
        return a
    return Measure.INVALID


class Horizon(Enum):
    """
    The estimation frequency a quantity was measured at -- the THIRD type axis.

    `Dim` catches "you added a rate to a variance". `Measure` catches "you added a
    real-world expectation to a risk-neutral one". Neither can see the error this
    axis exists for: a volatility estimated from daily returns and one estimated
    from monthly returns are both VOLATILITY and both PHYSICAL, so they add
    silently -- and they differ by a factor of sqrt(21).

    This is the most common horizon error in practice, and it is the root cause of
    the whole xP-versus-sqrt(P) family of bugs that the `Scaling` axis in
    fin/stats.py exists to prevent. Scaling says how to CONVERT between frequencies;
    Horizon records which frequency a number is actually at, so a conversion that
    never happened cannot be hidden.

    UNSPECIFIED is the identity, exactly as NEUTRAL is for Measure: a weight vector,
    a count or a budget total has no estimation frequency and combines with anything.
    INVALID is the error state -- an accidental mixture of two frequencies.
    """

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    ANNUAL = "annual"
    UNSPECIFIED = "unspecified"
    INVALID = "invalid"

    def is_dated(self) -> bool:
        """Whether this quantity actually carries an estimation frequency."""
        return self not in (Horizon.UNSPECIFIED, Horizon.INVALID)

    @classmethod
    def from_periodicity(cls, p: Any) -> "Horizon":
        """Map an ir.Periodicity onto this axis. UNKNOWN becomes UNSPECIFIED."""
        try:
            return cls(p.value)
        except (ValueError, AttributeError):
            return cls.UNSPECIFIED


def combine_horizons(a: "Horizon", b: "Horizon") -> "Horizon":
    """
    Horizon of a binary combination.

    UNSPECIFIED is the identity -- a dimensionless weight vector does not change the
    frequency of the covariance it multiplies. Two quantities at the SAME frequency
    stay there. Two at *different* frequencies are INVALID, which is the entire point:
    a daily Sigma and a monthly mu produce a well-formed, plausible, wrong program.
    """
    if Horizon.INVALID in (a, b):
        return Horizon.INVALID
    if a == Horizon.UNSPECIFIED:
        return b
    if b == Horizon.UNSPECIFIED:
        return a
    if a == b:
        return a
    return Horizon.INVALID


class Op(Enum):
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    POW = "^"


class Rel(Enum):
    LE = "<="
    GE = ">="
    EQ = "=="


class Sense(Enum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


# ---------------------------------------------------------------------------
# Expression AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    """Base class. Subclasses are frozen dataclasses so the AST is hashable."""

    def dim(self) -> Dim:  # pragma: no cover - overridden
        raise NotImplementedError

    def measure(self) -> Measure:
        """Probability measure. Defaults to NEUTRAL; nodes carrying data override."""
        return Measure.NEUTRAL

    def horizon(self) -> "Horizon":
        """Estimation frequency. Defaults to UNSPECIFIED; data-carrying nodes override."""
        return Horizon.UNSPECIFIED

    def latex(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def leaves(self) -> list[str]:
        return []


@dataclass(frozen=True)
class Const(Expr):
    value: float
    unit: Dim = Dim.SCALAR
    label: str = ""
    meas: Measure = Measure.NEUTRAL
    horiz: Horizon = Horizon.UNSPECIFIED

    def dim(self) -> Dim:
        return self.unit

    def measure(self) -> Measure:
        return self.meas

    def horizon(self) -> Horizon:
        return self.horiz

    def latex(self) -> str:
        if self.label:
            return self.label
        v = self.value
        return f"{v:g}"

    def to_dict(self) -> dict[str, Any]:
        d = {
            "node": "const",
            "value": self.value,
            "dim": self.unit.value,
            "measure": self.meas.value,
            "label": self.label,
        }
        # Only serialize a horizon when one is actually carried, so programs with no
        # frequency-bearing data keep their existing content hash.
        if self.horiz != Horizon.UNSPECIFIED:
            d["horizon"] = self.horiz.value
        return d


@dataclass(frozen=True)
class Weights(Expr):
    """The decision vector w in R^n. The only free variable in most programs."""

    n: int
    name: str = "w"

    def dim(self) -> Dim:
        return Dim.SCALAR

    def latex(self) -> str:
        return rf"\mathbf{{{self.name}}}"

    def to_dict(self) -> dict[str, Any]:
        return {"node": "weights", "n": self.n, "name": self.name}

    def leaves(self) -> list[str]:
        return [self.name]


@dataclass(frozen=True)
class Param(Expr):
    """
    A named data block bound at solve time: mu (expected returns), Sigma
    (covariance), a group indicator vector, prior weights.

    `shape` is checked structurally; `unit` participates in dimensional analysis.
    """

    name: str
    shape: tuple[int, ...]
    unit: Dim = Dim.SCALAR
    latex_symbol: str = ""
    meas: Measure = Measure.NEUTRAL
    horiz: Horizon = Horizon.UNSPECIFIED

    def dim(self) -> Dim:
        return self.unit

    def measure(self) -> Measure:
        return self.meas

    def horizon(self) -> Horizon:
        return self.horiz

    def latex(self) -> str:
        return self.latex_symbol or rf"\mathbf{{{self.name}}}"

    def to_dict(self) -> dict[str, Any]:
        d = {
            "node": "param",
            "name": self.name,
            "shape": list(self.shape),
            "dim": self.unit.value,
            "measure": self.meas.value,
        }
        if self.horiz != Horizon.UNSPECIFIED:
            d["horizon"] = self.horiz.value
        return d

    def leaves(self) -> list[str]:
        return [self.name]


@dataclass(frozen=True)
class Dot(Expr):
    """Inner product a'w. Dimension is the product of the two operands'."""

    left: Expr
    right: Expr

    def dim(self) -> Dim:
        ld, rd = self.left.dim(), self.right.dim()
        if ld == Dim.SCALAR:
            return rd
        if rd == Dim.SCALAR:
            return ld
        return Dim.INVALID

    def measure(self) -> Measure:
        return combine_measures(self.left.measure(), self.right.measure())

    def horizon(self) -> Horizon:
        return combine_horizons(self.left.horizon(), self.right.horizon())

    def latex(self) -> str:
        return rf"{self.left.latex()}^{{\top}} {self.right.latex()}"

    def to_dict(self) -> dict[str, Any]:
        return {"node": "dot", "left": self.left.to_dict(), "right": self.right.to_dict()}

    def leaves(self) -> list[str]:
        return self.left.leaves() + self.right.leaves()


@dataclass(frozen=True)
class Quad(Expr):
    """
    Quadratic form w'Aw. If A has dimension VARIANCE and w is SCALAR, the result is
    VARIANCE -- which is exactly why a program that writes `mu'w - w'Sigma w`
    without a risk-aversion coefficient carrying dimension RATE/VARIANCE is
    dimensionally ill-formed and gets rejected. That is not pedantry: it is the
    reason mean-variance objectives are only meaningful once lambda is pinned down.
    """

    matrix: Expr
    vector: Expr

    def dim(self) -> Dim:
        md, vd = self.matrix.dim(), self.vector.dim()
        if vd != Dim.SCALAR:
            return Dim.INVALID
        return md

    def measure(self) -> Measure:
        return combine_measures(self.matrix.measure(), self.vector.measure())

    def horizon(self) -> Horizon:
        return combine_horizons(self.matrix.horizon(), self.vector.horizon())

    def latex(self) -> str:
        return rf"{self.vector.latex()}^{{\top}} {self.matrix.latex()} {self.vector.latex()}"

    def to_dict(self) -> dict[str, Any]:
        return {"node": "quad", "matrix": self.matrix.to_dict(), "vector": self.vector.to_dict()}

    def leaves(self) -> list[str]:
        return self.matrix.leaves() + self.vector.leaves()


@dataclass(frozen=True)
class Sqrt(Expr):
    inner: Expr

    def dim(self) -> Dim:
        return {Dim.VARIANCE: Dim.VOLATILITY, Dim.SCALAR: Dim.SCALAR}.get(
            self.inner.dim(), Dim.INVALID
        )

    def measure(self) -> Measure:
        return self.inner.measure()

    def horizon(self) -> Horizon:
        return self.inner.horizon()

    def latex(self) -> str:
        return rf"\sqrt{{{self.inner.latex()}}}"

    def to_dict(self) -> dict[str, Any]:
        return {"node": "sqrt", "inner": self.inner.to_dict()}

    def leaves(self) -> list[str]:
        return self.inner.leaves()


@dataclass(frozen=True)
class Norm(Expr):
    """p-norm, used for turnover (p=1) and ridge-style penalties (p=2)."""

    inner: Expr
    p: int = 1

    def dim(self) -> Dim:
        return self.inner.dim()

    def measure(self) -> Measure:
        return self.inner.measure()

    def horizon(self) -> Horizon:
        return self.inner.horizon()

    def latex(self) -> str:
        return rf"\left\lVert {self.inner.latex()} \right\rVert_{{{self.p}}}"

    def to_dict(self) -> dict[str, Any]:
        return {"node": "norm", "p": self.p, "inner": self.inner.to_dict()}

    def leaves(self) -> list[str]:
        return self.inner.leaves()


@dataclass(frozen=True)
class BinOp(Expr):
    op: Op
    left: Expr
    right: Expr

    def dim(self) -> Dim:
        ld, rd = self.left.dim(), self.right.dim()
        if Dim.INVALID in (ld, rd):
            return Dim.INVALID
        if self.op in (Op.ADD, Op.SUB):
            # Addition demands identical dimension. This is the check that catches
            # "expected return minus variance" and "annual rf minus daily mean".
            return ld if ld == rd else Dim.INVALID
        if self.op == Op.MUL:
            if ld == Dim.SCALAR:
                return rd
            if rd == Dim.SCALAR:
                return ld
            if ld == Dim.VOLATILITY and rd == Dim.VOLATILITY:
                return Dim.VARIANCE
            # The rule that makes mean-variance expressible: lambda converts a
            # variance into the rate the investor would trade it for.
            if {ld, rd} == {Dim.RATE_PER_VARIANCE, Dim.VARIANCE}:
                return Dim.RATE
            # Vega P&L: a money-per-vol Greek times a vol move is a money amount.
            if {ld, rd} == {Dim.MONEY_PER_VOLATILITY, Dim.VOLATILITY}:
                return Dim.MONEY
            return Dim.INVALID
        if self.op == Op.DIV:
            if rd == Dim.SCALAR:
                return ld
            if ld == rd:
                return Dim.SCALAR
            if ld == Dim.RATE and rd == Dim.VOLATILITY:
                return Dim.SCALAR  # Sharpe: rate / volatility, same periodicity
            if ld == Dim.MONEY and rd == Dim.VOLATILITY:
                return Dim.MONEY_PER_VOLATILITY  # vega = d price / d sigma
            return Dim.INVALID
        return Dim.INVALID

    def measure(self) -> Measure:
        return combine_measures(self.left.measure(), self.right.measure())

    def horizon(self) -> Horizon:
        return combine_horizons(self.left.horizon(), self.right.horizon())

    def latex(self) -> str:
        sym = {Op.ADD: "+", Op.SUB: "-", Op.MUL: r"\cdot", Op.DIV: "/", Op.POW: "^"}[self.op]
        if self.op == Op.DIV:
            return rf"\frac{{{self.left.latex()}}}{{{self.right.latex()}}}"
        return rf"\left({self.left.latex()} {sym} {self.right.latex()}\right)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "binop",
            "op": self.op.value,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }

    def leaves(self) -> list[str]:
        return self.left.leaves() + self.right.leaves()


AnyExpr = Union[Const, Weights, Param, Dot, Quad, Sqrt, Norm, BinOp]


# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    expr: Expr
    rel: Rel
    rhs: Expr
    label: str = ""
    provenance: str = ""  # the mandate phrase this came from

    def latex(self) -> str:
        sym = {Rel.LE: r"\leq", Rel.GE: r"\geq", Rel.EQ: "="}[self.rel]
        return rf"{self.expr.latex()} {sym} {self.rhs.latex()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "expr": self.expr.to_dict(),
            "rel": self.rel.value,
            "rhs": self.rhs.to_dict(),
            "label": self.label,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class Objective:
    sense: Sense
    expr: Expr
    label: str = ""
    provenance: str = ""

    def latex(self) -> str:
        verb = r"\min" if self.sense == Sense.MINIMIZE else r"\max"
        return rf"{verb}_{{\mathbf{{w}}}} \quad {self.expr.latex()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sense": self.sense.value,
            "expr": self.expr.to_dict(),
            "label": self.label,
            "provenance": self.provenance,
        }


@dataclass
class Program:
    """
    A complete optimization program.

    `assumptions` records what had to be true for the translation to be valid but
    is not itself checked here. A Program is a well-formed *statement* of an
    allocation problem; solving it is a separate concern, and we do not claim the
    solution is optimal in the real world merely because the program type-checks.
    """

    n_assets: int
    asset_order: tuple[str, ...]
    decision: Weights
    objective: Optional[Objective] = None
    constraints: list[Constraint] = field(default_factory=list)
    params: dict[str, Param] = field(default_factory=dict)
    param_values: dict[str, Any] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- rendering ----------------------------------------------------------

    def latex(self) -> str:
        lines: list[str] = [r"\begin{aligned}"]
        if self.objective:
            lines.append(self.objective.latex() + r" \\")
        else:
            lines.append(r"\text{find} \quad \mathbf{w} \\")
        if self.constraints:
            lines.append(r"\text{subject to} \quad & \\")
            for c in self.constraints:
                lines.append(rf"& {c.latex()} \quad &&\text{{({c.label})}} \\")
        lines.append(r"\end{aligned}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_assets": self.n_assets,
            "asset_order": list(self.asset_order),
            "decision": self.decision.to_dict(),
            "objective": self.objective.to_dict() if self.objective else None,
            "constraints": [c.to_dict() for c in self.constraints],
            "params": {k: v.to_dict() for k, v in self.params.items()},
            "assumptions": self.assumptions,
            "metadata": self.metadata,
        }

    def canonical_form(self) -> str:
        """
        Order-insensitive structural signature.

        Constraints are sorted by their serialized form so that two programs
        differing only in the order the mandate happened to list its rules produce
        identical canonical forms. Same motivation as de Bruijn indexing in
        canonicalization generally: strip away what is arbitrary, keep what is
        structural.

        The asset ordering and the bound parameter values ARE structural and are
        included. Two programs with the same AST over different covariance
        matrices are different programs: a certificate keyed to this hash must
        not be transferable between them, and a training record must not be able
        to swap its numbers after verification.
        """
        obj = json.dumps(self.objective.to_dict(), sort_keys=True) if self.objective else "none"
        cons = sorted(json.dumps(c.to_dict(), sort_keys=True) for c in self.constraints)
        return json.dumps(
            {
                "n": self.n_assets,
                "asset_order": list(self.asset_order),
                "objective": obj,
                "constraints": cons,
                "params": {k: self.params[k].to_dict() for k in sorted(self.params)},
                "param_values": {
                    k: _canonical_values(self.param_values[k])
                    for k in sorted(self.param_values)
                },
                # These fields alter the exported/certified representation, so
                # omitting them would let a caller mutate provenance after a
                # certificate was issued without changing its program hash.
                "assumptions": sorted(self.assumptions),
                "metadata": _canonical_values(self.metadata),
            },
            sort_keys=True,
        )

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_form().encode()).hexdigest()[:16]


def _canonical_values(v: Any) -> Any:
    """
    Canonical rendering of a bound parameter block for hashing.

    Floats are rendered at 12 significant digits as strings, so float noise below
    that threshold hashes identically while NaN/Inf (which json encodes
    non-portably) render as distinct visible tokens rather than slipping through.
    """
    if isinstance(v, (int, float)):
        return f"{float(v):.12g}"
    if isinstance(v, dict):
        return {str(k): _canonical_values(v[k]) for k in sorted(v, key=str)}
    if isinstance(v, (list, tuple)):
        return [_canonical_values(x) for x in v]
    return str(v)


# ---------------------------------------------------------------------------
# Constructor shorthands
# ---------------------------------------------------------------------------


def ones(n: int) -> Param:
    return Param("ones", (n,), Dim.SCALAR, latex_symbol=r"\mathbf{1}")


def mu(
    n: int,
    horizon: Horizon = Horizon.UNSPECIFIED,
    measure: Measure = Measure.PHYSICAL,
) -> Param:
    """
    Expected returns -- physical by default, but a supplied alpha may be tagged Q.

    `horizon` records the frequency the estimate was computed at, so a monthly mu
    cannot be silently combined with a daily Sigma. It defaults to UNSPECIFIED, which
    is the identity on that axis and leaves existing behaviour unchanged.
    """
    return Param(
        "mu", (n,), Dim.RATE, latex_symbol=r"\boldsymbol{\mu}", meas=measure,
        horiz=horizon,
    )


def sigma(
    n: int,
    horizon: Horizon = Horizon.UNSPECIFIED,
    measure: Measure = Measure.PHYSICAL,
) -> Param:
    """Sample/supplied covariance -- physical by default, stated frequency and measure."""
    return Param(
        "Sigma", (n, n), Dim.VARIANCE, latex_symbol=r"\boldsymbol{\Sigma}",
        meas=measure, horiz=horizon,
    )


def mu_q(n: int) -> Param:
    """
    Risk-neutral expected returns.

    Under Q the expected return of every asset is the risk-free rate. That is a
    property of the pricing measure, not a forecast, which is why using this in a
    mean-variance objective is a category error rather than merely a bad estimate.
    """
    return Param(
        "mu_Q", (n,), Dim.RATE, latex_symbol=r"\boldsymbol{\mu}^{\mathbb{Q}}",
        meas=Measure.RISK_NEUTRAL,
    )


def sigma_q(n: int) -> Param:
    """
    Implied covariance extracted from option prices -- risk-neutral measure.

    Composes with itself, never with the historical Sigma. Its diagonal exceeds the
    physical one by the variance risk premium.
    """
    return Param(
        "Sigma_Q", (n, n), Dim.VARIANCE,
        latex_symbol=r"\boldsymbol{\Sigma}^{\mathbb{Q}}", meas=Measure.RISK_NEUTRAL,
    )


def group_indicator(name: str, n: int) -> Param:
    return Param(f"g_{name}", (n,), Dim.SCALAR, latex_symbol=rf"\mathbf{{g}}_{{\text{{{name}}}}}")
