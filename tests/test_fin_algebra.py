"""
The optimization algebra.

Three properties matter here and nothing else really does:

  1. **The Dim lattice is right.** It is the project's type system; a wrong rule
     either lets a category error through or rejects a valid program.
  2. **Canonical forms are stable and discriminating.** They key the regression
     baseline and any training corpus, so collisions between different programs
     and instability across identical ones are both fatal.
  3. **Rendering is total.** Every node must produce LaTeX and a dict, because a
     node that cannot serialize breaks the tensor export at the worst moment.
"""

from __future__ import annotations

import json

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
    group_indicator,
    mu,
    mu_q,
    ones,
    sigma,
    sigma_q,
)

N = 3
W = Weights(N)


# ---------------------------------------------------------------------------
# The Dim lattice
# ---------------------------------------------------------------------------


def test_leaf_dimensions():
    assert Const(1.0).dim() == Dim.SCALAR
    assert Const(1.0, Dim.RATE).dim() == Dim.RATE
    assert Weights(N).dim() == Dim.SCALAR
    assert mu(N).dim() == Dim.RATE
    assert sigma(N).dim() == Dim.VARIANCE
    assert ones(N).dim() == Dim.SCALAR


@pytest.mark.parametrize("op", [Op.ADD, Op.SUB])
def test_addition_requires_identical_dimensions(op):
    same = BinOp(op, Const(1.0, Dim.RATE), Const(2.0, Dim.RATE))
    diff = BinOp(op, Const(1.0, Dim.RATE), Const(2.0, Dim.VARIANCE))
    assert same.dim() == Dim.RATE
    assert diff.dim() == Dim.INVALID


def test_scalar_multiplication_preserves_the_other_dimension():
    assert BinOp(Op.MUL, Const(2.0), Const(1.0, Dim.RATE)).dim() == Dim.RATE
    assert BinOp(Op.MUL, Const(1.0, Dim.VARIANCE), Const(2.0)).dim() == Dim.VARIANCE


def test_volatility_times_volatility_is_variance():
    v = Const(0.2, Dim.VOLATILITY)
    assert BinOp(Op.MUL, v, v).dim() == Dim.VARIANCE


def test_risk_aversion_times_variance_is_a_rate():
    """
    The rule that makes mean-variance expressible. Without it, lambda looks like a
    free dimensionless knob rather than the exchange rate between return and risk.
    """
    lam = Const(1.5, Dim.RATE_PER_VARIANCE)
    assert BinOp(Op.MUL, lam, Quad(sigma(N), W)).dim() == Dim.RATE


def test_mean_variance_objective_is_homogeneous_with_typed_lambda():
    lam = Const(1.5, Dim.RATE_PER_VARIANCE)
    obj = BinOp(Op.SUB, Dot(mu(N), W), BinOp(Op.MUL, lam, Quad(sigma(N), W)))
    assert obj.dim() == Dim.RATE


def test_mean_variance_objective_is_invalid_with_scalar_lambda():
    """The bug this dimension was added to fix: RATE - VARIANCE is ill-formed."""
    lam = Const(1.5, Dim.SCALAR)
    obj = BinOp(Op.SUB, Dot(mu(N), W), BinOp(Op.MUL, lam, Quad(sigma(N), W)))
    assert obj.dim() == Dim.INVALID


def test_vega_times_vol_move_is_money():
    """MONEY_PER_VOLATILITY x VOLATILITY -> MONEY: a vega P&L from a vol move."""
    vega = Const(1200.0, Dim.MONEY_PER_VOLATILITY)
    dvol = Const(0.02, Dim.VOLATILITY)
    assert BinOp(Op.MUL, vega, dvol).dim() == Dim.MONEY


def test_price_derivative_wrt_vol_is_money_per_volatility():
    """MONEY / VOLATILITY -> MONEY_PER_VOLATILITY: vega = d price / d sigma."""
    assert BinOp(Op.DIV, Const(5.0, Dim.MONEY), Const(0.2, Dim.VOLATILITY)).dim() == Dim.MONEY_PER_VOLATILITY


def test_price_plus_vega_is_a_dimension_error():
    """The bug this dimension fixes: a price and its vega must not add."""
    bad = BinOp(Op.ADD, Const(5.0, Dim.MONEY), Const(1200.0, Dim.MONEY_PER_VOLATILITY))
    assert bad.dim() == Dim.INVALID


def test_dim_lattice_is_exhaustive_over_all_pairs():
    """
    Every Dim x Dim combination under every binary op must resolve to a real Dim
    member (defined or explicitly INVALID) -- never crash, never leak a non-Dim. A new
    dimension with a missing rule would surface here as a silent INVALID rather than a
    confusing downstream failure.
    """
    real = [d for d in Dim if d != Dim.INVALID]
    for a in real:
        for b in real:
            for op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
                out = BinOp(op, Const(1.0, a), Const(1.0, b)).dim()
                assert isinstance(out, Dim)


def test_division_by_scalar_preserves_dimension():
    assert BinOp(Op.DIV, Const(1.0, Dim.RATE), Const(2.0)).dim() == Dim.RATE


def test_division_of_like_dimensions_is_dimensionless():
    assert BinOp(Op.DIV, Const(1.0, Dim.RATE), Const(2.0, Dim.RATE)).dim() == Dim.SCALAR


def test_rate_over_volatility_is_a_scalar():
    """Sharpe is dimensionless only when numerator and denominator share periodicity."""
    sharpe = BinOp(Op.DIV, Dot(mu(N), W), Sqrt(Quad(sigma(N), W)))
    assert sharpe.dim() == Dim.SCALAR


def test_incompatible_division_is_invalid():
    assert BinOp(Op.DIV, Const(1.0, Dim.MONEY), Const(2.0, Dim.VARIANCE)).dim() == Dim.INVALID


def test_invalid_propagates_through_any_operation():
    bad = BinOp(Op.ADD, Const(1.0, Dim.RATE), Const(1.0, Dim.MONEY))
    assert bad.dim() == Dim.INVALID
    for op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
        assert BinOp(op, bad, Const(1.0)).dim() == Dim.INVALID


def test_sqrt_maps_variance_to_volatility():
    assert Sqrt(Const(0.04, Dim.VARIANCE)).dim() == Dim.VOLATILITY
    assert Sqrt(Const(4.0, Dim.SCALAR)).dim() == Dim.SCALAR
    assert Sqrt(Const(1.0, Dim.RATE)).dim() == Dim.INVALID


def test_norm_preserves_dimension():
    assert Norm(Const(1.0, Dim.RATE), p=1).dim() == Dim.RATE


def test_dot_with_a_scalar_operand_takes_the_other_dimension():
    assert Dot(ones(N), W).dim() == Dim.SCALAR
    assert Dot(mu(N), W).dim() == Dim.RATE


def test_dot_of_two_non_scalars_is_invalid():
    assert Dot(mu(N), mu(N)).dim() == Dim.INVALID


def test_quad_requires_a_scalar_vector():
    assert Quad(sigma(N), W).dim() == Dim.VARIANCE
    assert Quad(sigma(N), mu(N)).dim() == Dim.INVALID


def test_pow_is_not_supported_and_reports_invalid():
    assert BinOp(Op.POW, Const(2.0), Const(3.0)).dim() == Dim.INVALID


# ---------------------------------------------------------------------------
# Rendering -- must be total
# ---------------------------------------------------------------------------

ALL_NODES = [
    Const(1.5),
    Const(1.5, Dim.RATE, label=r"\mu_0"),
    Weights(N),
    ones(N),
    mu(N),
    sigma(N),
    mu_q(N),
    sigma_q(N),
    group_indicator("tech", N),
    Dot(ones(N), W),
    Quad(sigma(N), W),
    Sqrt(Quad(sigma(N), W)),
    Norm(W, p=1),
    Norm(W, p=2),
    BinOp(Op.ADD, Const(1.0), Const(2.0)),
    BinOp(Op.SUB, Const(1.0), Const(2.0)),
    BinOp(Op.MUL, Const(1.0), Const(2.0)),
    BinOp(Op.DIV, Const(1.0), Const(2.0)),
]


@pytest.mark.parametrize("node", ALL_NODES, ids=lambda n: type(n).__name__)
def test_every_node_renders_latex(node):
    s = node.latex()
    assert isinstance(s, str) and s.strip()


@pytest.mark.parametrize("node", ALL_NODES, ids=lambda n: type(n).__name__)
def test_every_node_serializes_to_json(node):
    d = node.to_dict()
    assert "node" in d
    json.dumps(d)  # must not raise


@pytest.mark.parametrize("node", ALL_NODES, ids=lambda n: type(n).__name__)
def test_every_node_reports_a_dimension_and_measure(node):
    assert isinstance(node.dim(), Dim)
    assert isinstance(node.measure(), Measure)


def test_labelled_constant_renders_its_label():
    assert Const(0.5, label=r"\frac{\lambda}{2}").latex() == r"\frac{\lambda}{2}"


def test_unlabelled_constant_renders_its_value():
    assert Const(0.25).latex() == "0.25"


def test_division_renders_as_a_fraction():
    assert r"\frac" in BinOp(Op.DIV, Const(1.0), Const(2.0)).latex()


def test_named_params_render_their_symbol():
    assert mu(N).latex() == r"\boldsymbol{\mu}"
    assert sigma_q(N).latex() == r"\boldsymbol{\Sigma}^{\mathbb{Q}}"


def test_leaves_reports_named_symbols():
    assert "w" in Quad(sigma(N), W).leaves()
    assert "Sigma" in Quad(sigma(N), W).leaves()
    assert Const(1.0).leaves() == []


# ---------------------------------------------------------------------------
# Constraint and Objective
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel,sym", [(Rel.LE, r"\leq"), (Rel.GE, r"\geq"), (Rel.EQ, "=")])
def test_constraint_renders_each_relation(rel, sym):
    c = Constraint(Dot(ones(N), W), rel, Const(1.0), label="budget")
    assert sym in c.latex()


def test_constraint_serializes_with_provenance():
    c = Constraint(W, Rel.GE, Const(0.0), label="long_only", provenance="mandate text")
    d = c.to_dict()
    assert d["rel"] == ">=" and d["label"] == "long_only"
    assert d["provenance"] == "mandate text"


@pytest.mark.parametrize("sense,verb", [(Sense.MINIMIZE, r"\min"), (Sense.MAXIMIZE, r"\max")])
def test_objective_renders_each_sense(sense, verb):
    assert verb in Objective(sense, Quad(sigma(N), W), label="o").latex()


# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------


def _program(**kw):
    p = Program(n_assets=N, asset_order=("A", "B", "C"), decision=W, **kw)
    p.params["ones"] = ones(N)
    p.param_values["ones"] = [1.0] * N
    return p


def test_program_without_an_objective_renders_as_a_feasibility_problem():
    assert r"\text{find}" in _program().latex()


def test_program_with_an_objective_renders_it():
    p = _program(objective=Objective(Sense.MINIMIZE, Quad(sigma(N), W), label="mv"))
    assert r"\min" in p.latex()


def test_program_renders_its_constraints_with_labels():
    p = _program()
    p.constraints.append(Constraint(W, Rel.GE, Const(0.0), label="long_only"))
    out = p.latex()
    assert "long_only" in out and r"\text{subject to}" in out


def test_program_serializes_completely():
    p = _program(objective=Objective(Sense.MINIMIZE, Quad(sigma(N), W), label="mv"))
    p.constraints.append(Constraint(W, Rel.GE, Const(0.0), label="long_only"))
    p.params["Sigma"] = sigma(N)
    d = p.to_dict()
    assert d["n_assets"] == N
    assert d["asset_order"] == ["A", "B", "C"]
    assert d["objective"]["label"] == "mv"
    assert len(d["constraints"]) == 1
    assert "Sigma" in d["params"]
    json.dumps(d)


def test_canonical_form_is_stable_across_identical_programs():
    a = _program(objective=Objective(Sense.MINIMIZE, Quad(sigma(N), W), label="mv"))
    b = _program(objective=Objective(Sense.MINIMIZE, Quad(sigma(N), W), label="mv"))
    assert a.canonical_form() == b.canonical_form()
    assert a.content_hash() == b.content_hash()


def test_canonical_form_ignores_constraint_ordering():
    """
    Two programs differing only in the order the mandate happened to list its rules
    must be identical. Otherwise the regression baseline reports spurious diffs.
    """
    c1 = Constraint(W, Rel.GE, Const(0.0), label="long_only")
    c2 = Constraint(Dot(ones(N), W), Rel.EQ, Const(1.0), label="budget")
    a, b = _program(), _program()
    a.constraints = [c1, c2]
    b.constraints = [c2, c1]
    assert a.canonical_form() == b.canonical_form()


def test_canonical_form_distinguishes_different_objectives():
    a = _program(objective=Objective(Sense.MINIMIZE, Quad(sigma(N), W), label="mv"))
    b = _program(objective=Objective(Sense.MAXIMIZE, Quad(sigma(N), W), label="mv"))
    assert a.canonical_form() != b.canonical_form()


def test_canonical_form_distinguishes_different_constraint_bounds():
    a, b = _program(), _program()
    a.constraints = [Constraint(W, Rel.LE, Const(0.2), label="cap")]
    b.constraints = [Constraint(W, Rel.LE, Const(0.3), label="cap")]
    assert a.canonical_form() != b.canonical_form()


def test_canonical_form_distinguishes_asset_count():
    a = _program()
    b = Program(n_assets=2, asset_order=("A", "B"), decision=Weights(2))
    assert a.canonical_form() != b.canonical_form()


def test_content_hash_is_short_and_hex():
    h = _program().content_hash()
    assert len(h) == 16 and all(c in "0123456789abcdef" for c in h)


def test_program_with_no_constraints_still_canonicalizes():
    assert _program().canonical_form()


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


def test_expression_nodes_are_frozen():
    with pytest.raises(Exception):
        Const(1.0).value = 2.0  # type: ignore[misc]


def test_expression_nodes_are_hashable():
    """Required for canonical forms and for use as dict keys."""
    assert len({Const(1.0), Const(1.0), Const(2.0)}) == 2
    assert hash(Quad(sigma(N), W)) == hash(Quad(sigma(N), W))


def test_constraints_are_frozen():
    c = Constraint(W, Rel.GE, Const(0.0), label="x")
    with pytest.raises(Exception):
        c.label = "y"  # type: ignore[misc]
