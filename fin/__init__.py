"""
Wellformed — deterministic translation of portfolio composition into formal
optimization algebra, with a machine-checked verification shell.

    holdings + mandate + return history
        -> fin/extractors.py   (trusted boundary, crossed once)
        -> fin/ir.py           PortfolioBlueprint: everything made explicit
        -> fin/phi_fin.py      Phi: finance vocabulary -> statistical primitives
        -> fin/checker.py      admission gate: admitted / degraded / rejected
        -> fin/translator.py   deterministic emission
        -> fin/algebra.py      Program AST, typed on Dim x Measure
        -> fin/verifier.py     nine gates + certificate
        -> fin/solver.py       QP solve + KKT verification
        -> fin/tensor.py       frozen schema for model training

The deterministic kernel (phi -> checker -> translator -> verifier) contains no
model calls and no randomness. The agent in fin/agent.py sits strictly *outside*
it: it may propose vocabulary mappings, never accept them. See DESIGN_FINANCE.md.
"""

__version__ = "0.2.0"
