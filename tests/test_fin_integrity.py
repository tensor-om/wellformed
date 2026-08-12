"""
Certificate integrity -- the false-accept regressions.

Each test here reproduces a defect found in review where a certificate could say
VERIFIED about numbers that were never checked:

  1. NaN/Inf parsed at the boundary and surviving every comparison-based gate
     (NaN < x is False, so "no violation found" was a false accept).
  2. Hashes that did not bind the numeric inputs, so two different covariance
     matrices produced identical blueprint and program hashes.
  3. Tensor export trusting `cert.verified` without checking that the certificate
     was issued for THIS program, so a program mutated after verification could
     still export as verified training data.
  4. Admission checking only the risk model's asset COUNT, not its ORDER, so a
     permuted risk model bound each asset to another asset's risk.

These are the regressions the integrity wall exists to keep out.
"""

from __future__ import annotations

import pytest

from fin.checker import Verdict, check
from fin.extractors import _to_float, from_holdings_csv, from_returns_panel
from fin.ir import Periodicity, ReturnConvention, RiskModel
from fin.tensor import export
from fin.translator import translate
from fin.verifier import verify

NAN = float("nan")
INF = float("inf")

CSV_AB = """symbol,quantity,price,asset_class,sector
A,100,50.00,common stock,Technology
B,100,60.00,treasury,Government
"""


def _risk(order, cov, mu=None):
    return RiskModel(
        asset_order=tuple(order),
        covariance=tuple(tuple(row) for row in cov),
        expected_returns=tuple(mu) if mu is not None else tuple(0.001 for _ in order),
        periodicity=Periodicity.DAILY,
        return_convention=ReturnConvention.ARITHMETIC,
        n_observations=200,
    )


def _book(cov=((0.04, 0.01), (0.01, 0.09)), order=("A", "B")):
    bp = from_holdings_csv(CSV_AB, name="integrity")
    bp.risk_model = _risk(order, cov)
    return bp


# ---------------------------------------------------------------------------
# 1. Non-finite numbers are refused everywhere
# ---------------------------------------------------------------------------


def test_to_float_refuses_nan_and_inf():
    assert _to_float("nan") is None
    assert _to_float("NaN") is None
    assert _to_float("inf") is None
    assert _to_float("-inf") is None
    assert _to_float("Infinity") is None
    assert _to_float(NAN) is None
    assert _to_float(INF) is None
    assert _to_float(-INF) is None
    # Ordinary numbers still parse.
    assert _to_float("1,234.50") == 1234.50
    assert _to_float("(500)") == -500.0


def test_nan_price_in_csv_does_not_build_a_position_value():
    bp = from_holdings_csv("symbol,quantity,price\nA,1,nan\n")
    # The nan price parses to None, so the row has no value and blocks.
    assert any(h.code == "FH-NOVAL" for h in bp.hazards)
    assert check(bp).verdict == Verdict.REJECTED


def test_nan_return_series_is_a_blocking_hazard():
    bp = from_holdings_csv(CSV_AB)
    bp = from_returns_panel(
        bp,
        {"A": [0.01, NAN, 0.02], "B": [0.01, 0.00, 0.02]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert any(h.code == "FH-NONFINITE" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None
    assert check(bp).verdict == Verdict.REJECTED


def test_nan_covariance_never_verifies():
    """The original false accept: NaN Sigma passed symmetry, negative-variance,
    and Cholesky checks because every NaN comparison is False."""
    bp = _book(cov=((NAN, 0.0), (0.0, NAN)))
    res = check(bp)
    assert res.ok  # admission does not inspect matrix entries; the gate must
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert not cert.verified
    failed = {g.code for g in cert.failures()}
    assert "PSD" in failed
    assert "SHAPE" in failed


def test_inf_expected_returns_never_verify():
    bp = _book()
    bp.risk_model = _risk(("A", "B"), ((0.04, 0.01), (0.01, 0.09)), mu=(INF, 0.001))
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert not cert.verified
    assert any(g.code == "SHAPE" and not g.passed for g in cert.gates)


@pytest.mark.parametrize("bad", [0.0, -1.0, NAN, INF])
def test_risk_aversion_must_be_finite_and_strictly_positive(bad):
    from fin.extractors import from_mandate_text
    from fin.translator import TranslationError

    bp = from_mandate_text(_book(), "Mean-variance.")
    with pytest.raises(TranslationError, match="finite value greater than zero"):
        translate(bp, risk_aversion=bad)


# ---------------------------------------------------------------------------
# 2. Hashes bind the numbers
# ---------------------------------------------------------------------------


def test_blueprint_hash_binds_the_covariance():
    a = _book(cov=((0.01, 0.0), (0.0, 0.01)))
    b = _book(cov=((0.99, 0.0), (0.0, 0.99)))
    assert a.content_hash() != b.content_hash()


def test_blueprint_hash_binds_expected_returns():
    a, b = _book(), _book()
    b.risk_model = _risk(("A", "B"), ((0.04, 0.01), (0.01, 0.09)), mu=(0.9, 0.9))
    assert a.content_hash() != b.content_hash()


def test_program_hash_binds_the_covariance():
    pa, _ = translate(_book(cov=((0.01, 0.0), (0.0, 0.01))))
    pb, _ = translate(_book(cov=((0.99, 0.0), (0.0, 0.99))))
    assert pa.content_hash() != pb.content_hash()


def test_program_hash_binds_the_asset_order():
    prog, _ = translate(_book())
    mutated, _ = translate(_book())
    mutated.asset_order = ("B", "A")
    assert prog.content_hash() != mutated.content_hash()


def test_program_hash_binds_exported_assumptions_and_metadata():
    prog, _ = translate(_book())
    baseline = prog.content_hash()
    prog.assumptions.append("changed after verification")
    assert prog.content_hash() != baseline
    baseline = prog.content_hash()
    prog.metadata["verdict"] = "tampered"
    assert prog.content_hash() != baseline


def test_hashes_are_stable_across_runs():
    assert _book().content_hash() == _book().content_hash()
    pa, _ = translate(_book())
    pb, _ = translate(_book())
    assert pa.content_hash() == pb.content_hash()


def test_hashes_ignore_float_noise_below_12_significant_digits():
    eps = 1e-18
    a = _book(cov=((0.04, 0.01), (0.01, 0.09)))
    b = _book(cov=((0.04 + eps, 0.01), (0.01, 0.09)))
    assert a.content_hash() == b.content_hash()


# ---------------------------------------------------------------------------
# 3. Export is bound to the certificate's identity
# ---------------------------------------------------------------------------


def test_export_refuses_a_program_mutated_after_verification():
    bp = _book()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert cert.verified
    prog.param_values["Sigma"] = [[-1.0, 0.0], [0.0, -1.0]]  # invalid, post-cert
    with pytest.raises(ValueError, match="mismatch"):
        export(prog, cert, bp)


def test_export_refuses_a_certificate_from_another_blueprint():
    bp_a = _book(cov=((0.01, 0.0), (0.0, 0.01)))
    prog_a, _ = translate(bp_a)
    cert_a = verify(prog_a, bp_a)
    bp_b = _book(cov=((0.99, 0.0), (0.0, 0.99)))
    prog_b, _ = translate(bp_b)
    with pytest.raises(ValueError, match="mismatch"):
        export(prog_b, cert_a, bp_b)


def test_export_requires_a_blueprint_bound_certificate():
    from fin.verifier import Certificate

    bp = _book()
    prog, _ = translate(bp)
    cert = verify(prog)  # deliberately no blueprint supplied
    assert cert.blueprint_hash
    unbound = Certificate(
        program_hash=cert.program_hash,
        blueprint_hash="",
        verified=cert.verified,
        gates=cert.gates,
    )
    with pytest.raises(ValueError, match="no blueprint hash"):
        export(prog, unbound, bp)


def test_export_still_works_for_the_genuine_pairing():
    bp = _book()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    rec = export(prog, cert, bp)
    assert rec.program_hash == prog.content_hash()
    assert rec.blueprint_hash == bp.content_hash()


def test_dense_constraint_labels_stay_aligned_with_rows():
    from fin.extractors import from_mandate_text

    bp = from_mandate_text(_book(), "Turnover under 20%. Long only and fully invested.")
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    rec = export(prog, cert, bp)
    matrix = rec.dense["constraint_matrix"]
    assert len(matrix["A"]) == len(matrix["sense"]) == len(matrix["b"]) == len(matrix["labels"])
    assert matrix["nonlinear"] == ["turnover(nonlinear:L1)"]


def test_identity_check_applies_even_to_negative_sets():
    """require_verified=False labels a negative example; it does not license
    pairing a certificate with a different program's numbers."""
    bp = _book()
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    prog.param_values["Sigma"] = [[NAN, 0.0], [0.0, NAN]]
    with pytest.raises(ValueError, match="mismatch"):
        export(prog, cert, bp, require_verified=False)


# ---------------------------------------------------------------------------
# 4. Risk-model order must equal holdings order
# ---------------------------------------------------------------------------


def test_permuted_risk_model_is_rejected():
    """Holdings (A, B) with a risk model in order (B, A): every count and shape
    agrees, and every number is attached to the wrong asset."""
    bp = _book(order=("B", "A"))
    res = check(bp)
    assert res.verdict == Verdict.REJECTED
    assert any("order" in r for r in res.reasons)


def test_matching_risk_model_order_still_admits():
    res = check(_book())
    assert res.verdict == Verdict.ADMITTED


def test_returns_panel_preserves_blueprint_order():
    """from_returns_panel builds the risk model in blueprint order, so the
    admission equality check passes for the normal pipeline path."""
    bp = from_holdings_csv(CSV_AB)
    bp = from_returns_panel(
        bp,
        {"B": [0.01, 0.02, 0.01, -0.01], "A": [0.00, 0.01, -0.02, 0.02]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert list(bp.risk_model.asset_order) == bp.symbols


# ---------------------------------------------------------------------------
# Empty histories (found alongside the NaN path)
# ---------------------------------------------------------------------------


def test_empty_return_series_is_a_hazard_not_a_crash():
    bp = from_holdings_csv(CSV_AB)
    bp = from_returns_panel(
        bp,
        {"A": [], "B": []},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert any(h.code == "FH-EMPTYHIST" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None
    assert check(bp).verdict == Verdict.REJECTED
