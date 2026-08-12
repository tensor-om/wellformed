"""
Supplied risk models -- and the gates they make reachable from a file.

Why this file exists
--------------------
`from_returns_panel` estimates the second moment from a sample, which silently
guarantees three things: the result is physical, positive semidefinite by
construction, and stated at a single frequency. While that was the only door into
the system, the MEASURE, HORIZON and PSD gates could only ever be exercised by
building an algebra expression by hand -- they were proven at the gate's interface
but never from a user's input.

`from_risk_model` opens the door a real desk actually uses: a covariance from a
vendor, an alpha forecast from research at a different frequency, an implied
covariance from the options desk. Those inputs are exactly what the three gates
were built to check, so every test below drives a real file through the real
pipeline and asserts the gate fires.

The three cases that matter are `test_non_psd_vendor_covariance_*`,
`test_daily_covariance_with_monthly_alpha_*` and the measure pair: each is a
program that passes every other check and is still wrong.
"""

from __future__ import annotations

import json
import math

import pytest

from fin.algebra import Horizon, Measure
from fin.checker import Verdict, check
from fin.extractors import (
    from_holdings_csv,
    from_mandate_text,
    from_returns_panel,
    from_risk_model,
)
from fin.ir import Periodicity, ReturnConvention, RiskModelOrigin
from fin.solver import solve
from fin.tensor import export
from fin.translator import TranslationError, translate
from fin.verifier import verify

BOOK = (
    "symbol,quantity,price,asset_class\n"
    "A,100,100,common stock\nB,100,100,common stock\nC,100,100,common stock\n"
)
BOOK_AB = (
    "symbol,quantity,price,asset_class\n"
    "A,1,1,common stock\nB,1,1,common stock\n"
)
PSD = [[0.04, 0.01, 0.01], [0.01, 0.04, 0.01], [0.01, 0.01, 0.04]]
# symmetric, but with a negative eigenvalue: not a covariance matrix
NOT_PSD = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.95], [0.9, -0.95, 1.0]]
MU = [0.010, 0.012, 0.009]


def _book(mandate="Long only and fully invested. Minimize portfolio variance."):
    return from_mandate_text(from_holdings_csv(BOOK, name="rm"), mandate)


def _attach(
    bp,
    cov=PSD,
    *,
    measure=Measure.PHYSICAL,
    periodicity=Periodicity.DAILY,
    mu=None,
    mu_periodicity=None,
    mu_measure=None,
    convention=ReturnConvention.ARITHMETIC,
    source="vendor_test",
    asset_order=None,
    extra=None,
    omit_mu_metadata=False,
):
    payload: dict = {
        "covariance": cov,
        "asset_order": list(asset_order) if asset_order is not None else list(bp.symbols),
    }
    if mu is not None:
        payload["expected_returns"] = mu
        if not omit_mu_metadata:
            mp = mu_periodicity if mu_periodicity is not None else periodicity
            mm = mu_measure if mu_measure is not None else measure
            payload["mu_periodicity"] = mp.value
            payload["mu_measure"] = mm.value
    if extra:
        payload.update(extra)
    return from_risk_model(
        bp,
        json.dumps(payload) if not isinstance(payload, dict) else payload,
        convention=convention,
        periodicity=periodicity,
        measure=measure,
        mu_periodicity=mu_periodicity,
        mu_measure=mu_measure,
        source=source,
    )


def _gates(bp, risk_aversion=None):
    prog, _ = translate(bp, risk_aversion=risk_aversion)
    return prog, {g.code: g for g in verify(prog, bp).gates}


# ---------------------------------------------------------------------------
# The happy vendor path
# ---------------------------------------------------------------------------


def test_a_supplied_psd_covariance_verifies():
    bp = _attach(_book())
    assert check(bp).verdict == Verdict.ADMITTED
    prog, g = _gates(bp)
    assert all(x.passed for x in g.values()), [c for c, x in g.items() if not x.passed]


def test_supplied_model_is_recorded_as_supplied_not_estimated():
    """An auditor must be able to see the second moment was not computed here."""
    bp = _attach(_book())
    assert bp.risk_model.source == "vendor_test"
    assert bp.risk_model.origin == RiskModelOrigin.SUPPLIED
    assert any(h.code == "FH-SUPPLIED" and not h.blocking for h in bp.hazards)
    prog, _ = _gates(bp)
    assert any("SUPPLIED" in a for a in prog.assumptions)


def test_payload_source_cannot_claim_sample_origin():
    """An input file must not rewrite the certificate as an in-system estimate."""
    bp = _attach(
        _book(),
        source="barra_gem3",
        extra={"source": "sample", "n_observations": 5000},
    )
    assert bp.risk_model.origin == RiskModelOrigin.SUPPLIED
    assert bp.risk_model.source == "barra_gem3"
    prog, _ = _gates(bp)
    assert any("SUPPLIED" in a for a in prog.assumptions)
    assert not any("sample estimates" in a for a in prog.assumptions)


# ---------------------------------------------------------------------------
# Asset order -- the silent misbind class
# ---------------------------------------------------------------------------


def test_mismatched_asset_order_is_refused():
    """
    A vendor matrix ordered C,B,A against a book ordered A,B,C must not bind
    positionally. That path used to admit and verify with the wrong variances.
    """
    bp = _attach(_book(), asset_order=["C", "B", "A"])
    assert any(h.code == "FH-ORDER" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None
    assert check(bp).verdict == Verdict.REJECTED


def test_omitted_asset_order_is_refused():
    """Omitting asset_order must not silently bind rows to the book."""
    payload = {"covariance": PSD}
    bp = from_risk_model(
        _book(),
        json.dumps(payload),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-ORDER" and "required" in h.message for h in bp.hazards)
    assert bp.risk_model is None


def test_string_asset_order_is_refused():
    bp = from_risk_model(
        _book(),
        {"covariance": PSD, "asset_order": "ABC"},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-ORDER" and "array" in h.message for h in bp.hazards)
    assert bp.risk_model is None


def test_matching_asset_order_is_accepted():
    bp = _attach(_book(), asset_order=["A", "B", "C"])
    assert bp.risk_model is not None
    assert check(bp).verdict == Verdict.ADMITTED


# ---------------------------------------------------------------------------
# PSD, from a file
# ---------------------------------------------------------------------------


def test_non_psd_vendor_covariance_fails_the_psd_gate_from_a_file():
    """
    A vendor matrix with a negative eigenvalue. Shape and symmetry are fine, so it
    parses; it is simply not a covariance matrix, and only PSD can say so.
    """
    bp = _attach(_book(), cov=NOT_PSD)
    prog, g = _gates(bp)
    assert g["SHAPE"].passed
    assert not g["PSD"].passed
    assert "not positive semidefinite" in g["PSD"].detail


def test_non_psd_is_refused_never_repaired():
    """
    Projecting to the nearest PSD matrix would change numbers the caller never
    agreed to. The values must survive extraction untouched.
    """
    bp = _attach(_book(), cov=NOT_PSD)
    assert [list(r) for r in bp.risk_model.covariance] == NOT_PSD


def test_unverified_program_cannot_be_solved_or_exported():
    bp = _attach(_book(), cov=NOT_PSD)
    prog, _ = translate(bp)
    cert = verify(prog, bp)
    assert not cert.verified
    with pytest.raises(ValueError, match="unverified"):
        solve(prog)
    with pytest.raises(ValueError, match="unverified"):
        export(prog, cert, bp, include_dense=False)


# ---------------------------------------------------------------------------
# HORIZON, from a file
# ---------------------------------------------------------------------------


def test_daily_covariance_with_monthly_alpha_fails_horizon_from_a_file():
    """
    THE case this input surface exists for. A daily vendor risk model paired with a
    monthly alpha forecast is routine on a real desk. It is dimensionally sound and
    single-measure; the frequencies differ by a factor of 21 and only HORIZON sees it.
    """
    bp = _attach(
        _book("Long only and fully invested. Mean variance."),
        mu=MU,
        mu_periodicity=Periodicity.MONTHLY,
    )
    prog, g = _gates(bp, risk_aversion=2.5)
    assert prog.objective.label == "mean_variance_utility"
    assert g["DIM"].passed, "DIM cannot see a frequency mismatch"
    assert g["MEASURE"].passed, "neither can MEASURE"
    assert not g["HORIZON"].passed
    assert "mu:monthly" in g["HORIZON"].detail and "Sigma:daily" in g["HORIZON"].detail


def test_matching_frequencies_verify():
    bp = _attach(
        _book("Long only and fully invested. Mean variance."),
        mu=MU,
        mu_periodicity=Periodicity.DAILY,
        mu_measure=Measure.PHYSICAL,
    )
    prog, g = _gates(bp, risk_aversion=2.5)
    assert g["HORIZON"].passed and verify(prog, bp).verified


def test_omitted_mu_metadata_when_expected_returns_present_is_refused():
    bp = _attach(_book(), mu=MU, omit_mu_metadata=True)
    assert any(h.code == "FH-PERIOD" and h.blocking for h in bp.hazards)
    assert any(h.code == "FH-MEASURE" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


def test_unknown_mu_periodicity_is_blocking():
    bp = _attach(_book(), mu=MU, mu_periodicity=Periodicity.UNKNOWN)
    assert any(h.code == "FH-PERIOD" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


def test_mu_periodicity_without_expected_returns_is_refused():
    bp = _attach(_book(), mu_periodicity=Periodicity.MONTHLY)
    assert any(h.code == "FH-PERIOD" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


# ---------------------------------------------------------------------------
# MEASURE, from a file
# ---------------------------------------------------------------------------


def test_a_risk_neutral_model_is_tagged_q_end_to_end():
    bp = _attach(_book(), measure=Measure.RISK_NEUTRAL, mu=MU)
    prog, g = _gates(bp)
    assert prog.params["Sigma"].meas == Measure.RISK_NEUTRAL
    assert prog.params["mu"].meas == Measure.RISK_NEUTRAL
    # self-consistent: a pure Q program is legitimate, just not mixable with P
    assert g["MEASURE"].passed


def test_declared_measure_reaches_the_parameters():
    for m in (Measure.PHYSICAL, Measure.RISK_NEUTRAL):
        bp = _attach(_book(), measure=m)
        prog, _ = _gates(bp)
        assert prog.params["Sigma"].meas == m


def test_physical_alpha_with_risk_neutral_covariance_fails_measure_from_a_file():
    """P-alpha + Q-cov is the MEASURE motivating case; both must be declarable."""
    bp = _attach(
        _book("Long only and fully invested. Mean variance."),
        measure=Measure.RISK_NEUTRAL,
        mu=MU,
        mu_measure=Measure.PHYSICAL,
    )
    prog, g = _gates(bp, risk_aversion=2.5)
    assert prog.params["Sigma"].meas == Measure.RISK_NEUTRAL
    assert prog.params["mu"].meas == Measure.PHYSICAL
    assert not g["MEASURE"].passed


def test_neutral_measure_is_refused():
    bp = _attach(_book(), measure=Measure.NEUTRAL)
    assert any(h.code == "FH-MEASURE" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


# ---------------------------------------------------------------------------
# No invented first moment
# ---------------------------------------------------------------------------


def test_mean_variance_without_expected_returns_is_refused():
    bp = _attach(_book("Long only and fully invested. Mean variance."))
    with pytest.raises(TranslationError, match="no expected returns"):
        _gates(bp, risk_aversion=2.5)


# ---------------------------------------------------------------------------
# Refusal at the boundary: everything declared, nothing inferred
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw,code",
    [
        ({"convention": ReturnConvention.UNKNOWN}, "FH-RETCONV"),
        ({"periodicity": Periodicity.UNKNOWN}, "FH-PERIOD"),
    ],
)
def test_unstated_conventions_are_blocking(kw, code):
    bp = _attach(_book(), **kw)
    assert any(h.code == code and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


def test_wrong_sized_covariance_is_refused():
    bp = _attach(_book(), cov=[[0.04, 0.01], [0.01, 0.04]])
    assert any(h.code == "FH-RAGGED" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


def test_asymmetric_covariance_is_refused_not_symmetrised():
    bp = _attach(_book(), cov=[[0.04, 0.02, 0.01], [0.01, 0.04, 0.01], [0.01, 0.01, 0.04]])
    h = [x for x in bp.hazards if x.code == "FH-ASYMM"]
    assert h and h[0].blocking and "not symmetric" in h[0].message
    assert bp.risk_model is None


def test_string_covariance_rows_are_refused():
    bp = from_risk_model(
        from_holdings_csv(BOOK_AB, name="s"),
        {"covariance": ["11", "11"], "asset_order": ["A", "B"]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-RAGGED" and "lists" in h.message for h in bp.hazards)
    assert bp.risk_model is None


def test_non_mapping_payload_is_a_hazard_not_an_exception():
    bp = from_risk_model(
        _book(),
        [[0.04, 0.01], [0.01, 0.04]],
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-NOCOL" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None


def test_failed_attach_clears_a_prior_model():
    bp = _attach(_book())
    assert bp.risk_model is not None
    prior_source = bp.risk_model.source
    bp = from_risk_model(
        bp,
        {
            "covariance": [[0.04, 0.01, 0.01], [0.01, 0.04, 0.01]],
            "asset_order": ["A", "B", "C"],
        },
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-RAGGED" and h.blocking for h in bp.hazards)
    assert bp.risk_model is None
    assert not any(
        h.code == "FH-SUPPLIED" and prior_source in h.message for h in bp.hazards
    )


def test_non_finite_covariance_is_refused():
    bp = _attach(_book(), cov=[[float("nan"), 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]])
    assert any(h.code == "FH-NONFINITE" and h.blocking for h in bp.hazards)


@pytest.mark.parametrize(
    "bad_obs",
    ["x", "", None, -5, float("nan"), [1], {"a": 1}, "2M", "50%", 1.5, True, "²"],
)
def test_malformed_n_observations_is_recorded_not_raised(bad_obs):
    """
    Regression: a non-numeric n_observations used to raise ValueError out of the
    extractor. Nothing may escape the trusted boundary as an exception -- metadata
    that cannot be parsed is recorded and dropped, never guessed.
    """
    payload = {"covariance": PSD, "asset_order": ["A", "B", "C"], "n_observations": bad_obs}
    bp = from_risk_model(
        _book(),
        json.dumps(payload, default=str),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert bp.risk_model is not None
    assert bp.risk_model.n_observations == 0
    assert any(h.code == "FH-NOBS" and not h.blocking for h in bp.hazards)


def test_fuzzed_risk_model_payloads_never_raise():
    """The boundary contract: malformed input becomes a hazard, never an exception."""
    covs = [
        None,
        [],
        [[]],
        [[1]],
        "x",
        [[1, 2], [3]],
        [["a", "b"], ["c", "d"]],
        [[float("nan"), 0], [0, 1]],
        [[1, 0], [0, 1]],
        [[1, 2], [2, 1]],
        ["11", "11"],
    ]
    mus = [None, [], [1], ["x", "y"], [float("inf"), 0]]
    extras = [
        {},
        {"n_observations": "2M"},
        {"n_observations": "²"},
        {"asset_order": ["Z"]},
        {"asset_order": "ABC"},
        {"source": "sample"},
    ]
    for cov in covs:
        for mu in mus:
            for extra in extras:
                payload = {"covariance": cov, **extra}
                if mu is not None:
                    payload["expected_returns"] = mu
                for p in (
                    payload,
                    json.dumps(payload, default=str),
                    "{bad",
                    "[]",
                    "null",
                    [[1]],
                ):
                    from_risk_model(
                        _book(),
                        p,
                        convention=ReturnConvention.ARITHMETIC,
                        periodicity=Periodicity.DAILY,
                        measure=Measure.PHYSICAL,
                    )


def test_extraction_does_not_mutate_the_callers_data():
    """A supplied matrix must be copied, not aliased: the caller's list stays theirs."""
    cov = [[0.04, 0.01, 0.01], [0.01, 0.04, 0.01], [0.01, 0.01, 0.04]]
    payload = {
        "covariance": cov,
        "expected_returns": list(MU),
        "asset_order": ["A", "B", "C"],
        "mu_periodicity": "daily",
        "mu_measure": "P",
    }
    bp = from_risk_model(
        _book(),
        payload,
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    cov[0][0] = 99.0
    assert bp.risk_model.covariance[0][0] == 0.04
    assert payload["covariance"][0][0] == 99.0  # caller's object, caller's change


def test_malformed_json_is_a_hazard_not_an_exception():
    bp = from_risk_model(
        _book(),
        "{not json",
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
    )
    assert any(h.code == "FH-JSONPARSE" and h.blocking for h in bp.hazards)


def test_content_hash_includes_provenance_fields():
    a = _attach(_book(), measure=Measure.PHYSICAL, source="a")
    b = _attach(_book(), measure=Measure.RISK_NEUTRAL, source="a")
    c = _attach(_book(), measure=Measure.PHYSICAL, source="b")
    assert a.content_hash() != b.content_hash()
    assert a.content_hash() != c.content_hash()


def test_sample_estimated_models_are_unchanged_by_the_new_fields():
    """Regression: the existing returns-panel path keeps its defaults and behaviour."""
    bp = from_holdings_csv(BOOK, name="rm")
    panel = {
        s: [0.01 * math.sin(t * 0.3 + i) for t in range(80)]
        for i, s in enumerate(bp.symbols)
    }
    bp = from_returns_panel(
        bp,
        panel,
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )
    assert bp.risk_model.measure == Measure.PHYSICAL
    assert bp.risk_model.origin == RiskModelOrigin.SAMPLE
    assert bp.risk_model.source == "sample"
    assert bp.risk_model.mu_frequency == Periodicity.DAILY
