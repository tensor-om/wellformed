"""
Pipeline and CLI integration for supplied risk models.

`from_risk_model` and gate coverage live in `test_fin_risk_model_input.py`. These
tests assert the *orchestration* path: `pipeline.run(risk_model=...)` and
`fin_translate.py translate --risk-model`, where the failure that matters is not a
malformed matrix but a well-formed one reaching the certificate through a door
nobody declared. Two surfaces supply a second moment; the pipeline must never pick
between them, and the CLI must never accept a supplied covariance without being
told which probability measure it lives under.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fin.algebra import Measure
from fin.checker import Verdict
from fin.ir import Periodicity, ReturnConvention
from fin.pipeline import run

_ROOT = Path(__file__).resolve().parent.parent

HOLDINGS = """symbol,quantity,price,asset_class
A,100,100,common stock
B,100,100,common stock
C,100,100,common stock
"""

PSD = [[0.04, 0.01, 0.01], [0.01, 0.04, 0.01], [0.01, 0.01, 0.04]]
MU = [0.010, 0.012, 0.009]
MINVAR = "Long only and fully invested. Minimize portfolio variance."
MEANVAR = "Long only and fully invested. Mean variance."


def _psd_payload(*, asset_order: list[str] | None = None, mu: list[float] | None = None) -> str:
    payload: dict = {
        "covariance": PSD,
        "asset_order": asset_order if asset_order is not None else ["A", "B", "C"],
    }
    if mu is not None:
        payload["expected_returns"] = mu
        payload["mu_periodicity"] = "daily"
        payload["mu_measure"] = "P"
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# The supplied path, end to end
# ---------------------------------------------------------------------------


def test_pipeline_supplied_psd_risk_model_verifies():
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MINVAR,
        risk_model=_psd_payload(),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
        source="barra_gem3",
        name="pipeline_psd",
    )
    assert result.check.verdict == Verdict.ADMITTED
    assert result.certificate is not None and result.certificate.verified
    assert result.blueprint.risk_model is not None
    assert result.blueprint.risk_model.source == "barra_gem3"


def test_pipeline_risk_model_without_returns_does_not_estimate():
    """Supplied Sigma must reach the certificate as supplied, byte for byte."""
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MINVAR,
        risk_model=_psd_payload(),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
        name="no_returns",
    )
    rm = result.blueprint.risk_model
    assert rm is not None
    assert rm.origin.value == "supplied"
    assert [list(row) for row in rm.covariance] == PSD


def test_pipeline_accepts_a_mapping_payload():
    """A caller holding a dict must not have to round-trip it through JSON text."""
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MINVAR,
        risk_model={"covariance": PSD, "asset_order": ["A", "B", "C"]},
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
        name="mapping_payload",
    )
    assert result.ok


def test_pipeline_missing_asset_order_rejects():
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MINVAR,
        risk_model=json.dumps({"covariance": PSD}),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
        name="missing_order",
    )
    assert result.check.verdict == Verdict.REJECTED
    assert result.blueprint.risk_model is None
    assert any(h.code == "FH-ORDER" and h.blocking for h in result.blueprint.hazards)


def test_pipeline_horizon_mismatch_fails_gate():
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MEANVAR,
        risk_model=_psd_payload(mu=MU),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.PHYSICAL,
        mu_periodicity=Periodicity.MONTHLY,
        mu_measure=Measure.PHYSICAL,
        risk_aversion=2.5,
        name="horizon_fail",
    )
    assert result.certificate is not None and not result.certificate.verified
    assert "HORIZON" in {g.code for g in result.certificate.failures()}


def test_pipeline_measure_mismatch_fails_gate():
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MEANVAR,
        risk_model=_psd_payload(mu=MU),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        measure=Measure.RISK_NEUTRAL,
        mu_measure=Measure.PHYSICAL,
        risk_aversion=2.5,
        name="measure_fail",
    )
    assert result.certificate is not None and not result.certificate.verified
    assert "MEASURE" in {g.code for g in result.certificate.failures()}


# ---------------------------------------------------------------------------
# One door at a time
# ---------------------------------------------------------------------------


def test_returns_and_risk_model_are_mutually_exclusive():
    """
    Both surfaces supply a second moment. Choosing one by precedence would put a
    Sigma on the certificate that the caller never named, so this is an error at
    the call, before any extraction happens.
    """
    panel = {s: [0.001 * (i + 1)] * 80 for i, s in enumerate(["A", "B", "C"])}
    with pytest.raises(ValueError, match="mutually exclusive"):
        run(
            holdings_csv=HOLDINGS,
            mandate=MINVAR,
            returns=panel,
            risk_model=_psd_payload(),
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
            measure=Measure.PHYSICAL,
            name="dual_surface",
        )


def test_measure_is_required_with_a_supplied_model():
    with pytest.raises(ValueError, match="measure is required"):
        run(
            holdings_csv=HOLDINGS,
            mandate=MINVAR,
            risk_model=_psd_payload(),
            convention=ReturnConvention.ARITHMETIC,
            periodicity=Periodicity.DAILY,
            name="no_measure",
        )


@pytest.mark.parametrize(
    "kw",
    [
        {"measure": Measure.PHYSICAL},
        {"mu_measure": Measure.PHYSICAL},
        {"mu_periodicity": Periodicity.MONTHLY},
    ],
)
def test_supplied_model_declarations_without_a_model_are_refused(kw):
    """Accepting and ignoring them would silently drop a declaration the caller made."""
    with pytest.raises(ValueError, match="no meaning without risk_model"):
        run(holdings_csv=HOLDINGS, mandate=MINVAR, name="orphan_declaration", **kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"convention": ReturnConvention.ARITHMETIC},
        {"periodicity": Periodicity.DAILY},
        {"are_prices": True},
    ],
)
def test_return_declarations_without_a_second_moment_door_are_refused(kw):
    with pytest.raises(ValueError, match="no meaning without returns"):
        run(holdings_csv=HOLDINGS, mandate=MINVAR, name="orphan_declaration", **kw)


@pytest.mark.parametrize(
    "convention,periodicity,code",
    [
        (ReturnConvention.UNKNOWN, Periodicity.DAILY, "FH-RETCONV"),
        (ReturnConvention.ARITHMETIC, Periodicity.UNKNOWN, "FH-PERIOD"),
    ],
)
def test_unstated_conventions_reject_through_the_pipeline(convention, periodicity, code):
    result = run(
        holdings_csv=HOLDINGS,
        mandate=MINVAR,
        risk_model=_psd_payload(),
        convention=convention,
        periodicity=periodicity,
        measure=Measure.PHYSICAL,
        name="unstated",
    )
    assert result.check.verdict == Verdict.REJECTED
    assert any(h.code == code and h.blocking for h in result.blueprint.hazards)


# ---------------------------------------------------------------------------
# The CLI surface
# ---------------------------------------------------------------------------


def _cli(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_ROOT / "fin_translate.py"), *argv],
        capture_output=True,
        text=True,
        cwd=_ROOT,
    )


@pytest.fixture()
def book(tmp_path):
    path = tmp_path / "book.csv"
    path.write_text(HOLDINGS)
    return path


def test_cli_translate_accepts_risk_model_flag(book, tmp_path):
    model = tmp_path / "vendor.json"
    model.write_text(_psd_payload())

    proc = _cli(
        "translate", str(book),
        "--mandate", MINVAR,
        "--risk-model", str(model),
        "--convention", "arithmetic",
        "--periodicity", "daily",
        "--measure", "P",
        "--risk-model-source", "barra_gem3",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["certificate"]["verified"] is True
    assert payload["blueprint"]["risk_model"]["source"] == "barra_gem3"
    assert payload["blueprint"]["risk_model"]["origin"] == "supplied"


def test_cli_risk_model_without_measure_is_a_usage_error(book, tmp_path):
    model = tmp_path / "vendor.json"
    model.write_text(_psd_payload())

    proc = _cli(
        "translate", str(book),
        "--risk-model", str(model),
        "--convention", "arithmetic",
        "--periodicity", "daily",
    )
    assert proc.returncode == 2
    assert "--measure is required" in proc.stderr


def test_cli_refuses_returns_and_risk_model_together(book, tmp_path):
    model = tmp_path / "vendor.json"
    model.write_text(_psd_payload())
    panel = tmp_path / "r.json"
    panel.write_text(json.dumps({s: [0.001] * 80 for s in ("A", "B", "C")}))

    proc = _cli(
        "translate", str(book),
        "--returns", str(panel),
        "--risk-model", str(model),
        "--convention", "arithmetic",
        "--periodicity", "daily",
        "--measure", "P",
    )
    assert proc.returncode == 2
    assert "mutually exclusive" in proc.stderr


def test_cli_horizon_mismatch_reports_a_failed_gate(book, tmp_path):
    """The motivating desk case, expressible from files: daily Sigma, monthly alpha."""
    model = tmp_path / "vendor.json"
    model.write_text(_psd_payload(mu=MU))

    proc = _cli(
        "translate", str(book),
        "--mandate", MEANVAR,
        "--risk-model", str(model),
        "--convention", "arithmetic",
        "--periodicity", "daily",
        "--measure", "P",
        "--mu-periodicity", "monthly",
        "--risk-aversion", "2.5",
    )
    assert proc.returncode == 1
    assert "[FAIL] HORIZON" in proc.stdout


def test_cli_malformed_risk_model_file_is_a_hazard_not_a_traceback(book, tmp_path):
    model = tmp_path / "vendor.json"
    model.write_text("{not json")

    proc = _cli(
        "translate", str(book),
        "--mandate", MINVAR,
        "--risk-model", str(model),
        "--convention", "arithmetic",
        "--periodicity", "daily",
        "--measure", "P",
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "FH-JSONPARSE" in proc.stdout


def test_cli_missing_risk_model_file_exits_cleanly(book, tmp_path):
    missing = tmp_path / "no_such_vendor.json"

    proc = _cli(
        "translate", str(book),
        "--mandate", MINVAR,
        "--risk-model", str(missing),
        "--convention", "arithmetic",
        "--periodicity", "daily",
        "--measure", "P",
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "could not be read" in proc.stderr
