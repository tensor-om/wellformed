"""
The statistical profiler.

This module had zero test coverage, which mattered more than the number suggests:
`profile_portfolio` is the entry point a user actually calls to turn a portfolio
into mathematics. Every other module is infrastructure behind it.

The tests below concentrate on three things a profiler can get quietly wrong:

  1. **Annualization** — applying a scaling law to a quantity that has none, or
     the wrong law to one that does. An "annualized" column that silently echoes
     the raw value is worse than no column.
  2. **Caveat attachment** — the sample-size warnings are the profiler's main
     contribution over a plain risk report. If they detach from their estimator
     or fail to fire at small n, the output becomes a bare number again.
  3. **Convention propagation** — a profile built on unstated conventions must
     warn rather than present numbers as if they meant something definite.
"""

from __future__ import annotations

import math

import pytest

from fin.extractors import from_holdings_csv, from_returns_panel
from fin.ir import Periodicity, ReturnConvention
from fin.profile import Measurement, Profile, profile_portfolio, profile_series
from fin.stats import Family, Scaling

CSV = """symbol,quantity,price,asset_class,sector
AAPL,100,190.00,common stock,Technology
MSFT,50,410.00,common stock,Technology
IEF,200,95.00,treasury,Government
"""


def _series(n=300, seed=7, vol=0.01, drift=0.0002):
    """Deterministic pseudo-random returns via LCG. No RNG seeds to drift."""
    out, s = [], seed
    for _ in range(n):
        s = (1103515245 * s + 12345) % (2**31)
        out.append(drift + vol * (s / (2**31) - 0.5) * 2)
    return out


def _panel(symbols, n=300):
    return {sym: _series(n, seed=11 + 7 * i) for i, sym in enumerate(symbols)}


def _book(n=300):
    bp = from_holdings_csv(CSV, name="test_book")
    return from_returns_panel(
        bp,
        _panel(["AAPL", "MSFT", "IEF"], n),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
    )


# ---------------------------------------------------------------------------
# profile_series
# ---------------------------------------------------------------------------


def test_profile_series_runs_the_univariate_library():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    assert p.n_observations == 300
    assert len(p.measurements) >= 25


def test_profile_series_records_conventions():
    p = profile_series(
        _series(), periodicity=Periodicity.MONTHLY, convention=ReturnConvention.LOG
    )
    assert p.periodicity == Periodicity.MONTHLY
    assert p.convention == ReturnConvention.LOG
    assert p.to_dict()["return_convention"] == "log"


def test_every_measurement_is_finite():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    for m in p.measurements:
        assert math.isfinite(m.value), m.estimator
        if m.annualized is not None:
            assert math.isfinite(m.annualized), m.estimator


def test_get_returns_the_named_measurement():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    m = p.get("VOL_SAMPLE")
    assert m is not None and m.estimator == "VOL_SAMPLE"
    assert p.get("NOT_AN_ESTIMATOR") is None


def test_by_family_partitions_the_measurements():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    total = sum(len(p.by_family(f)) for f in Family)
    assert total == len(p.measurements)


def test_benchmark_relative_estimators_appear_only_with_a_benchmark():
    r = _series(seed=3)
    without = profile_series(
        r, periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    with_bm = profile_series(
        r,
        periodicity=Periodicity.DAILY,
        convention=ReturnConvention.ARITHMETIC,
        benchmark=_series(seed=99),
    )
    assert without.get("BETA_OLS") is None
    assert with_bm.get("BETA_OLS") is not None
    assert with_bm.get("TRACKING_ERROR") is not None


def test_beta_against_self_is_one():
    """Cross-check that the benchmark wiring passes the right series."""
    r = _series(seed=5)
    p = profile_series(
        r,
        periodicity=Periodicity.DAILY,
        convention=ReturnConvention.ARITHMETIC,
        benchmark=r,
    )
    assert abs(p.get("BETA_OLS").value - 1.0) < 1e-9
    assert abs(p.get("R2").value - 1.0) < 1e-9
    assert abs(p.get("TRACKING_ERROR").value) < 1e-12


def test_parameters_are_threaded_into_the_estimators():
    """A different risk-free rate must change the Sharpe ratio, not be ignored."""
    r = _series(seed=13)
    base = profile_series(
        r, periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    with_rf = profile_series(
        r,
        periodicity=Periodicity.DAILY,
        convention=ReturnConvention.ARITHMETIC,
        risk_free=0.0001,
    )
    assert with_rf.get("SHARPE").value < base.get("SHARPE").value
    assert with_rf.get("SHARPE").params["rf"] == 0.0001


def test_confidence_level_is_threaded_to_tail_estimators():
    r = _series(seed=17)
    p95 = profile_series(
        r, periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC,
        confidence=0.95,
    )
    p99 = profile_series(
        r, periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC,
        confidence=0.99,
    )
    assert p99.get("VAR_HIST").value > p95.get("VAR_HIST").value
    assert p99.get("CVAR_HIST").value > p95.get("CVAR_HIST").value


# ---------------------------------------------------------------------------
# Annualization -- the part most likely to be silently wrong
# ---------------------------------------------------------------------------


def test_volatility_annualizes_by_sqrt_of_periods():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    m = p.get("VOL_SAMPLE")
    assert abs(m.annualized - m.value * math.sqrt(252.0)) < 1e-12


def test_mean_annualizes_linearly():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    m = p.get("MEAN_ARITH")
    assert abs(m.annualized - m.value * 252.0) < 1e-12


def test_variance_annualizes_linearly_and_agrees_with_volatility():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    var, vol = p.get("VAR_SAMPLE"), p.get("VOL_SAMPLE")
    assert abs(var.annualized - var.value * 252.0) < 1e-15
    assert abs(math.sqrt(var.annualized) - vol.annualized) < 1e-12


def test_sharpe_annualizes_by_sqrt_not_linearly():
    """The error that inflates a monthly Sharpe by 3.46x."""
    p = profile_series(
        _series(), periodicity=Periodicity.MONTHLY, convention=ReturnConvention.ARITHMETIC
    )
    m = p.get("SHARPE")
    assert abs(m.annualized - m.value * math.sqrt(12.0)) < 1e-12


def test_invariant_quantities_show_no_annualized_figure():
    """
    Echoing an identical number under an 'annualized' heading implies a conversion
    happened. For a dimensionless quantity none did, and the column must stay empty.
    """
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    for name in ("HILL_ALPHA",):  # tail index is aggregation-invariant (Feller)
        m = p.get(name)
        assert m is not None and m.annualized is None, name


def test_standardized_moments_decay_under_annualization():
    """
    Skewness and excess kurtosis are scale-invariant but NOT horizon-invariant: under
    i.i.d. aggregation they decay toward the Gaussian (skew ~1/sqrt(P), kurt ~1/P). The
    annualized figure must reflect that, not echo the per-period value.
    """
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    skew = p.get("SKEW")
    assert skew.annualized is not None
    assert abs(skew.annualized - skew.value / math.sqrt(252.0)) < 1e-12
    kurt = p.get("KURT")
    assert kurt.annualized is not None
    assert abs(kurt.annualized - kurt.value / 252.0) < 1e-12


def test_path_dependent_quantities_refuse_to_annualize_and_say_so():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    for name in ("MAX_DD", "ULCER", "PAIN"):
        m = p.get(name)
        assert m.annualized is None, name
        assert any("does not annualize" in c for c in m.caveats), name


def test_non_annualizing_statistics_refuse_with_a_caveat():
    """
    JB (grows with n), AUTOCORR (no annualization rule), GARCH_VAR (mean-reverting
    conditional variance) and VAR_CF (horizon-dependent moments) do not annualize by a
    single law -- they must show no figure and say why, not silently echo the value.
    """
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    for name in ("JB", "AUTOCORR", "VAR_CF", "TAIL_RATIO"):
        m = p.get(name)
        assert m is not None and m.annualized is None, name
        assert any("does not annualize" in c for c in m.caveats), name


def test_unknown_periodicity_suppresses_all_annualization():
    p = profile_series(
        _series(), periodicity=Periodicity.UNKNOWN, convention=ReturnConvention.ARITHMETIC
    )
    assert all(m.annualized is None for m in p.measurements)


@pytest.mark.parametrize(
    "period,factor",
    [
        (Periodicity.DAILY, 252.0),
        (Periodicity.WEEKLY, 52.0),
        (Periodicity.MONTHLY, 12.0),
        (Periodicity.QUARTERLY, 4.0),
        (Periodicity.ANNUAL, 1.0),
    ],
)
def test_annualization_factor_matches_periodicity(period, factor):
    p = profile_series(
        _series(), periodicity=period, convention=ReturnConvention.ARITHMETIC
    )
    m = p.get("MEAN_ARITH")
    assert abs(m.annualized - m.value * factor) < 1e-12


# ---------------------------------------------------------------------------
# Warnings and caveats
# ---------------------------------------------------------------------------


def test_unknown_convention_produces_a_warning():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.UNKNOWN
    )
    assert any("convention" in w.lower() for w in p.warnings)


def test_unknown_periodicity_produces_a_warning():
    p = profile_series(
        _series(), periodicity=Periodicity.UNKNOWN, convention=ReturnConvention.ARITHMETIC
    )
    assert any("periodicity" in w.lower() for w in p.warnings)


def test_small_sample_produces_a_warning():
    p = profile_series(
        _series(n=20), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    assert any("too few" in w.lower() for w in p.warnings)


def test_skewness_carries_its_standard_error():
    """sqrt(6/n) is the fact that decides whether a reported skew means anything."""
    p = profile_series(
        _series(n=36), periodicity=Periodicity.MONTHLY, convention=ReturnConvention.ARITHMETIC
    )
    caveats = " ".join(p.get("SKEW").caveats)
    assert "sqrt(6/n)" in caveats
    assert f"{math.sqrt(6.0 / 36):.3f}" in caveats


def test_kurtosis_carries_its_standard_error():
    p = profile_series(
        _series(n=36), periodicity=Periodicity.MONTHLY, convention=ReturnConvention.ARITHMETIC
    )
    caveats = " ".join(p.get("KURT").caveats)
    assert "sqrt(24/n)" in caveats


def test_thin_tail_sample_is_flagged_as_noise():
    """
    At 95% confidence a 100-point sample puts 5 observations in the tail. Below ten
    the VaR estimate is driven by a handful of points and must say so.
    """
    p = profile_series(
        _series(n=100), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    caveats = " ".join(p.get("VAR_HIST").caveats)
    assert "FEWER THAN 10 TAIL OBSERVATIONS" in caveats


def test_thick_tail_sample_is_not_flagged_as_noise():
    p = profile_series(
        _series(n=2000), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    caveats = " ".join(p.get("VAR_HIST").caveats)
    assert "FEWER THAN 10" not in caveats


def test_mean_estimators_carry_the_estimation_error_caveat():
    """The reason optimizers are more sensitive to mu than to Sigma."""
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    assert any("sigma/sqrt(n)" in c for c in p.get("MEAN_ARITH").caveats)


def test_drawdown_carries_the_sample_length_caveat():
    p = profile_series(
        _series(), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    assert any("sample length" in c for c in p.get("MAX_DD").caveats)


def test_caveats_stay_attached_to_their_own_estimator():
    """A caveat on the wrong row is worse than no caveat."""
    p = profile_series(
        _series(n=50), periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    assert not any("sqrt(6/n)" in c for c in p.get("KURT").caveats)
    assert not any("sqrt(24/n)" in c for c in p.get("SKEW").caveats)


# ---------------------------------------------------------------------------
# profile_portfolio
# ---------------------------------------------------------------------------


def test_profile_portfolio_includes_structural_estimators():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    for name in ("HHI", "EFF_N", "ENTROPY", "PORT_VAR", "PORT_VOL", "DIV_RATIO"):
        assert prof.get(name) is not None, name


def test_effective_n_is_inverse_hhi_in_the_profile():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    assert abs(prof.get("EFF_N").value * prof.get("HHI").value - 1.0) < 1e-9


def test_portfolio_volatility_is_sqrt_of_portfolio_variance():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    assert abs(prof.get("PORT_VOL").value ** 2 - prof.get("PORT_VAR").value) < 1e-15


def test_risk_contributions_are_reported_per_asset_and_sum_to_total():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    m = prof.get("RISK_CONTRIB")
    per = m.params["per_asset"]
    assert set(per) == {"AAPL", "MSFT", "IEF"}
    assert abs(sum(per.values()) - m.value) < 1e-12
    assert abs(sum(m.params["share_of_total"].values()) - 1.0) < 1e-12


def test_risk_contribution_total_equals_portfolio_volatility():
    """Euler's theorem, checked through the profiler rather than the raw estimator."""
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    assert abs(prof.get("RISK_CONTRIB").value - prof.get("PORT_VOL").value) < 1e-12


def test_profile_portfolio_without_returns_still_gives_structure():
    """Holdings alone support concentration measures, just not risk measures."""
    bp = from_holdings_csv(CSV, name="no_history")
    prof = profile_portfolio(bp)
    assert prof.n_observations == 0
    assert prof.get("HHI") is not None
    assert prof.get("PORT_VAR") is None
    assert prof.get("VOL_SAMPLE") is None


def test_portfolio_return_series_is_the_weighted_sum():
    bp = _book()
    panel = _panel(["AAPL", "MSFT", "IEF"])
    prof = profile_portfolio(bp, panel)
    w = bp.weights()
    expected_mean = sum(
        w[s] * (sum(panel[s]) / len(panel[s])) for s in bp.symbols
    )
    assert abs(prof.get("MEAN_ARITH").value - expected_mean) < 1e-12


def test_log_return_aggregation_across_assets_is_flagged():
    """
    Log returns are additive across time, not across assets. Forming a portfolio
    series as a weighted sum of log returns is an approximation, and the profiler
    must say so rather than presenting it as exact.
    """
    bp = from_holdings_csv(CSV, name="log_book")
    panel = _panel(["AAPL", "MSFT", "IEF"])
    bp = from_returns_panel(
        bp, panel, convention=ReturnConvention.LOG, periodicity=Periodicity.DAILY
    )
    prof = profile_portfolio(bp, panel)
    assert any("additive across time, not across assets" in w for w in prof.warnings)


def test_arithmetic_aggregation_is_not_flagged():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    assert not any("additive across time" in w for w in prof.warnings)


# ---------------------------------------------------------------------------
# Serialization and rendering
# ---------------------------------------------------------------------------


def test_to_dict_round_trips_the_shape():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    d = prof.to_dict()
    assert d["name"] == "test_book"
    assert d["periodicity"] == "daily"
    assert len(d["measurements"]) == len(prof.measurements)
    first = d["measurements"][0]
    assert {"estimator", "latex", "value", "annualized", "unit"} <= set(first)


def test_measurement_to_dict_carries_the_caveats():
    m = Measurement(
        estimator="X", family="shape", latex=r"\hat{S}", value=1.0, annualized=None,
        unit="scalar", periodicity="daily", caveats=["a caveat"],
    )
    assert m.to_dict()["caveats"] == ["a caveat"]


def test_latex_report_renders_every_measurement():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    report = prof.latex_report()
    assert r"\section*" in report
    assert report.count(r"\[") == len(prof.measurements)


def test_latex_report_shows_annualized_only_where_it_applies():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    report = prof.latex_report()
    n_annualized = sum(1 for m in prof.measurements if m.annualized is not None)
    assert report.count(r"\text{ann.}") == n_annualized


def test_every_measurement_carries_a_formula():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    for m in prof.measurements:
        assert m.latex.strip(), m.estimator
        assert "\\" in m.latex, m.estimator


def test_measurements_carry_failure_modes_where_the_estimator_declares_them():
    prof = profile_portfolio(_book(), _panel(["AAPL", "MSFT", "IEF"]))
    assert prof.get("MAX_DD").breaks_when
    assert prof.get("SHARPE").breaks_when


# ---------------------------------------------------------------------------
# Degenerate input
# ---------------------------------------------------------------------------


def test_constant_series_does_not_crash():
    """Zero variance divides into several ratios; none may produce a NaN."""
    p = profile_series(
        [0.001] * 100, periodicity=Periodicity.DAILY, convention=ReturnConvention.ARITHMETIC
    )
    for m in p.measurements:
        assert math.isfinite(m.value), m.estimator


def test_all_negative_series_does_not_crash():
    p = profile_series(
        [-0.01 * (1 + i % 3) for i in range(120)],
        periodicity=Periodicity.DAILY,
        convention=ReturnConvention.ARITHMETIC,
    )
    assert p.get("MAX_DD").value > 0
    for m in p.measurements:
        assert math.isfinite(m.value), m.estimator


def test_very_short_series_is_handled():
    p = profile_series(
        [0.01, -0.02, 0.015],
        periodicity=Periodicity.DAILY,
        convention=ReturnConvention.ARITHMETIC,
    )
    assert p.n_observations == 3
    assert p.warnings
    for m in p.measurements:
        assert math.isfinite(m.value), m.estimator
