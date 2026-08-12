"""
External-validation layer: ISO 10962 CFI anchoring, and the offline parsers for the
SEC 13F and Ken French fetch tools.

These raise *product completeness*, not correctness. The point is that φ entries and
the numeric side can be anchored to citable public standards a reviewer can check,
and that the pipeline can run over real data rather than only synthetic fixtures.

The network fetches themselves are NOT tested (they hit external hosts and would be
non-deterministic). What is tested is the parsing of a real-format sample, which is
where the actual logic lives — the format quirks of a 13F information table and of
the deliberately-awkward Ken French CSV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fin.phi_fin import ASSET_PRIMITIVES, CFI_ANCHOR, PhiFin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import fetch_13f  # noqa: E402
import fetch_ff  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# ISO 10962 CFI anchoring
# ---------------------------------------------------------------------------


def test_every_asset_primitive_has_a_cfi_anchor():
    """A primitive with no anchor would be a silent gap in the standard mapping."""
    assert set(CFI_ANCHOR) == ASSET_PRIMITIVES


def test_the_clean_anchors_match_the_iso_standard():
    """
    Verified against ISO 10962:2021 (see REFERENCES.md): E=equities, D=debt,
    C=collective investment vehicles. These three are the unambiguous mappings.
    """
    assert PhiFin.cfi_for("EQUITY").letter == "E"
    assert PhiFin.cfi_for("BOND").letter == "D"
    assert PhiFin.cfi_for("FUND").letter == "C"
    for p in ("EQUITY", "BOND", "FUND"):
        assert PhiFin.cfi_for(p).clean


def test_the_approximate_anchors_are_marked_not_clean():
    """
    Honesty is the deliverable: primitives that span several CFI categories, or that
    the standard does not classify, must NOT be presented as clean matches.
    """
    for p in ("REAL_ESTATE", "DERIVATIVE", "CASH", "COMMODITY", "FX"):
        a = PhiFin.cfi_for(p)
        assert not a.clean, f"{p} is not a clean single-category mapping"
        assert a.note, f"{p} must explain why its anchor is approximate"


def test_crypto_is_left_unanchored_rather_than_forced():
    """ISO 10962 has no clean home for digital tokens; forcing one would be a lie."""
    a = PhiFin.cfi_for("CRYPTO")
    assert a.letter == ""
    assert "DTI" in a.note or "24165" in a.note  # points at the correct standard


def test_cfi_coverage_report_is_honest_about_clean_vs_approx():
    cov = PhiFin.cfi_coverage()
    assert cov["anchored"] == cov["asset_terms"]
    assert cov["clean"] + cov["approx"] + cov["unanchored"] == cov["anchored"]
    assert cov["standard"].startswith("ISO 10962")


def test_cfi_anchor_shows_up_in_the_questionnaire(tmp_path):
    """Section 3 (the entries with money at stake) carries the CFI reference column."""
    from fin.audit import questionnaire, rank_entries

    book = tmp_path / "book.csv"
    book.write_text("symbol,quantity,price,asset_class\nAAPL,100,190,common stock\n")
    doc = questionnaire(rank_entries([book]))
    assert "CFI" in doc
    assert "ISO 10962" in doc


# ---------------------------------------------------------------------------
# φ breadth found by real data
# ---------------------------------------------------------------------------


def test_thirteen_f_common_stock_abbreviation_resolves():
    """
    'COM' is the universal titleOfClass for common stock in 13F filings. It was
    unmapped until a real filing exposed it -- this pins the fix.
    """
    e = PhiFin.asset("com")
    assert e is not None and e.primitive == "EQUITY"


def test_real_treasury_and_reit_strings_resolve():
    for surface, primitive in [
        ("us treasury note", "BOND"),
        ("real estate investment trust", "REAL_ESTATE"),
        ("call option", "DERIVATIVE"),
        ("put option", "DERIVATIVE"),
    ]:
        e = PhiFin.asset(surface)
        assert e is not None and e.primitive == primitive, surface


def test_live_13f_equity_share_class_strings_resolve():
    """
    Share-class titleOfClass strings from a LIVE Berkshire Q1-2026 13F-HR (EDGAR acc
    0001193125-26-226661). All are common/capital stock classes -> EQUITY (CFI E).
    Running the harvest over the real filing took it from 91.3% to 100% coverage by
    value; this pins the strings that closed the gap.
    """
    for surface in (
        "CAP STK CL A", "CAP STK CL C", "CL A", "CL B",
        "COM NEW", "COM SER A", "COM SHS SER C",
    ):
        e = PhiFin.asset(surface)
        assert e is not None and e.primitive == "EQUITY", surface


def test_every_partial_entry_names_why_it_is_partial():
    """
    EXACT is reserved for 100%-right mappings; everything else must say WHAT it falls
    short of. An uncategorised PARTIAL is not reviewable.
    """
    from fin.ir import MappingConfidence
    from fin.phi_fin import PartialReason

    for table in (PhiFin.ASSET_MAP, PhiFin.STAT_MAP):
        for surface, e in table.items():
            if e.confidence == MappingConfidence.PARTIAL:
                assert isinstance(e.reason, PartialReason), f"{surface} is PARTIAL with no reason"


def test_downgraded_terms_carry_the_right_reason():
    """The Wave 5 downgrades: right primitive kept, shortfall named."""
    from fin.ir import MappingConfidence
    from fin.phi_fin import PartialReason

    expected = {
        "cap stk cl a": PartialReason.SUPERSET,
        "cl a": PartialReason.AMBIGUOUS_PRIMITIVE,
        "cl b": PartialReason.AMBIGUOUS_PRIMITIVE,
        "treasury": PartialReason.AMBIGUOUS_PRIMITIVE,
        "note": PartialReason.AMBIGUOUS_PRIMITIVE,
        "currency": PartialReason.AMBIGUOUS_PRIMITIVE,
        "t-bill": PartialReason.MISSING_ATTRIBUTE,
        "cd": PartialReason.MISSING_ATTRIBUTE,
        "money market fund": PartialReason.WRAPPER,
        "gold": PartialReason.WRAPPER,
        "reit": PartialReason.SUPERSET,
    }
    for surface, reason in expected.items():
        e = PhiFin.asset(surface)
        assert e is not None, surface
        assert e.confidence == MappingConfidence.PARTIAL, f"{surface} should not be EXACT"
        assert e.reason == reason, surface


def test_unambiguous_terms_stay_exact():
    """Downgrading must not become blanket pessimism: clean words keep EXACT."""
    for surface in ("common stock", "com", "com new", "us treasury note", "equity",
                    "cash", "real estate", "fx", "crypto", "muni"):
        e = PhiFin.asset(surface)
        assert e is not None and e.is_exact(), surface


def test_partials_are_grouped_by_reason_for_review():
    groups = PhiFin.partials_by_reason()
    assert groups, "expected grouped PARTIAL entries"
    assert "(uncategorised)" not in groups
    flat = [e.surface for entries in groups.values() for e in entries]
    assert len(flat) == len(set(flat))  # each term appears in exactly one group


def test_downgrades_do_not_reduce_harvest_coverage(tmp_path):
    """
    Coverage counts a RESOLVED primitive, not an EXACT one -- so downgrading confidence
    must leave real-book coverage untouched. This is what makes Wave 5 safe.
    """
    from fin.audit import harvest

    csv_text = fetch_13f.holdings_to_csv(_sample_holdings())
    tmp = tmp_path / "book.csv"
    tmp.write_text(csv_text)
    assert harvest([tmp]).coverage > 0.9


def test_a_book_using_a_downgraded_term_still_admits_but_is_flagged(tmp_path):
    """
    A PARTIAL keeps the position admitted and records it for audit -- it does not
    reject the book. That is the difference between downgrading and removing.
    """
    from fin.checker import Verdict, check
    from fin.extractors import from_holdings_csv

    book = tmp_path / "b.csv"
    book.write_text("symbol,quantity,price,asset_class\nBIL,100,91.44,t-bill\n")
    res = check(from_holdings_csv(book.read_text(), name="b"))
    assert res.verdict != Verdict.REJECTED
    assert any("t-bill" in t for t in res.partial_terms)


def test_desk_specific_strings_are_still_refused():
    """
    Breadth is standard-justified only. Genuinely desk-specific vocabulary with no
    clean standard home must keep being refused, not guessed.
    """
    assert PhiFin.asset("Sr Secured Nts") is None
    assert PhiFin.asset("Level 3 Private Placement") is None


# ---------------------------------------------------------------------------
# SEC 13F information-table parser
# ---------------------------------------------------------------------------


def _sample_13f() -> str:
    return (FIXTURES / "sample_13f_infotable.xml").read_text()


# The bundled sample uses thousands-style values (Apple 1,750,000 = $1.75B), i.e. a
# pre-2023 filing. Parse it with the matching multiplier.
def _sample_holdings():
    return fetch_13f.parse_infotable(_sample_13f(), value_multiplier=1000.0)


def test_13f_parser_reads_every_holding():
    holdings = _sample_holdings()
    assert len(holdings) == 4
    issuers = {h.issuer for h in holdings}
    assert "APPLE INC" in issuers


def test_13f_value_is_scaled_by_the_supplied_multiplier():
    """Pre-2023 filings report value in thousands; a missing ×1000 is a 1000× error."""
    apple = next(h for h in _sample_holdings() if h.issuer == "APPLE INC")
    assert apple.value_usd == 1_750_000 * 1000.0


def test_13f_value_units_are_gated_by_filing_date():
    """
    SEC switched Column 4 "Value" from thousands to whole dollars at EDGAR 22.4.1
    (2023-01-03). The multiplier must follow the filing date, and a missing date must
    refuse rather than guess.
    """
    from datetime import date

    assert fetch_13f.filing_value_multiplier(date(2022, 12, 31)) == 1000.0
    assert fetch_13f.filing_value_multiplier(date(2023, 1, 3)) == 1.0  # cutover day
    assert fetch_13f.filing_value_multiplier(date(2026, 5, 15)) == 1.0


def test_13f_filed_date_read_from_cover_signature_date():
    cover = """<?xml version="1.0"?>
    <edgarSubmission xmlns="http://www.sec.gov/edgar/thirteenffiler">
      <signatureBlock><signatureDate>05-15-2026</signatureDate></signatureBlock>
    </edgarSubmission>"""
    from datetime import date

    assert fetch_13f.filed_date_from_cover(cover) == date(2026, 5, 15)


def test_13f_missing_cover_date_refuses():
    with pytest.raises(ValueError, match="signatureDate|value units"):
        fetch_13f.filed_date_from_cover("<edgarSubmission></edgarSubmission>")


def test_13f_implausible_total_raises_on_a_units_error():
    """A modern (whole-dollar) filing wrongly scaled ×1000 blows past the $10T guard."""
    xml = """<?xml version="1.0"?>
    <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
      <infoTable><nameOfIssuer>MEGA CO</nameOfIssuer><titleOfClass>COM</titleOfClass>
        <cusip>1</cusip><value>50000000000</value>
        <shrsOrPrnAmt><sshPrnamt>1</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
    </informationTable>"""
    # $50B reported ×1000 = $50T, over the guard.
    with pytest.raises(ValueError, match="units error|exceeds"):
        fetch_13f.parse_infotable(xml, value_multiplier=1000.0)


def test_13f_implied_price_is_value_over_shares():
    apple = next(h for h in _sample_holdings() if h.issuer == "APPLE INC")
    assert apple.implied_price is not None
    assert abs(apple.implied_price - (1_750_000_000.0 / 9_000_000)) < 1e-6


def test_13f_implied_price_is_none_for_option_and_principal_rows():
    """value/shares is a share price; it is meaningless on option or PRN rows."""
    opt = next(h for h in _sample_holdings() if h.put_call)
    assert opt.implied_price is None
    prn = fetch_13f.Holding("BOND CO", "NOTE", "9", 1000.0, 10.0, "PRN")
    assert prn.implied_price is None


def test_13f_putcall_flag_becomes_a_derivative_class():
    opt = next(h for h in _sample_holdings() if h.put_call)
    assert opt.asset_class == "call option"


def test_13f_titleofclass_is_passed_through_unmodified():
    """The desk's own vocabulary must reach the harvest verbatim, not normalized."""
    note = next(h for h in _sample_holdings() if "TREASURY" in h.issuer)
    assert note.asset_class == "NOTE"


def test_13f_csv_feeds_the_harvest_and_covers_most_of_a_real_book(tmp_path):
    from fin.audit import harvest

    csv_text = fetch_13f.holdings_to_csv(_sample_holdings())
    tmp = tmp_path / "book.csv"
    tmp.write_text(csv_text)
    rep = harvest([tmp])
    # With COM / options now mapped, only the genuinely desk-specific line remains.
    assert rep.coverage > 0.9
    assert any("Private Placement" in t.surface for t in rep.unmapped)


def test_13f_fetch_refuses_a_non_compliant_user_agent():
    """SEC returns 403 without a proper User-Agent; refuse early with a clear message."""
    with pytest.raises(ValueError, match="User-Agent"):
        fetch_13f.fetch("https://example.com", "no-email-here")


def test_13f_skips_lines_with_no_value_or_shares():
    xml = """<?xml version="1.0"?>
    <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
      <infoTable><nameOfIssuer>ZERO CO</nameOfIssuer><titleOfClass>COM</titleOfClass>
        <cusip>000</cusip><value>0</value>
        <shrsOrPrnAmt><sshPrnamt>0</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
    </informationTable>"""
    csv_text = fetch_13f.holdings_to_csv(fetch_13f.parse_infotable(xml, value_multiplier=1.0))
    assert "ZERO CO" not in csv_text  # header only


# ---------------------------------------------------------------------------
# Ken French factors parser
# ---------------------------------------------------------------------------


def _sample_ff() -> str:
    return (FIXTURES / "sample_ff_factors.csv").read_text()


def test_ff_parser_finds_the_factor_columns():
    p = fetch_ff.parse_ff_factors(_sample_ff())
    assert p["columns"] == ["Mkt-RF", "SMB", "HML", "RF"]


def test_ff_parser_takes_the_monthly_block_only():
    """The annual block below the blank line must not leak into the monthly series."""
    p = fetch_ff.parse_ff_factors(_sample_ff())
    assert len(p["dates"]) == 5
    assert p["dates"][0] == "192607"
    assert p["dates"][-1] == "192611"


def test_ff_returns_are_scaled_from_percent_to_decimal():
    """F-F quotes returns in percent; a missing /100 is a 100× error."""
    p = fetch_ff.parse_ff_factors(_sample_ff())
    assert abs(p["factors"]["Mkt-RF"][0] - 0.0296) < 1e-12
    assert abs(p["factors"]["RF"][-1] - 0.0031) < 1e-12


def test_ff_rejects_a_file_without_the_market_factor():
    with pytest.raises(ValueError, match="Mkt-RF|header"):
        fetch_ff.parse_ff_factors("not,a,factor,file\n1,2,3,4\n")


def test_ff_rejects_missing_value_sentinels():
    """
    French encodes missing data as -99.99 / -999. Left unhandled these become a
    -99.99% return and destroy any moment estimate, so the parser must refuse.
    """
    csv = (
        ",Mkt-RF,SMB,HML,RF\n"
        "192607,   2.96,  -2.30,  -2.87,   0.22\n"
        "192608,  -99.99,  1.00,   2.00,   0.25\n"   # missing Mkt-RF
        "\n"
        "  Annual Factors: January-December\n"
        "1927,  29.47,  -2.46,  -3.75,   3.12\n"
    )
    with pytest.raises(ValueError, match="sentinel|-99.99|missing"):
        fetch_ff.parse_ff_factors(csv)


def test_ff_accepts_a_fully_populated_series():
    """A clean series with no sentinels must still parse normally."""
    p = fetch_ff.parse_ff_factors(_sample_ff())
    assert len(p["dates"]) == 5 and "Mkt-RF" in p["columns"]


def test_ff_panel_shape_matches_the_factor_model_input():
    """to_returns_panel must produce the {name: series} shape fit_factor_model wants."""
    panel = fetch_ff.to_returns_panel(fetch_ff.parse_ff_factors(_sample_ff()))
    assert set(panel) == {"Mkt-RF", "SMB", "HML", "RF"}
    assert all(len(v) == 5 for v in panel.values())
