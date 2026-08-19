"""
The phi-table audit tooling.

This module exists to make the trusted-base audit executable rather than a vague
instruction to "go review the table". The tests concentrate on the properties that
make the output *usable in a meeting*:

  * ranking by market value, not frequency -- a term on one large position matters
    more than a term on fifty small ones, and frequency ranking inverts that;
  * the harvest must not abort on one malformed file, because real directories
    contain them;
  * agent proposals must arrive as suggestions with evidence, never as applied
    mappings;
  * `blast_radius` mutates global state and MUST restore it -- a leak there would
    silently corrupt every later call in the process.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fin.audit import (
    EntryRank,
    HarvestReport,
    SignOff,
    coverage_report,
    harvest,
    load_signoffs,
    questionnaire,
    rank_entries,
    save_signoffs,
)
from fin.phi_fin import PhiFin

BOOK_A = """ticker,shares,px,security_type,gics_sector,ccy
AAPL,5000,190.00,Common Stock,Technology,USD
MSFT,3000,410.00,Common Stock,Technology,USD
T 4.5 2031,2500,98.75,Sr Secured Nts,Corporate,USD
GLDM,9000,52.40,Precious Metals Trust,Commodities,USD
"""

BOOK_B = """ticker,shares,px,security_type,gics_sector
JNJ,4000,155.00,Common Stock,Healthcare
PRIVATE_CO,1000,250.00,Level 3 Private Placement,Private
"""


@pytest.fixture
def desk(tmp_path: Path) -> Path:
    (tmp_path / "book_a.csv").write_text(BOOK_A)
    (tmp_path / "book_b.csv").write_text(BOOK_B)
    return tmp_path


def _files(d: Path) -> list[Path]:
    return sorted(d.glob("*.csv"))


# ---------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------


def test_harvest_scans_every_file(desk):
    rep = harvest(_files(desk))
    assert rep.files_scanned == 2
    assert rep.positions_seen == 6


def test_harvest_finds_unmapped_vocabulary(desk):
    rep = harvest(_files(desk))
    surfaces = {t.surface for t in rep.unmapped}
    assert "Sr Secured Nts" in surfaces
    assert "Level 3 Private Placement" in surfaces
    assert "Common Stock" not in surfaces  # this one IS mapped


def test_harvest_ranks_by_market_value_not_frequency():
    """
    The ordering that makes the review worth doing. One large position under an
    unmapped term outranks many small ones, and frequency ranking gets this exactly
    backwards.
    """
    import io
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "b.csv"
        p.write_text(
            "ticker,shares,px,security_type\n"
            "BIG,1000,1000.00,Rare Instrument\n"  # 1,000,000 on one line
            + "".join(f"S{i},1,1.00,Common Widget\n" for i in range(50))  # 50 tiny lines
        )
        rep = harvest([p])
        assert rep.unmapped[0].surface == "Rare Instrument"
        assert rep.unmapped[0].occurrences == 1
        assert rep.unmapped[1].occurrences == 50


def test_harvest_computes_market_value_coverage(desk):
    rep = harvest(_files(desk))
    assert 0.0 < rep.coverage < 1.0
    assert abs(rep.mapped_market_value + sum(t.market_value for t in rep.unmapped)
               - rep.total_market_value) < 1e-6


def test_harvest_survives_a_malformed_file(desk):
    """Real directories contain junk; one bad file must not abort the scan."""
    (desk / "broken.csv").write_text("this is not a csv at all\x00\x01")
    rep = harvest(_files(desk))
    assert rep.files_scanned >= 2  # the good ones still landed


def test_harvest_survives_an_unreadable_file(desk, monkeypatch):
    missing = desk / "does_not_exist.csv"
    rep = harvest([missing])
    assert rep.files_scanned == 0
    assert any("does_not_exist" in f for f in rep.files_failed)


def test_harvest_flags_unresolved_columns(desk):
    (desk / "extra.csv").write_text(
        "ticker,shares,px,security_type,internal_book_code\nA,1,10,Common Stock,XYZ\n"
    )
    rep = harvest(_files(desk))
    assert "internal_book_code" in rep.unknown_columns


def test_harvest_attaches_agent_proposals_with_evidence(desk):
    rep = harvest(_files(desk), propose=True)
    nts = next(t for t in rep.unmapped if t.surface == "Sr Secured Nts")
    assert nts.agent_proposal == "BOND"
    assert nts.agent_evidence
    assert any("morphology" in e for e in nts.agent_evidence)


def test_harvest_proposals_stay_below_the_auto_accept_bar(desk):
    """
    A proposal in an audit document is a suggestion for a human. If any arrived at
    a confidence that would auto-apply, the review would be rubber-stamping.
    """
    from fin.agent import AUTO_ACCEPT_THRESHOLD

    rep = harvest(_files(desk), propose=True)
    for t in rep.unmapped:
        if t.agent_proposal:
            assert t.agent_confidence < AUTO_ACCEPT_THRESHOLD


def test_harvest_can_be_run_without_proposals(desk):
    rep = harvest(_files(desk), propose=False)
    assert all(t.agent_proposal is None for t in rep.unmapped)


def test_harvest_never_mutates_the_phi_table(desk):
    before = dict(PhiFin.ASSET_MAP)
    harvest(_files(desk))
    assert PhiFin.ASSET_MAP == before


def test_harvest_records_example_symbols(desk):
    rep = harvest(_files(desk))
    t = next(x for x in rep.unmapped if x.surface == "Sr Secured Nts")
    assert "T 4.5 2031" in t.example_symbols
    assert "book_a.csv" in t.example_files


def test_harvest_serializes(desk):
    d = harvest(_files(desk)).to_dict()
    json.dumps(d)
    assert "coverage" in d and "unmapped" in d


def test_empty_input_gives_zero_coverage_without_dividing_by_zero():
    rep = harvest([])
    assert rep.coverage == 0.0
    assert rep.files_scanned == 0


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_rank_covers_every_phi_entry():
    ranks = rank_entries()
    assert len(ranks) == len(PhiFin.ASSET_MAP) + len(PhiFin.STAT_MAP)


def test_rank_orders_high_priority_first():
    ranks = rank_entries()
    priorities = [r.priority for r in ranks]
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    assert priorities == sorted(priorities, key=lambda p: order[p])


def test_exact_entries_used_by_the_book_are_high_priority(desk):
    """
    A wrong EXACT entry is invisible: the pipeline applies it with no further
    checking. Those are what the review time should go to.
    """
    ranks = rank_entries(_files(desk))
    cs = next(r for r in ranks if r.surface == "common stock")
    assert cs.confidence == "exact"
    assert cs.market_value_at_stake > 0
    assert cs.priority == "HIGH"


def test_partial_entries_are_never_high_priority():
    """A PARTIAL mapping is already flagged on every certificate, so it is visible."""
    for r in rank_entries():
        if r.confidence == "partial":
            assert r.priority == "LOW"


def test_ranking_accumulates_market_value_across_files(desk):
    ranks = rank_entries(_files(desk))
    cs = next(r for r in ranks if r.surface == "common stock")
    # AAPL 950k + MSFT 1.23m + JNJ 620k
    assert abs(cs.market_value_at_stake - (950_000 + 1_230_000 + 620_000)) < 1.0
    assert cs.portfolios_touched == 3


def test_ranking_without_portfolios_still_works():
    ranks = rank_entries(None)
    assert ranks
    assert all(r.market_value_at_stake == 0.0 for r in ranks)


def test_rank_serializes():
    d = rank_entries()[0].to_dict()
    json.dumps(d)
    assert "priority" in d


def test_ranking_ignores_unreadable_portfolio_files(tmp_path):
    ranks = rank_entries([tmp_path / "nope.csv"])
    assert ranks  # did not raise


# ---------------------------------------------------------------------------
# Blast radius -- must restore global state
# ---------------------------------------------------------------------------


def test_blast_radius_restores_the_table_afterwards():
    """
    This function deliberately mutates PhiFin. A leak would silently corrupt every
    later call in the process, which is the exact failure class this project is
    organized against.
    """
    from fin.audit import blast_radius

    before = dict(PhiFin.ASSET_MAP)
    blast_radius("common stock")
    assert PhiFin.ASSET_MAP == before


def test_blast_radius_of_an_unknown_term_is_zero():
    from fin.audit import blast_radius

    assert blast_radius("not a real term at all") == 0


def test_blast_radius_of_a_used_term_is_positive():
    """Removing 'common stock' must change corpus outcomes, or the measure is broken."""
    from fin.audit import blast_radius

    assert blast_radius("common stock") > 0


# ---------------------------------------------------------------------------
# Questionnaire
# ---------------------------------------------------------------------------


def test_questionnaire_leads_with_the_desks_own_vocabulary(desk):
    """
    Section ordering is deliberate: the terms with money attached come first, and
    confirming that 'common stock' means EQUITY comes last.
    """
    doc = questionnaire(rank_entries(_files(desk)), harvest(_files(desk)))
    i_own = doc.index("Vocabulary in your files")
    i_existing = doc.index("Existing mappings")
    assert i_own < i_existing


def test_questionnaire_includes_every_unmapped_term(desk):
    rep = harvest(_files(desk))
    doc = questionnaire(rank_entries(_files(desk)), rep)
    for t in rep.unmapped:
        assert t.surface in doc


def test_questionnaire_shows_share_of_book_per_term(desk):
    doc = questionnaire(rank_entries(_files(desk)), harvest(_files(desk)))
    assert "% of book" in doc


def test_questionnaire_lists_every_ambiguous_word():
    from fin.stats import AMBIGUOUS

    doc = questionnaire(rank_entries())
    for word in AMBIGUOUS:
        assert f"`{word}`" in doc


def test_questionnaire_asks_about_required_conventions():
    doc = questionnaire(rank_entries())
    for c in ("return convention", "periodicity", "risk-free rate",
              "turnover convention", "EWMA lambda"):
        assert c in doc


def test_questionnaire_has_answer_slots():
    doc = questionnaire(rank_entries())
    assert doc.count("->") >= 10


def test_questionnaire_has_a_signoff_block():
    doc = questionnaire(rank_entries())
    assert "Reviewer name" in doc and "Date:" in doc


def test_questionnaire_works_without_a_harvest():
    doc = questionnaire(rank_entries(), None)
    assert "Words this system refuses to resolve" in doc
    assert "Vocabulary in your files" not in doc


def test_questionnaire_states_why_the_answers_matter():
    """A reviewer who does not know the stakes will not answer carefully."""
    doc = questionnaire(rank_entries())
    assert "gate-passing, and false" in doc


# ---------------------------------------------------------------------------
# Sign-off
# ---------------------------------------------------------------------------


def test_signoff_round_trips(tmp_path):
    path = tmp_path / "sig.json"
    s = {
        "common stock": SignOff(
            surface="common stock", primitive="EQUITY", reviewer="A. Reviewer",
            reviewed_on="2026-07-22", desk="Global Equity", verbatim="yes, ordinary shares",
        )
    }
    save_signoffs(s, path)
    back = load_signoffs(path)
    assert back["common stock"].reviewer == "A. Reviewer"
    assert back["common stock"].verbatim == "yes, ordinary shares"


def test_load_signoffs_returns_empty_when_absent(tmp_path):
    assert load_signoffs(tmp_path / "nothing.json") == {}


def test_coverage_report_counts_unsigned_entries():
    cov = coverage_report({})
    assert cov["signed_off"] == 0
    assert cov["unsigned"] == cov["exact_entries"]
    assert cov["fraction_signed"] == 0.0


def test_coverage_report_counts_signed_entries():
    # Both terms must still be EXACT: sign-off is scoped to the entries the pipeline
    # trusts completely. ("treasury" was downgraded to PARTIAL in the phi review --
    # a sign-off on a PARTIAL entry deliberately does not count, see the test below.)
    cov = coverage_report(
        {
            "common stock": SignOff("common stock", "EQUITY", "R", "2026-07-22"),
            "us treasury note": SignOff("us treasury note", "BOND", "R", "2026-07-22"),
        }
    )
    assert cov["signed_off"] == 2
    assert cov["reviewers"] == ["R"]


def test_signoff_on_a_partial_entry_does_not_count_as_coverage():
    """
    Sign-off measures confirmation of the entries the pipeline TRUSTS -- the EXACT
    ones. A PARTIAL entry is already flagged on every certificate, so signing it off
    does not increase the trusted-base coverage number.
    """
    cov = coverage_report({"treasury": SignOff("treasury", "BOND", "R", "2026-07-22")})
    assert cov["signed_off"] == 0


def test_coverage_report_distinguishes_vocabulary_from_formulas():
    """
    The distinction that keeps the claim honest: tests verify FORMULAS against
    closed forms, sign-off verifies VOCABULARY. Neither substitutes for the other,
    and conflating them would let a green test suite imply the trusted base is
    confirmed.
    """
    cov = coverage_report({})
    assert "no test can establish" in cov["estimator_note"]
    assert cov["estimators_total"] > 0


def test_unsigned_entries_are_listed_for_action():
    cov = coverage_report({})
    assert "common stock" in cov["unsigned_entries"]
    assert cov["unsigned_entries"] == sorted(cov["unsigned_entries"])
    assert cov["function_word_count"] == len(PhiFin.FUNCTION_WORDS)
    assert "is" in cov["function_words"]


# ---------------------------------------------------------------------------
# Phi table integrity
# ---------------------------------------------------------------------------
#
# Phi is global mutable state. `blast_radius` mutates it deliberately, which is
# fine; the risk is the next function someone writes. These tests pin the machinery
# that makes a leak impossible to introduce silently:
#
#   * a fingerprint sensitive to every field that matters,
#   * a context manager that snapshots, refuses to nest, and verifies on exit,
#   * an autouse guard in conftest.py that checks after EVERY test in the suite.


def test_fingerprint_covers_function_words():
    from fin.phi_fin import PhiFin

    before = PhiFin.fingerprint()
    original = PhiFin.FUNCTION_WORDS
    try:
        PhiFin.FUNCTION_WORDS = frozenset({*original, "xyzzygrammar"})
        assert PhiFin.fingerprint() != before
    finally:
        PhiFin.FUNCTION_WORDS = original
    assert PhiFin.fingerprint() == before


def test_fingerprint_covers_connectives():
    from fin.phi_fin import PhiFin

    before = PhiFin.fingerprint()
    original = PhiFin.CONNECTIVES
    try:
        PhiFin.CONNECTIVES = frozenset({*original, "xyzzyand"})
        assert PhiFin.fingerprint() != before
    finally:
        PhiFin.CONNECTIVES = original
    assert PhiFin.fingerprint() == before


def test_connectives_are_a_subset_of_function_words():
    from fin.phi_fin import PhiFin

    assert PhiFin.CONNECTIVES <= PhiFin.FUNCTION_WORDS


def test_fingerprint_is_stable_across_calls():
    from fin.phi_fin import PhiFin

    assert PhiFin.fingerprint() == PhiFin.fingerprint()


def test_fingerprint_changes_when_a_primitive_changes():
    from fin.phi_fin import PhiFin, phi_override

    before = PhiFin.fingerprint()
    with phi_override(disable_assets=("common stock",)):
        assert PhiFin.fingerprint() != before
    assert PhiFin.fingerprint() == before


def test_fingerprint_covers_confidence_not_only_the_primitive():
    """
    An entry silently downgraded from EXACT to PARTIAL is exactly as damaging as
    one remapped to a different primitive: it changes what the pipeline will admit.
    The fingerprint must see it.
    """
    import dataclasses

    from fin.ir import MappingConfidence
    from fin.phi_fin import PhiFin

    before = PhiFin.fingerprint()
    original = PhiFin.ASSET_MAP["common stock"]
    try:
        PhiFin.ASSET_MAP["common stock"] = dataclasses.replace(
            original, confidence=MappingConfidence.PARTIAL
        )
        assert PhiFin.fingerprint() != before
    finally:
        PhiFin.ASSET_MAP["common stock"] = original
    assert PhiFin.fingerprint() == before


def test_override_disables_the_entry_inside_the_block():
    from fin.phi_fin import PhiFin, phi_override

    with phi_override(disable_assets=("common stock",)):
        assert PhiFin.asset("common stock") is None
    assert PhiFin.asset("common stock") is not None


def test_override_disables_stat_entries_too():
    from fin.phi_fin import PhiFin, phi_override

    with phi_override(disable_stats=("realized volatility",)):
        assert PhiFin.stat("realized volatility") is None
    assert PhiFin.stat("realized volatility") is not None


def test_override_restores_after_an_exception():
    """The failure path is the one that matters; the happy path restores trivially."""
    from fin.phi_fin import PhiFin, phi_override

    before = PhiFin.fingerprint()
    with pytest.raises(ValueError):
        with phi_override(disable_assets=("treasury",)):
            raise ValueError("boom")
    assert PhiFin.fingerprint() == before


def test_override_refuses_to_nest():
    """
    Two overlapping overrides would restore each other's state in the wrong order
    and leave the table subtly wrong -- worse than failing, because it would still
    look plausible.
    """
    from fin.phi_fin import PhiIntegrityError, phi_override

    with pytest.raises(PhiIntegrityError, match="already active"):
        with phi_override():
            with phi_override():
                pass


def test_override_clears_its_flag_after_a_refused_nest():
    """A refused nest must not leave the guard latched, or the next call breaks."""
    from fin.phi_fin import PhiFin, PhiIntegrityError, phi_override

    before = PhiFin.fingerprint()
    with pytest.raises(PhiIntegrityError):
        with phi_override():
            with phi_override():
                pass
    with phi_override(disable_assets=("cash",)):  # must work again
        assert PhiFin.asset("cash") is None
    assert PhiFin.fingerprint() == before


def test_override_restores_entries_added_inside_the_block():
    """
    Restoration is from a full snapshot, not a per-key undo, so an entry ADDED
    inside the block is removed on exit. A per-key approach would leak it.
    """
    from fin.phi_fin import PhiFin, VocabEntry, phi_override
    from fin.ir import MappingConfidence

    before = PhiFin.fingerprint()
    with phi_override():
        PhiFin.ASSET_MAP["sneaky new term"] = VocabEntry(
            "sneaky new term", "EQUITY", MappingConfidence.EXACT
        )
    assert "sneaky new term" not in PhiFin.ASSET_MAP
    assert PhiFin.fingerprint() == before


def test_disabling_an_unknown_surface_is_a_noop():
    from fin.phi_fin import PhiFin, phi_override

    before = PhiFin.fingerprint()
    with phi_override(disable_assets=("no such instrument",)):
        pass
    assert PhiFin.fingerprint() == before


def test_assert_phi_intact_raises_on_drift():
    from fin.phi_fin import PhiIntegrityError, assert_phi_intact

    with pytest.raises(PhiIntegrityError, match="trusted base"):
        assert_phi_intact("definitely-not-the-real-fingerprint")


def test_assert_phi_intact_passes_when_clean():
    from fin.phi_fin import PhiFin, assert_phi_intact

    assert_phi_intact(PhiFin.fingerprint())  # must not raise


def test_blast_radius_uses_the_guarded_path():
    """
    Regression guard. If someone replaces the context manager with a hand-rolled
    try/finally, this still passes -- but the conftest autouse guard would catch a
    leak, and the nesting refusal below proves the sanctioned path is in use.
    """
    from fin.audit import blast_radius
    from fin.phi_fin import PhiIntegrityError, phi_override

    with pytest.raises(PhiIntegrityError, match="already active"):
        with phi_override():
            blast_radius("common stock")
