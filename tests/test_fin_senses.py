"""
Context-dependent senses: reading a word in the document it came from.

Some words are ambiguous in the table and unambiguous in a document. "Treasury" in
a book of holdings is a Treasury security; "treasury" on an issuer's own balance
sheet is treasury STOCK -- repurchased shares, a contra-equity account. Those are
two different instruments, and no amount of staring at the string decides between
them.

This is overload resolution, not guessing, and these tests pin the three properties
that make that claim true:

  1. SAFETY      -- with no context, resolution is byte-identical to the plain table
                    lookup. Context can only ever ADD information.
  2. GRADED      -- DECISIVE evidence (a deduction) earns EXACT; INDICATIVE evidence
                    (strong circumstantial support) pins the meaning but stays PARTIAL.
  3. REFUSAL     -- when two readings are licensed at once, the system refuses rather
                    than breaking the tie.
"""

from __future__ import annotations

from fin.extractors import from_holdings_csv
from fin.ir import MappingConfidence
from fin.phi_fin import Domain, EvidenceStrength, PhiFin, ResolutionContext

# ---------------------------------------------------------------------------
# 1. Safety: no context means no change
# ---------------------------------------------------------------------------


def test_no_context_is_identical_to_the_plain_table():
    """
    The property that makes this layer safe to add: with no context, every surface
    resolves exactly as `asset()` does today.
    """
    for surface, entry in PhiFin.ASSET_MAP.items():
        r = PhiFin.resolve(surface)
        assert r is not None, surface
        assert r.primitive == entry.primitive, surface
        assert r.confidence == entry.confidence, surface


def test_empty_context_is_also_a_no_op():
    empty = ResolutionContext()
    assert empty.is_empty()
    r = PhiFin.resolve("treasury", empty)
    assert r.confidence == PhiFin.asset("treasury").confidence


def test_a_word_with_no_senses_is_unaffected_by_context():
    ctx = ResolutionContext(domain=Domain.PORTFOLIO_HOLDINGS, sector="Technology")
    r = PhiFin.resolve("common stock", ctx)
    assert r.primitive == "EQUITY" and r.is_exact()
    assert r.evidence == ()  # nothing fired; it was already exact


def test_unknown_surface_still_returns_nothing():
    assert PhiFin.resolve("Level 3 Private Placement", ResolutionContext(
        domain=Domain.PORTFOLIO_HOLDINGS)) is None


# ---------------------------------------------------------------------------
# 2. The multi-meaning resolution
# ---------------------------------------------------------------------------


def test_treasury_is_a_bond_in_a_book_of_holdings():
    """A portfolio cannot hold treasury stock -- that line lives on the issuer's books."""
    r = PhiFin.resolve("treasury", ResolutionContext(domain=Domain.PORTFOLIO_HOLDINGS))
    assert r.primitive == "BOND"
    assert r.confidence == MappingConfidence.EXACT
    assert r.evidence and "cannot contain treasury stock" in r.evidence[0]


def test_treasury_is_equity_on_corporate_accounts():
    """The same word, the other instrument -- decided by the document, not a guess."""
    r = PhiFin.resolve("treasury", ResolutionContext(domain=Domain.CORPORATE_ACCOUNTS))
    assert r.primitive == "EQUITY"
    assert r.confidence == MappingConfidence.EXACT
    assert r.evidence and "treasury STOCK" in r.evidence[0]


def test_bare_class_letters_resolve_when_the_line_is_share_denominated():
    """
    sshPrnamtType == SH is better evidence than the class string ever was: a debt
    tranche is never reported in shares.
    """
    ctx = ResolutionContext(domain=Domain.REGULATORY_13F, amount_type="SH")
    for surface in ("cl a", "cl b"):
        r = PhiFin.resolve(surface, ctx)
        assert r.primitive == "EQUITY" and r.is_exact(), surface


def test_note_is_debt_when_reported_as_a_principal_amount():
    """Only a debt instrument carries a principal, so PRN entails BOND."""
    r = PhiFin.resolve("note", ResolutionContext(amount_type="PRN"))
    assert r.primitive == "BOND" and r.is_exact()


# ---------------------------------------------------------------------------
# 3. Graded confidence: deduction vs circumstantial evidence
# ---------------------------------------------------------------------------


def test_indicative_evidence_pins_the_meaning_but_stays_partial():
    """
    A sector column is strong evidence and not proof -- sector labels are desk
    conventions and are sometimes wrong. It must not reach the deterministic path.
    """
    r = PhiFin.resolve("treasury", ResolutionContext(sector="Fixed Income"))
    assert r.primitive == "BOND"
    assert r.confidence == MappingConfidence.PARTIAL
    assert "does not entail" in r.notes


def test_decisive_beats_indicative_when_both_agree():
    """Same reading from both: the deduction governs, so it is EXACT."""
    r = PhiFin.resolve(
        "treasury",
        ResolutionContext(domain=Domain.PORTFOLIO_HOLDINGS, sector="Fixed Income"),
    )
    assert r.primitive == "BOND" and r.is_exact()


def test_every_sense_declares_a_strength_and_a_reason():
    for surface, senses in PhiFin.SENSES.items():
        assert senses, surface
        for s in senses:
            assert isinstance(s.strength, EvidenceStrength), surface
            assert s.why.strip(), f"{surface}: a guard must explain itself"
            assert s.guard_name != "<anonymous>", f"{surface}: guards must be nameable"


# ---------------------------------------------------------------------------
# 4. Refusal on conflict
# ---------------------------------------------------------------------------


def test_conflicting_evidence_refuses_rather_than_choosing():
    """
    Corporate accounts (treasury stock -> EQUITY) and a fixed-income sector label
    (-> BOND) are both licensed. Breaking that tie is exactly the failure this
    system exists to prevent.
    """
    r = PhiFin.resolve(
        "treasury",
        ResolutionContext(domain=Domain.CORPORATE_ACCOUNTS, sector="Fixed Income"),
    )
    assert r.conflict
    assert r.confidence == MappingConfidence.PARTIAL
    assert "refusing to choose" in r.notes


# ---------------------------------------------------------------------------
# 5. End to end through extraction
# ---------------------------------------------------------------------------


_BOOK = "symbol,quantity,price,asset_class,sector\nIEF,200,95,treasury,Fixed Income\n"


def test_holdings_file_resolves_treasury_to_a_bond_and_records_why():
    bp = from_holdings_csv(_BOOK, name="b")
    pos = bp.positions[0]
    assert pos.primitive == "BOND"
    # a holdings file is a book of holdings, so the reading is decided, not partial
    assert bp.primitives["BOND"] == MappingConfidence.EXACT
    assert any(h.code == "FH-SENSE" for h in bp.hazards)
    assert not any(h.code == "FH-PARTIAL" for h in bp.hazards)


def test_same_file_read_as_corporate_accounts_conflicts_and_blocks():
    bp = from_holdings_csv(_BOOK, name="b", domain=Domain.CORPORATE_ACCOUNTS)
    conflict = [h for h in bp.hazards if h.code == "FH-SENSE-CONFLICT"]
    assert conflict and conflict[0].blocking


def test_corporate_accounts_reads_treasury_as_equity():
    bp = from_holdings_csv(
        "symbol,quantity,price,asset_class\nOWN,200,95,treasury\n",
        name="b",
        domain=Domain.CORPORATE_ACCOUNTS,
    )
    assert bp.positions[0].primitive == "EQUITY"
    assert bp.primitives["EQUITY"] == MappingConfidence.EXACT


def test_unambiguous_terms_are_untouched_by_the_domain():
    for dom in (Domain.PORTFOLIO_HOLDINGS, Domain.CORPORATE_ACCOUNTS, Domain.UNKNOWN):
        bp = from_holdings_csv(
            "symbol,quantity,price,asset_class\nAAPL,10,190,common stock\n",
            name="b",
            domain=dom,
        )
        assert bp.positions[0].primitive == "EQUITY"


def test_senses_are_covered_by_the_phi_fingerprint():
    """A guard is trusted base: swapping one must be detectable."""
    before = PhiFin.fingerprint()
    original = PhiFin.SENSES
    try:
        PhiFin.SENSES = {k: v for k, v in original.items() if k != "treasury"}
        assert PhiFin.fingerprint() != before
    finally:
        PhiFin.SENSES = original
    assert PhiFin.fingerprint() == before
