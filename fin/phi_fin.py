"""
Phi -- the mapping table from finance vocabulary to statistical primitives.

Each entry asserts that a *word practitioners use* denotes a *specific
mathematical object*. Soundness of every downstream program rests on this table
being right, and the machine checks only that a mapping EXISTS and is flagged
EXACT. It cannot check that the mapping is TRUE. That is the trusted base. See
DESIGN_FINANCE.md section 4.

Why this table is the interesting artifact
------------------------------------------
Finance is a field where the same word denotes different estimators depending on
desk, vendor, and decade. "Volatility" may be a sample standard deviation of
arithmetic returns, of log returns, annualized by sqrt(252) or sqrt(260), computed
with a 0 or n-1 denominator, possibly EWMA-weighted. Every one of those choices
changes the number. A model trained on portfolios where "volatility" silently
means five different things is learning noise and calling it signal.

So the table below splits overloaded words into distinct primitives and marks the
bare word AMBIGUOUS, which is a blocking condition. The system refuses to guess.
Coverage is traded for assurance, deliberately.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterator, Optional

from fin.ir import MappingConfidence

# ---------------------------------------------------------------------------
# Primitive vocabulary -- the target language of Phi
# ---------------------------------------------------------------------------

# Asset-class primitives. Deliberately coarse: these are the classes over which
# the algebra defines exposure constraints. Finer taxonomy belongs in `sector`.
ASSET_PRIMITIVES = frozenset(
    {"EQUITY", "BOND", "CASH", "COMMODITY", "REAL_ESTATE", "FUND", "DERIVATIVE", "FX", "CRYPTO"}
)


# ---------------------------------------------------------------------------
# ISO 10962 CFI anchoring
# ---------------------------------------------------------------------------
#
# Each asset primitive is anchored to a first-character category of the ISO 10962
# Classification of Financial Instruments (CFI) code -- the international standard
# for describing what a financial instrument IS. This does NOT replace a desk
# sign-off: the CFI says what a "common stock" is in the standard, not what a
# particular desk's export string means. But it converts an entry from "one
# author's assertion" into "matches a citable ISO standard", which a reviewer can
# check independently, and it is honest about exactly where the mapping is clean
# and where it is approximate.
#
# Verified first-character categories (ISO 10962:2021):
#   E = Equities            D = Debt instruments      C = Collective investment vehicles
#   R = Entitlements (rights/warrants)                O = Options
#   F = Futures             S = Swaps                 I = Spot     J = Forwards
#   M = Others (miscellaneous)
# Source: ISO 10962:2021; en.wikipedia.org/wiki/ISO_10962. See REFERENCES.md.
#
# `confidence` here is the CLEANLINESS of the primitive->CFI mapping, distinct from
# the vocabulary MappingConfidence. EXACT means the primitive sits in exactly one
# CFI category; APPROX means it spans several or the CFI has no clean home for it.


@dataclass(frozen=True)
class CFIAnchor:
    letter: str          # CFI first-character category, or "" if the standard has no clean home
    category: str        # human-readable category name
    clean: bool          # True if the primitive maps to exactly one CFI category
    note: str = ""


CFI_ANCHOR: dict[str, CFIAnchor] = {
    "EQUITY": CFIAnchor("E", "Equities", True),
    "BOND": CFIAnchor("D", "Debt instruments", True),
    "FUND": CFIAnchor("C", "Collective investment vehicles", True),
    "REAL_ESTATE": CFIAnchor(
        "E", "Equities", False,
        "A REIT trades as equity (CFI E) but a non-traded real-estate fund is a "
        "collective investment vehicle (CFI C). The primitive spans both; the desk "
        "must say which structure applies.",
    ),
    "DERIVATIVE": CFIAnchor(
        "O", "Options / Futures / Swaps", False,
        "Spans options (CFI O), futures (F) and swaps (S). The specific instrument "
        "type must be stated; market value is not a linear exposure for any of them.",
    ),
    "CASH": CFIAnchor(
        "D", "Debt instruments", False,
        "T-bills and money-market paper are short-dated debt (CFI D); a bank deposit "
        "is not itself a CFI-classified security. Approximate anchor.",
    ),
    "COMMODITY": CFIAnchor(
        "I", "Spot", False,
        "Physical commodity spot is CFI I; a commodity future is F and a metals ETF "
        "is C. A physical commodity is not a security, so the anchor is approximate.",
    ),
    "FX": CFIAnchor(
        "I", "Spot", False,
        "Spot FX is CFI I; an FX forward is J. The primitive does not distinguish, "
        "so the anchor is approximate.",
    ),
    "CRYPTO": CFIAnchor(
        "", "(not classified by ISO 10962)", False,
        "ISO 10962 does not cleanly classify digital tokens; the separate ISO 24165 "
        "Digital Token Identifier (DTI) standard covers them. Left unanchored rather "
        "than forced into a CFI category it does not belong to.",
    ),
}

# Statistical / algebraic primitives referenced by objectives and constraints.
STAT_PRIMITIVES = frozenset(
    {
        "MEAN_ARITH",  # sample mean of arithmetic returns
        "MEAN_LOG",  # sample mean of log returns
        "VAR_SAMPLE",  # sample variance, n-1 denominator
        "COV_SAMPLE",  # sample covariance matrix, n-1 denominator
        "VOL_SAMPLE",  # sqrt of VAR_SAMPLE, stated periodicity
        "VOL_EWMA",  # exponentially weighted, stated lambda
        "SHARPE_EXCESS",  # (mean - rf) / vol, same periodicity throughout
        "SORTINO",  # (mean - mar) / downside deviation
        "BETA_OLS",  # OLS slope vs stated benchmark
        "TRACKING_ERROR",  # stdev of active returns vs stated benchmark
        "VAR_QUANTILE",  # Value-at-Risk, stated confidence, historical or parametric
        "CVAR",  # conditional VaR / expected shortfall, stated confidence
        "MAX_DRAWDOWN",
        "HHI",  # Herfindahl concentration
        "TURNOVER_L1",  # L1 distance from prior weights
        "WEIGHT_SUM",
        "WEIGHT_BOX",
        "GROUP_EXPOSURE",
        "FACTOR_EXPOSURE",
    }
)


class PartialReason(Enum):
    """
    WHY a mapping is not exact.

    EXACT is reserved for mappings that are 100% right: the surface word denotes the
    primitive with nothing material lost. Everything else is PARTIAL -- but "partial"
    alone tells a reviewer nothing actionable, so each one names the *kind* of
    shortfall. That turns the review from one long undifferentiated list into a set of
    grouped decisions, where every group has the same shape of question.

    HYBRID              spans two natures at once (preferred stock: equity claim,
                        bond-like cashflow)
    WRAPPER             a container, not an exposure; the risk is in the look-through
                        (ETF, fund, MMF, "gold" that is really GLD)
    SUPERSET            one word covering several sub-types with different behaviour
                        ("capital stock" = common + preferred; "REIT" = equity /
                        mortgage / direct property)
    MISSING_ATTRIBUTE   right primitive, but a material attribute is dropped
                        (a t-bill's or CD's maturity and liquidity terms)
    NONLINEAR           a derivative payoff, so market value is not a linear exposure
                        and it breaks w'Sigma w without a delta adjustment
    AMBIGUOUS_PRIMITIVE the primitive itself is uncertain from the word alone
                        ("treasury" = treasury stock or Treasury security)
    CONVENTION_REQUIRED the primitive is right, but the mapping is not total until a
                        named convention is supplied ("sharpe" needs a risk-free rate
                        and a periodicity; "beta" needs a benchmark). These are the
                        statistical terms: correct, but incomplete on their own.
    """

    HYBRID = "hybrid"
    WRAPPER = "wrapper"
    SUPERSET = "superset"
    MISSING_ATTRIBUTE = "missing_attribute"
    NONLINEAR = "nonlinear"
    AMBIGUOUS_PRIMITIVE = "ambiguous_primitive"
    CONVENTION_REQUIRED = "convention_required"


class Domain(Enum):
    """
    The document world a word is being read in.

    The same word denotes different objects in different documents, and the document
    itself usually says which. "Treasury" in a book of holdings is a Treasury
    security; "treasury" on an issuer's own balance sheet is treasury STOCK --
    repurchased shares, a contra-equity account. Those are not two readings of one
    concept, they are two different instruments, and no amount of staring at the
    string resolves it.

    Naming the domain is what turns that from a guess into a deduction.
    """

    PORTFOLIO_HOLDINGS = "portfolio_holdings"   # a book of positions HELD
    REGULATORY_13F = "regulatory_13f"           # an SEC 13(f) information table
    CORPORATE_ACCOUNTS = "corporate_accounts"   # an issuer's own balance sheet
    UNKNOWN = "unknown"


class EvidenceStrength(Enum):
    """
    How strongly a piece of context supports a reading.

    DECISIVE    the fact ENTAILS the meaning. A 13F line reported as a principal
                amount is debt, because only a debt instrument has a principal. A
                book of holdings cannot contain treasury stock, because treasury
                stock exists only on the issuer's own balance sheet. These earn
                EXACT: they are deductions, not guesses.
    INDICATIVE  the fact strongly SUGGESTS the meaning without entailing it. A
                sector column reading "Fixed Income" is good evidence and is not
                proof -- sector labels are desk conventions and are sometimes wrong.
                These pin the meaning but stay PARTIAL.

    Collapsing the two would be the whole mistake: it would let circumstantial
    evidence into the deterministic path under the same flag as a deduction.
    """

    DECISIVE = "decisive"
    INDICATIVE = "indicative"


@dataclass(frozen=True)
class ResolutionContext:
    """Facts already present in the source document. Nothing here is inferred."""

    domain: Domain = Domain.UNKNOWN
    sector: str = ""
    amount_type: str = ""  # 13F sshPrnamtType: "SH" (shares) or "PRN" (principal)
    symbol: str = ""

    def is_empty(self) -> bool:
        """True when no context is available -- resolution must then be a no-op."""
        return (
            self.domain == Domain.UNKNOWN
            and not self.sector
            and not self.amount_type
        )


# -- guards ------------------------------------------------------------------
#
# Named module-level predicates rather than lambdas: a guard is part of the trusted
# base, so it must be nameable in the fingerprint and readable in a review.


def _g_book_of_holdings(ctx: ResolutionContext) -> bool:
    return ctx.domain in (Domain.PORTFOLIO_HOLDINGS, Domain.REGULATORY_13F)


def _g_corporate_accounts(ctx: ResolutionContext) -> bool:
    return ctx.domain == Domain.CORPORATE_ACCOUNTS


def _g_principal_amount(ctx: ResolutionContext) -> bool:
    return ctx.amount_type.strip().upper() == "PRN"


def _g_share_denominated(ctx: ResolutionContext) -> bool:
    return ctx.amount_type.strip().upper() == "SH"


def _g_sector_fixed_income(ctx: ResolutionContext) -> bool:
    s = ctx.sector.strip().lower()
    return any(k in s for k in ("fixed income", "bond", "credit", "rates", "treasur"))


@dataclass(frozen=True)
class Sense:
    """One candidate meaning of a word, with the context that licenses it."""

    primitive: str
    strength: EvidenceStrength
    guard: Callable[[ResolutionContext], bool]
    why: str

    @property
    def guard_name(self) -> str:
        return getattr(self.guard, "__name__", "<anonymous>")


@dataclass(frozen=True)
class Resolution:
    """
    The outcome of reading a word in context.

    `evidence` is the list of facts that fired, so a certificate can show WHY a
    word resolved the way it did rather than asserting it.
    """

    primitive: str
    confidence: MappingConfidence
    evidence: tuple[str, ...] = ()
    conflict: bool = False
    reason: Optional[PartialReason] = None
    notes: str = ""

    def is_exact(self) -> bool:
        return self.confidence == MappingConfidence.EXACT


@dataclass(frozen=True)
class VocabEntry:
    """
    One row of Phi.

    `surface` is the word or phrase as written in the wild. `primitive` is what it
    denotes. `confidence` gates admission. `requires` names conventions that must
    be present in the blueprint for this mapping to be total. `reason` is mandatory
    for a PARTIAL entry and names the category of what the mapping loses.
    """

    surface: str
    primitive: str
    confidence: MappingConfidence
    requires: tuple[str, ...] = ()
    notes: str = ""
    params: dict[str, object] = field(default_factory=dict)
    reason: Optional[PartialReason] = None

    def is_exact(self) -> bool:
        return self.confidence == MappingConfidence.EXACT


@dataclass(frozen=True)
class HazardRule:
    """A word whose naive reading is wrong -- a known semantic trap."""

    code: str
    pattern: str
    message: str
    blocking: bool = True


class PhiFin:
    """
    The finance-vocabulary mapping function.

    Lookup is case-insensitive and punctuation-insensitive, but it is NOT fuzzy.
    Fuzzy matching lives in fin/agent.py as a *proposal* mechanism whose output
    must be confirmed before it enters this table. Keeping the table crisp is what
    lets the certificate mean something.
    """

    # -- asset class vocabulary --------------------------------------------

    ASSET_MAP: dict[str, VocabEntry] = {
        # equity
        "equity": VocabEntry("equity", "EQUITY", MappingConfidence.EXACT),
        "equities": VocabEntry("equities", "EQUITY", MappingConfidence.EXACT),
        "stock": VocabEntry("stock", "EQUITY", MappingConfidence.EXACT),
        "stocks": VocabEntry("stocks", "EQUITY", MappingConfidence.EXACT),
        "common stock": VocabEntry("common stock", "EQUITY", MappingConfidence.EXACT),
        "ordinary shares": VocabEntry("ordinary shares", "EQUITY", MappingConfidence.EXACT),
        "eq": VocabEntry("eq", "EQUITY", MappingConfidence.EXACT),
        "adr": VocabEntry("adr", "EQUITY", MappingConfidence.EXACT, notes="depositary receipt"),
        # preferred stock is a genuine hybrid; refuse to collapse it silently
        "preferred stock": VocabEntry(
            "preferred stock",
            "EQUITY",
            MappingConfidence.PARTIAL,
            reason=PartialReason.HYBRID,
            notes="hybrid: equity claim with bond-like cashflow; class assignment affects "
            "exposure constraints and is desk-dependent",
        ),
        # fixed income
        "bond": VocabEntry("bond", "BOND", MappingConfidence.EXACT),
        "bonds": VocabEntry("bonds", "BOND", MappingConfidence.EXACT),
        "fixed income": VocabEntry("fixed income", "BOND", MappingConfidence.EXACT),
        "fi": VocabEntry("fi", "BOND", MappingConfidence.EXACT),
        # "treasury" unqualified is a genuine primitive fork: a Treasury security (debt)
        # or TREASURY STOCK -- repurchased shares, a contra-equity account. Also
        # inconsistent with t-bill -> CASH, since the word carries no maturity.
        "treasury": VocabEntry(
            "treasury", "BOND", MappingConfidence.PARTIAL,
            reason=PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="Treasury security (debt) vs treasury stock (contra-equity); the word "
                  "alone does not decide, and it carries no maturity",
        ),
        "corporate bond": VocabEntry("corporate bond", "BOND", MappingConfidence.EXACT),
        "muni": VocabEntry("muni", "BOND", MappingConfidence.EXACT),
        # bare "note" spans structured / promissory / convertible notes
        "note": VocabEntry(
            "note", "BOND", MappingConfidence.PARTIAL,
            reason=PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="structured, promissory and convertible notes behave very differently; "
                  "a convertible is part equity",
        ),
        # cash and equivalents
        "cash": VocabEntry("cash", "CASH", MappingConfidence.EXACT),
        "money market": VocabEntry("money market", "CASH", MappingConfidence.EXACT),
        # An MMF is a registered fund (CFI C) priced and used as cash. CASH is the right
        # primitive; the WRAPPER is what is lost -- institutional prime MMFs have a
        # floating NAV and mandatory liquidity fees, and can break the buck.
        "mmf": VocabEntry(
            "mmf", "CASH", MappingConfidence.PARTIAL, reason=PartialReason.WRAPPER,
            notes="a fund wrapper (CFI C) used as cash; prime MMFs float and can gate",
        ),
        # Right primitive, maturity dropped: a 52-week bill fails the IAS 7 three-month
        # cash-equivalent test and carries real mark-to-market risk.
        "t-bill": VocabEntry(
            "t-bill", "CASH", MappingConfidence.PARTIAL,
            reason=PartialReason.MISSING_ATTRIBUTE,
            notes="maturity is dropped; beyond ~3 months it is not a cash equivalent (IAS 7)",
        ),
        "bill": VocabEntry(
            "bill", "CASH", MappingConfidence.PARTIAL,
            reason=PartialReason.MISSING_ATTRIBUTE,
            notes="unqualified 'bill' carries neither issuer nor maturity",
        ),
        # funds
        "etf": VocabEntry(
            "etf",
            "FUND",
            MappingConfidence.PARTIAL,
            reason=PartialReason.WRAPPER,
            notes="wrapper, not an exposure; look-through to holdings changes every "
            "group-exposure constraint",
        ),
        "mutual fund": VocabEntry("mutual fund", "FUND", MappingConfidence.PARTIAL,
                                  reason=PartialReason.WRAPPER),
        "fund": VocabEntry("fund", "FUND", MappingConfidence.PARTIAL,
                           reason=PartialReason.WRAPPER),
        "closed-end fund": VocabEntry(
            "closed-end fund", "FUND", MappingConfidence.PARTIAL,
            reason=PartialReason.WRAPPER,
            notes="trades at a premium or discount to NAV, so it behaves like listed equity",
        ),
        "index fund": VocabEntry("index fund", "FUND", MappingConfidence.PARTIAL,
                                 reason=PartialReason.WRAPPER),
        # breadth: real vendor strings that map cleanly to a CFI category. Terms that
        # are genuinely desk-specific (e.g. "Sr Secured Nts", "Level 3 Private
        # Placement") are deliberately NOT added -- they have no clean standard home,
        # so the pipeline should keep refusing them until a desk defines them.
        "common shares": VocabEntry("common shares", "EQUITY", MappingConfidence.EXACT),
        "class a common": VocabEntry("class a common", "EQUITY", MappingConfidence.EXACT),
        "class b common": VocabEntry("class b common", "EQUITY", MappingConfidence.EXACT),
        # "COM" is the universal titleOfClass abbreviation for common stock in SEC 13F
        # filings -- found missing by running the harvest over a real filing.
        "com": VocabEntry("com", "EQUITY", MappingConfidence.EXACT),
        # Equity share-class titleOfClass strings surfaced by a LIVE Berkshire Q1-2026
        # 13F-HR (EDGAR acc 0001193125-26-226661). All are unambiguous common/capital
        # stock share classes -> ISO 10962 category E (equities). Standard-justified,
        # not guessed; genuinely desk-specific strings are still refused above.
        # "capital stock" is a SUPERSET: the charter term covers common AND preferred,
        # which have different risk behaviour. Right primitive, lost sub-type.
        "cap stk cl a": VocabEntry(
            "cap stk cl a", "EQUITY", MappingConfidence.PARTIAL,
            reason=PartialReason.SUPERSET,
            notes="'capital stock' covers common and preferred; the class alone does not say which",
        ),
        "cap stk cl c": VocabEntry(
            "cap stk cl c", "EQUITY", MappingConfidence.PARTIAL,
            reason=PartialReason.SUPERSET,
            notes="'capital stock' covers common and preferred; the class alone does not say which",
        ),
        # A bare share-class letter carries no security-type token at all. It is equity
        # *in a 13F titleOfClass field*, but in the wild "Class A" is also a mutual-fund
        # load class, an LP unit, or the senior debt tranche of a securitisation. Context
        # gating (phi(surface | ctx) and sshPrnamtType == SH) is the real fix -- deferred.
        "cl a": VocabEntry(
            "cl a", "EQUITY", MappingConfidence.PARTIAL,
            reason=PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="equity only in a 13F titleOfClass context; elsewhere a fund load class, "
                  "an LP unit, or a securitisation's Class A notes (debt)",
        ),
        "cl b": VocabEntry(
            "cl b", "EQUITY", MappingConfidence.PARTIAL,
            reason=PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="equity only in a 13F titleOfClass context; elsewhere a fund load class "
                  "or a securitisation tranche",
        ),
        # These carry the "com"/"com shs" token, so the primitive is unambiguous.
        "com new": VocabEntry("com new", "EQUITY", MappingConfidence.EXACT),
        "com ser a": VocabEntry("com ser a", "EQUITY", MappingConfidence.EXACT),
        "com shs ser c": VocabEntry("com shs ser c", "EQUITY", MappingConfidence.EXACT),
        "us treasury note": VocabEntry("us treasury note", "BOND", MappingConfidence.EXACT),
        "us treasury bond": VocabEntry("us treasury bond", "BOND", MappingConfidence.EXACT),
        "t-note": VocabEntry("t-note", "BOND", MappingConfidence.EXACT),
        "t-bond": VocabEntry("t-bond", "BOND", MappingConfidence.EXACT),
        "government bond": VocabEntry("government bond", "BOND", MappingConfidence.EXACT),
        "certificate of deposit": VocabEntry(
            "certificate of deposit", "CASH", MappingConfidence.PARTIAL,
            reason=PartialReason.MISSING_ATTRIBUTE,
            notes="term and early-withdrawal penalty are dropped; a 5-year CD is not cash",
        ),
        "cd": VocabEntry(
            "cd", "CASH", MappingConfidence.PARTIAL,
            reason=PartialReason.MISSING_ATTRIBUTE,
            notes="term and early-withdrawal penalty are dropped",
        ),
        "money market fund": VocabEntry(
            "money market fund", "CASH", MappingConfidence.PARTIAL,
            reason=PartialReason.WRAPPER,
            notes="a MMF is a fund wrapper (CFI C) but is priced and used as cash; "
            "treated as CASH for exposure purposes. Prime MMFs float and can gate.",
        ),
        # other
        "commodity": VocabEntry("commodity", "COMMODITY", MappingConfidence.EXACT),
        # In a holdings file "gold" is almost never spot bullion: it is GLD/IAU (a trust
        # -> FUND), GC futures (-> DERIVATIVE), or miners (-> EQUITY).
        "gold": VocabEntry(
            "gold", "COMMODITY", MappingConfidence.PARTIAL, reason=PartialReason.WRAPPER,
            notes="usually held as a trust (GLD/IAU), a future, or miners rather than bullion",
        ),
        # SUPERSET: listed equity REITs are common stock (daily-liquid, beta ~1), mortgage
        # REITs are levered fixed income, direct property is illiquid and appraisal-smoothed.
        # This also resolves the contradiction with the CFI anchor, already marked approx.
        "reit": VocabEntry(
            "reit", "REAL_ESTATE", MappingConfidence.PARTIAL, reason=PartialReason.SUPERSET,
            notes="equity REIT (common stock) vs mortgage REIT (levered fixed income) vs "
                  "direct property; different liquidity, beta and smoothing",
        ),
        "real estate": VocabEntry("real estate", "REAL_ESTATE", MappingConfidence.EXACT),
        "real estate investment trust": VocabEntry(
            "real estate investment trust", "REAL_ESTATE", MappingConfidence.PARTIAL,
            reason=PartialReason.SUPERSET,
            notes="equity vs mortgage REIT behave nothing alike",
        ),
        "fx": VocabEntry("fx", "FX", MappingConfidence.EXACT),
        "currency": VocabEntry(
            "currency", "FX", MappingConfidence.PARTIAL,
            reason=PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="spot balance, forward, or currency ETF -- and loosely used for crypto",
        ),
        "crypto": VocabEntry("crypto", "CRYPTO", MappingConfidence.EXACT),
        "option": VocabEntry(
            "option",
            "DERIVATIVE",
            MappingConfidence.PARTIAL,
            reason=PartialReason.NONLINEAR,
            notes="nonlinear payoff; market value is not a linear exposure and breaks "
            "the w'Sigma w risk model without delta adjustment",
        ),
        # 13F reports options with an explicit put/call flag; the harvest normalizes
        # those to "call option" / "put option". Found needed via a real filing.
        "call option": VocabEntry(
            "call option", "DERIVATIVE", MappingConfidence.PARTIAL,
            reason=PartialReason.NONLINEAR,
            notes="nonlinear payoff; not a linear exposure without delta adjustment. In a "
                  "13F the reported value/shares describe the UNDERLYING, not the option.",
        ),
        "put option": VocabEntry(
            "put option", "DERIVATIVE", MappingConfidence.PARTIAL,
            reason=PartialReason.NONLINEAR,
            notes="nonlinear payoff; not a linear exposure without delta adjustment. In a "
                  "13F the reported value/shares describe the UNDERLYING, not the option.",
        ),
        "future": VocabEntry(
            "future",
            "DERIVATIVE",
            MappingConfidence.PARTIAL,
            reason=PartialReason.NONLINEAR,
            notes="delta-one but the exposure is NOTIONAL, not market value (~0 at "
                  "inception); margin is not the exposure",
        ),
        "swap": VocabEntry(
            "swap", "DERIVATIVE", MappingConfidence.PARTIAL,
            reason=PartialReason.NONLINEAR,
            notes="exposure is notional, not market value; CFI category S, not O",
        ),
    }

    # -- risk / return statistic vocabulary --------------------------------
    #
    # Note the pattern: every genuinely overloaded word appears BOTH as an
    # ambiguous bare form (UNKNOWN, blocks admission) and as qualified forms
    # (EXACT). This is the mechanism by which the system refuses to guess.

    STAT_MAP: dict[str, VocabEntry] = {
        # --- return ---
        "return": VocabEntry(
            "return",
            "",
            MappingConfidence.UNKNOWN,
            notes="AMBIGUOUS: arithmetic vs log. They differ at second order and are "
            "additive along different axes. Qualify it.",
        ),
        "arithmetic return": VocabEntry(
            "arithmetic return", "MEAN_ARITH", MappingConfidence.EXACT, requires=("periodicity",)
        ),
        "simple return": VocabEntry(
            "simple return", "MEAN_ARITH", MappingConfidence.EXACT, requires=("periodicity",)
        ),
        "log return": VocabEntry(
            "log return", "MEAN_LOG", MappingConfidence.EXACT, requires=("periodicity",)
        ),
        "continuously compounded return": VocabEntry(
            "continuously compounded return",
            "MEAN_LOG",
            MappingConfidence.EXACT,
            requires=("periodicity",),
        ),
        "expected return": VocabEntry(
            "expected return",
            "MEAN_ARITH",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("periodicity", "return_convention"),
            notes="convention inherited from the risk model; PARTIAL until stated",
        ),
        # --- volatility ---
        "volatility": VocabEntry(
            "volatility",
            "",
            MappingConfidence.UNKNOWN,
            notes="AMBIGUOUS: sample vs EWMA vs implied; annualized or not.",
        ),
        "vol": VocabEntry("vol", "", MappingConfidence.UNKNOWN, notes="AMBIGUOUS, see volatility"),
        "realized volatility": VocabEntry(
            "realized volatility",
            "VOL_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "sample volatility": VocabEntry(
            "sample volatility",
            "VOL_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "standard deviation": VocabEntry(
            "standard deviation",
            "VOL_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "stdev": VocabEntry(
            "stdev",
            "VOL_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "ewma volatility": VocabEntry(
            "ewma volatility",
            "VOL_EWMA",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention", "lambda"),
        ),
        "implied volatility": VocabEntry(
            "implied volatility",
            "",
            MappingConfidence.UNKNOWN,
            notes="forward-looking, model-dependent (which model? which surface point?); "
            "not an estimator over the return sample and not composable with Sigma",
        ),
        # --- second moment ---
        "variance": VocabEntry(
            "variance",
            "VAR_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "covariance": VocabEntry(
            "covariance",
            "COV_SAMPLE",
            MappingConfidence.EXACT,
            requires=("periodicity", "return_convention"),
        ),
        "risk": VocabEntry(
            "risk",
            "",
            MappingConfidence.UNKNOWN,
            notes="AMBIGUOUS: variance, vol, VaR, CVaR, drawdown, tracking error. "
            "The single most dangerous unqualified word in the domain.",
        ),
        # --- risk-adjusted ---
        "sharpe": VocabEntry(
            "sharpe",
            "SHARPE_EXCESS",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("risk_free_rate", "periodicity"),
            notes="excess-return form assumed; rf must be stated at the SAME periodicity "
            "as the returns or the ratio is silently wrong",
        ),
        "sharpe ratio": VocabEntry(
            "sharpe ratio",
            "SHARPE_EXCESS",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("risk_free_rate", "periodicity"),
        ),
        "risk-adjusted return": VocabEntry(
            "risk-adjusted return",
            "",
            MappingConfidence.UNKNOWN,
            notes="AMBIGUOUS: Sharpe, Sortino, Treynor, information ratio, or a utility "
            "function with an unstated risk-aversion parameter",
        ),
        "sortino": VocabEntry(
            "sortino",
            "SORTINO",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("mar", "periodicity"),
            notes="minimum acceptable return must be stated; 0 and rf are both common",
        ),
        # --- benchmark-relative ---
        "beta": VocabEntry(
            "beta",
            "BETA_OLS",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("benchmark", "periodicity"),
            notes="undefined without a named benchmark",
        ),
        "tracking error": VocabEntry(
            "tracking error",
            "TRACKING_ERROR",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("benchmark", "periodicity"),
        ),
        "active risk": VocabEntry(
            "active risk",
            "TRACKING_ERROR",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("benchmark", "periodicity"),
        ),
        # --- tail risk ---
        "var": VocabEntry(
            "var",
            "",
            MappingConfidence.UNKNOWN,
            notes="AMBIGUOUS ABBREVIATION: Value-at-Risk or variance. Two different "
            "objects, one acronym, routinely confused in written mandates.",
        ),
        "value at risk": VocabEntry(
            "value at risk",
            "VAR_QUANTILE",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("confidence_level", "horizon", "estimation_method"),
        ),
        "cvar": VocabEntry(
            "cvar",
            "CVAR",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("confidence_level", "horizon"),
        ),
        "expected shortfall": VocabEntry(
            "expected shortfall",
            "CVAR",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("confidence_level", "horizon"),
        ),
        "max drawdown": VocabEntry(
            "max drawdown", "MAX_DRAWDOWN", MappingConfidence.EXACT, requires=("periodicity",)
        ),
        # --- structure ---
        "concentration": VocabEntry("concentration", "HHI", MappingConfidence.EXACT),
        "turnover": VocabEntry(
            "turnover",
            "TURNOVER_L1",
            MappingConfidence.PARTIAL,
            reason=PartialReason.CONVENTION_REQUIRED,
            requires=("prior_weights",),
            notes="one-way vs two-way convention differs by a factor of 2",
        ),
    }

    # -- mandate function words --------------------------------------------
    #
    # English grammar that carries no policy content once intent rules have fired.
    # Lives here -- beside ASSET_MAP / STAT_MAP -- so it is fingerprinted, auditable,
    # and sign-off-visible rather than buried in fin.extractors as a private regex.
    #
    # A word is admissible only if no φ intent rule or ambiguous term depends on it
    # as policy vocabulary. Residue that reduces to nothing but these words is
    # either silent (CONNECTIVES only -- "and" between two parsed clauses) or
    # FH-GRAMMAR (copulas/modals/framing -- "The portfolio must be"). Residue with
    # any other token is FH-UNPARSED.

    FUNCTION_WORDS: frozenset[str] = frozenset(
        {
            # copulas / auxiliaries
            "am", "are", "be", "been", "being", "is", "was", "were",
            # modals
            "can", "could", "may", "might", "must", "shall", "should", "will", "would",
            # auxiliaries
            "do", "does", "did", "have", "has", "had",
            # pronouns / determiners
            "all", "any", "each", "it", "its", "our", "that", "these", "this", "those",
            "us", "we",
            # politeness
            "kindly", "please",
            # prepositions (policy-free in mandate residue)
            "as", "at", "by", "for", "from", "in", "of", "on", "to", "with",
            # connectives / articles / portfolio framing
            "a", "an", "and", "also", "book", "portfolio", "then", "the",
        }
    )

    # Clause glue that is not an auditable fact. "Long only and fully invested"
    # leaves "and" after both intents fire; recording that is noise, not signal.
    # Must be a subset of FUNCTION_WORDS (enforced in tests).
    CONNECTIVES: frozenset[str] = frozenset({"a", "an", "and", "also", "the", "then"})

    # -- declared-intent vocabulary ----------------------------------------
    #
    # Phrases that resolve to whole objectives or constraints. Regex-anchored so
    # that "no shorts" and "long only" reach the same primitive.

    INTENT_RULES: list[tuple[str, str, str, MappingConfidence, dict[str, object]]] = [
        # (regex, kind, primitive, confidence, params)
        (r"\blong[\s-]?only\b|\bno\s+short", "constraint", "WEIGHT_BOX", MappingConfidence.EXACT,
         {"lower": 0.0}),
        (r"\bfully\s+invested\b|\bweights?\s+sum\s+to\s+(?:one|1)\b|\bbudget\b",
         "constraint", "WEIGHT_SUM", MappingConfidence.EXACT, {"total": 1.0}),
        (r"\bmarket[\s-]?neutral\b", "constraint", "WEIGHT_SUM", MappingConfidence.EXACT,
         {"total": 0.0}),
        (r"\bmax(?:imum)?\s+(?:position|weight|holding)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*%",
         "constraint", "WEIGHT_BOX", MappingConfidence.EXACT, {"upper_pct_group": 1}),
        (r"\bmin(?:imi[sz]e)\s+(?:the\s+)?(?:portfolio\s+)?variance\b",
         "objective", "VAR_SAMPLE", MappingConfidence.EXACT, {"sense": "minimize"}),
        (r"\bmin(?:imum)?[\s-]?variance\b", "objective", "VAR_SAMPLE", MappingConfidence.EXACT,
         {"sense": "minimize"}),
        (r"\bmax(?:imi[sz]e)\s+(?:the\s+)?sharpe\b", "objective", "SHARPE_EXCESS",
         MappingConfidence.PARTIAL, {"sense": "maximize"}),
        (r"\bmean[\s-]?variance\b", "objective", "MEAN_VARIANCE_UTILITY", MappingConfidence.PARTIAL,
         {"sense": "maximize"}),
        (r"\bmin(?:imi[sz]e)\s+(?:the\s+)?tracking\s+error\b", "objective", "TRACKING_ERROR",
         MappingConfidence.PARTIAL, {"sense": "minimize"}),
        (r"\bmin(?:imi[sz]e)\s+(?:the\s+)?cvar\b|\bmin(?:imi[sz]e)\s+expected\s+shortfall\b",
         "objective", "CVAR", MappingConfidence.PARTIAL, {"sense": "minimize"}),
        (r"\bdiversif\w*\b", "constraint", "HHI", MappingConfidence.PARTIAL, {}),
        (r"\bkeep\s+(\w+)\s+(?:under|below)\s+(\d+(?:\.\d+)?)\s*%",
         "constraint", "GROUP_EXPOSURE", MappingConfidence.EXACT,
         {"group_group": 1, "upper_pct_group": 2}),
        (r"\b(?:cap|limit)\s+(\w+)\s+(?:at|to)\s+(\d+(?:\.\d+)?)\s*%",
         "constraint", "GROUP_EXPOSURE", MappingConfidence.EXACT,
         {"group_group": 1, "upper_pct_group": 2}),
        (r"\bat\s+least\s+(\d+(?:\.\d+)?)\s*%\s+in\s+(\w+)",
         "constraint", "GROUP_EXPOSURE", MappingConfidence.EXACT,
         {"lower_pct_group": 1, "group_group": 2}),
        (r"\bturnover\s+(?:under|below|at most)\s+(\d+(?:\.\d+)?)\s*%",
         "constraint", "TURNOVER_L1", MappingConfidence.PARTIAL, {"upper_pct_group": 1}),
    ]

    # -- hazards ------------------------------------------------------------

    HAZARDS: list[HazardRule] = [
        HazardRule(
            "FH-RETCONV",
            r"",
            "Risk model present but return_convention is UNKNOWN. Arithmetic and log "
            "returns produce different covariance matrices; every downstream program "
            "would be well-formed and wrong. This is the direct analog of the "
            "canonical silent-convention defect: two valid-looking definitions, "
            "different answers.",
        ),
        HazardRule(
            "FH-PERIOD",
            r"",
            "Risk model present but periodicity is UNKNOWN. Annualization is then a "
            "partial function and any objective mixing a rate with a variance is "
            "dimensionally unsound.",
        ),
        HazardRule(
            "FH-AMBIG",
            r"",
            "Declared intent maps to an ambiguous surface word. Refusing rather than "
            "guessing.",
        ),
        HazardRule(
            "FH-DERIV",
            r"",
            "Derivative position present. Market value is not a linear exposure; the "
            "quadratic risk form w'Sigma w does not apply without delta adjustment.",
            blocking=False,
        ),
        HazardRule(
            "FH-FXBASE",
            r"",
            "Multiple currencies present without complete fx_rate_to_base. Weights would "
            "sum across incommensurable units.",
        ),
        HazardRule(
            "FH-SMALLN",
            r"",
            "Covariance estimated from fewer observations than assets (n < p). The sample "
            "covariance matrix is singular; minimum-variance solutions are unstable and "
            "the program is effectively unidentified.",
            blocking=False,
        ),
    ]

    # -- lookup -------------------------------------------------------------

    @staticmethod
    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9\s-]", "", s.strip().lower())

    @classmethod
    def is_function_word(cls, word: str) -> bool:
        """True when *word* is English grammar, not mandate policy vocabulary."""
        return cls._norm(word) in cls.FUNCTION_WORDS

    @classmethod
    def strip_function_words(cls, text: str) -> str:
        """Return mandate *content* words after removing function words."""
        words = re.findall(r"[a-z][a-z'-]*|\d[\d.,]*%?", text.lower())
        content = [w for w in words if not cls.is_function_word(w)]
        return " ".join(content)

    @classmethod
    def strip_connectives(cls, text: str) -> str:
        """Return tokens after removing clause-glue connectives only."""
        words = re.findall(r"[a-z][a-z'-]*|\d[\d.,]*%?", text.lower())
        return " ".join(w for w in words if cls._norm(w) not in cls.CONNECTIVES)

    @classmethod
    def function_words_sorted(cls) -> tuple[str, ...]:
        """Stable listing for audit output."""
        return tuple(sorted(cls.FUNCTION_WORDS))

    # -- context-dependent senses ------------------------------------------
    #
    # A handful of words are ambiguous in the table and UNambiguous in a document.
    # Each sense names the reading and the context that licenses it. This is
    # overload resolution, not guessing: the answer is deduced from facts the
    # source document already states, and the facts that fired are recorded.
    #
    # Deliberately small. A sense is only worth adding when real evidence decides
    # it; inventing weak guards to raise coverage would defeat the purpose.

    SENSES: dict[str, tuple[Sense, ...]] = {
        "treasury": (
            Sense(
                "BOND", EvidenceStrength.DECISIVE, _g_book_of_holdings,
                "a book of holdings cannot contain treasury stock: repurchased shares "
                "are a contra-equity line on the ISSUER's own balance sheet, never a "
                "position held in a portfolio",
            ),
            Sense(
                "EQUITY", EvidenceStrength.DECISIVE, _g_corporate_accounts,
                "on an issuer's own accounts 'treasury' is treasury STOCK -- "
                "repurchased shares held in treasury, a contra-equity account",
            ),
            Sense(
                "BOND", EvidenceStrength.INDICATIVE, _g_sector_fixed_income,
                "the sector column places this line in fixed income",
            ),
        ),
        "note": (
            Sense(
                "BOND", EvidenceStrength.DECISIVE, _g_principal_amount,
                "reported as a PRINCIPAL amount, which only a debt instrument carries",
            ),
            Sense(
                "BOND", EvidenceStrength.INDICATIVE, _g_sector_fixed_income,
                "the sector column places this line in fixed income",
            ),
        ),
        # A bare class letter says nothing. The AMOUNT TYPE does: a 13F line reported
        # in shares is share-denominated, which a debt tranche never is.
        "cl a": (
            Sense(
                "EQUITY", EvidenceStrength.DECISIVE, _g_share_denominated,
                "reported in SHARES (sshPrnamtType=SH), so the line is share-"
                "denominated equity -- evidence the class letter alone cannot give",
            ),
        ),
        "cl b": (
            Sense(
                "EQUITY", EvidenceStrength.DECISIVE, _g_share_denominated,
                "reported in SHARES (sshPrnamtType=SH), so the line is share-"
                "denominated equity -- evidence the class letter alone cannot give",
            ),
        ),
    }

    @classmethod
    def asset(cls, surface: str) -> Optional[VocabEntry]:
        return cls.ASSET_MAP.get(cls._norm(surface))

    @classmethod
    def resolve(
        cls, surface: str, ctx: Optional[ResolutionContext] = None
    ) -> Optional[Resolution]:
        """
        Read a word IN CONTEXT.

        Three-valued and deterministic:
          * exactly one reading is licensed  -> resolve, recording the evidence.
            DECISIVE evidence earns EXACT (it is a deduction); INDICATIVE evidence
            pins the meaning but stays PARTIAL (it is only strong circumstantial
            support).
          * no reading is licensed           -> fall back to the plain table entry,
            i.e. exactly today's behaviour.
          * two readings conflict            -> REFUSE to pick. A coin flip here is
            precisely the failure this system exists to prevent.

        With no context the result is identical to `asset()`, so context can only
        ever ADD information -- it can never silently change an existing answer.
        """
        base = cls.asset(surface)
        senses = cls.SENSES.get(cls._norm(surface))
        if senses is None or ctx is None or ctx.is_empty():
            if base is None:
                return None
            return Resolution(
                base.primitive, base.confidence, reason=base.reason, notes=base.notes
            )

        fired = [s for s in senses if s.guard(ctx)]
        if not fired:
            if base is None:
                return None
            return Resolution(
                base.primitive, base.confidence, reason=base.reason, notes=base.notes
            )

        primitives = {s.primitive for s in fired}
        if len(primitives) > 1:
            # The document supports two different instruments at once. That is a
            # real finding about the data, not a tie to break.
            return Resolution(
                base.primitive if base else "",
                MappingConfidence.PARTIAL,
                evidence=tuple(s.why for s in fired),
                conflict=True,
                reason=PartialReason.AMBIGUOUS_PRIMITIVE,
                notes=(
                    f"conflicting context: {sorted(primitives)} are each licensed by "
                    f"evidence in this document; refusing to choose"
                ),
            )

        primitive = primitives.pop()
        decisive = [s for s in fired if s.strength == EvidenceStrength.DECISIVE]
        if decisive:
            return Resolution(
                primitive,
                MappingConfidence.EXACT,
                evidence=tuple(s.why for s in decisive),
                notes="resolved in context by decisive evidence",
            )
        return Resolution(
            primitive,
            MappingConfidence.PARTIAL,
            evidence=tuple(s.why for s in fired),
            reason=base.reason if base else PartialReason.AMBIGUOUS_PRIMITIVE,
            notes="context supports this reading but does not entail it",
        )

    @classmethod
    def stat(cls, surface: str) -> Optional[VocabEntry]:
        return cls.STAT_MAP.get(cls._norm(surface))

    @classmethod
    def lookup(cls, surface: str) -> Optional[VocabEntry]:
        return cls.asset(surface) or cls.stat(surface)

    @classmethod
    def is_ambiguous(cls, surface: str) -> bool:
        e = cls.lookup(surface)
        return e is not None and e.confidence == MappingConfidence.UNKNOWN

    @classmethod
    def parse_intent(cls, phrase: str) -> list[tuple[str, str, MappingConfidence, dict[str, object]]]:
        """
        Resolve a free-text mandate sentence into (kind, primitive, confidence, params).

        Returns every rule that fires -- one sentence can declare several things
        ("long only, fully invested, tech under 30%"). Returns empty if nothing
        matches, which the checker treats as unmapped rather than as absence.
        """
        return [
            (kind, primitive, conf, params)
            for kind, primitive, conf, params, _, _ in cls.parse_intent_matches(phrase)
        ]

    @classmethod
    def parse_intent_matches(
        cls, phrase: str
    ) -> list[tuple[str, str, MappingConfidence, dict[str, object], int, int]]:
        """Resolve every rule occurrence and retain its source span.

        The spans let the extractor reject policy text not covered by a rule.
        Returning only the first ``re.search`` match previously meant a sentence
        such as ``Keep Technology under 30%; keep Energy under 20%`` encoded one
        constraint while the other silently disappeared.
        """
        text = phrase.lower()
        out: list[tuple[str, str, MappingConfidence, dict[str, object], int, int]] = []
        for pattern, kind, primitive, conf, spec in cls.INTENT_RULES:
            for m in re.finditer(pattern, text):
                params: dict[str, object] = {}
                for key, val in spec.items():
                    if key.endswith("_group") and isinstance(val, int):
                        target = key[: -len("_group")]
                        try:
                            raw = m.group(val)
                        except (IndexError, re.error):  # pragma: no cover
                            continue
                        if raw is None:
                            continue
                        if target.endswith("_pct"):
                            params[target[: -len("_pct")]] = float(raw) / 100.0
                        else:
                            params[target] = raw
                    else:
                        params[key] = val
                out.append((kind, primitive, conf, params, m.start(), m.end()))
        return out

    # -- CFI anchoring ------------------------------------------------------

    @classmethod
    def cfi_for(cls, primitive: str) -> Optional[CFIAnchor]:
        """The ISO 10962 CFI anchor for an asset primitive, or None."""
        return CFI_ANCHOR.get(primitive)

    @classmethod
    def cfi_coverage(cls) -> dict[str, object]:
        """
        How much of the asset vocabulary is anchored to a citable ISO 10962 category.

        This is a weaker validation than a desk sign-off, and the report says so:
        `clean` counts primitives that sit in exactly one CFI category; `approx`
        counts those that span several or that the standard does not classify.
        """
        anchored = [
            CFI_ANCHOR[e.primitive]
            for e in cls.ASSET_MAP.values()
            if e.primitive in CFI_ANCHOR
        ]
        n = len(cls.ASSET_MAP)
        return {
            "asset_terms": n,
            "anchored": len(anchored),
            "clean": sum(1 for a in anchored if a.clean),
            "approx": sum(1 for a in anchored if not a.clean and a.letter),
            "unanchored": sum(1 for a in anchored if not a.letter),
            "standard": "ISO 10962:2021 (CFI code)",
        }

    # -- integrity ----------------------------------------------------------

    @classmethod
    def fingerprint(cls) -> str:
        """
        Hash of the entire table.

        Phi is global mutable state, and global mutable state that anything is
        allowed to edit is how a test suite starts passing for the wrong reasons.
        This fingerprint makes a leak *detectable* rather than merely discouraged:
        `tests/conftest.py` asserts it is unchanged after every single test, so any
        code that mutates the table and fails to restore it fails loudly, in the
        test that caused it, rather than corrupting some unrelated test later in
        the session.

        Covers confidence and requires as well as the primitive, because an entry
        silently downgraded from EXACT to PARTIAL is exactly as damaging as one
        remapped to a different primitive.
        """
        payload = {
            "asset": {
                k: (e.primitive, e.confidence.value, list(e.requires), e.notes)
                for k, e in sorted(cls.ASSET_MAP.items())
            },
            "stat": {
                k: (e.primitive, e.confidence.value, list(e.requires), e.notes)
                for k, e in sorted(cls.STAT_MAP.items())
            },
            "intent": [
                (pattern, kind, primitive, conf.value, spec)
                for pattern, kind, primitive, conf, spec in cls.INTENT_RULES
            ],
            # Senses are trusted base too: a wrong guard silently promotes a reading
            # to EXACT, which is exactly as damaging as a wrong table entry. The guard
            # is identified by NAME so a swapped predicate is detectable.
            "senses": {
                k: [(s.primitive, s.strength.value, s.guard_name, s.why) for s in senses]
                for k, senses in sorted(cls.SENSES.items())
            },
            "function_words": cls.function_words_sorted(),
            "connectives": tuple(sorted(cls.CONNECTIVES)),
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @classmethod
    def coverage(cls) -> dict[str, int]:
        """Table statistics, for the audit report."""
        all_entries = list(cls.ASSET_MAP.values()) + list(cls.STAT_MAP.values())
        return {
            "asset_terms": len(cls.ASSET_MAP),
            "stat_terms": len(cls.STAT_MAP),
            "intent_rules": len(cls.INTENT_RULES),
            "function_words": len(cls.FUNCTION_WORDS),
            "exact": sum(1 for e in all_entries if e.confidence == MappingConfidence.EXACT),
            "partial": sum(1 for e in all_entries if e.confidence == MappingConfidence.PARTIAL),
            "ambiguous": sum(1 for e in all_entries if e.confidence == MappingConfidence.UNKNOWN),
            "hazard_rules": len(cls.HAZARDS),
        }

    @classmethod
    def partials_by_reason(cls) -> dict[str, list[VocabEntry]]:
        """
        Every PARTIAL entry, grouped by WHY it falls short of exact.

        A flat list of "partial" terms is not reviewable: it mixes a fund wrapper, a
        dropped maturity and a genuinely ambiguous primitive into one undifferentiated
        pile. Grouped by reason, each bucket asks the reviewer the same shape of
        question, which is what makes the trusted-base review tractable.
        """
        out: dict[str, list[VocabEntry]] = {}
        for e in list(cls.ASSET_MAP.values()) + list(cls.STAT_MAP.values()):
            if e.confidence != MappingConfidence.PARTIAL:
                continue
            key = e.reason.value if e.reason else "(uncategorised)"
            out.setdefault(key, []).append(e)
        for entries in out.values():
            entries.sort(key=lambda x: x.surface)
        return dict(sorted(out.items(), key=lambda kv: (-len(kv[1]), kv[0])))


# ===========================================================================
# Controlled mutation
# ===========================================================================
#
# Phi is global state. Exactly one place in this codebase has a legitimate reason
# to change it -- `fin/audit.py::blast_radius`, which measures an entry's downstream
# reach by disabling it and re-running the corpus. Everything else must treat it as
# read-only.
#
# Rather than trusting each caller to write a correct try/finally, the mutation is
# funnelled through the context manager below, which:
#
#   * takes a full snapshot rather than saving individual keys, so a restore cannot
#     be partial;
#   * refuses to nest, because two overlapping overrides would restore each other's
#     state in the wrong order and leave the table subtly wrong -- the worst
#     possible outcome, since it would still look plausible;
#   * verifies the fingerprint after restoring and raises if it does not match, so
#     a failure to restore is loud at the point of failure rather than discovered
#     three tests later.
#
# The reentrancy guard is deliberately a hard error and not a warning. Silently
# tolerating nested overrides is precisely the "looks fine, is wrong" failure this
# project exists to prevent.

_OVERRIDE_ACTIVE = False


class PhiIntegrityError(RuntimeError):
    """Raised when the phi table was not restored to its original state."""


@contextmanager
def phi_override(
    *,
    disable_assets: tuple[str, ...] = (),
    disable_stats: tuple[str, ...] = (),
) -> Iterator[None]:
    """
    Temporarily remove entries from phi, guaranteeing exact restoration.

    The ONLY sanctioned way to mutate the table. Usage:

        with phi_override(disable_assets=("common stock",)):
            ...  # phi behaves as if that entry does not exist

    On exit the table is restored from a full snapshot and the fingerprint is
    re-checked. Both the snapshot and the check are necessary: the snapshot makes
    restoration total, and the check makes a failed restoration detectable rather
    than silent.
    """
    global _OVERRIDE_ACTIVE
    if _OVERRIDE_ACTIVE:
        raise PhiIntegrityError(
            "phi_override is already active. Nested overrides would restore in the "
            "wrong order and leave the table subtly wrong -- which is worse than "
            "failing, because it would still look plausible."
        )

    before = PhiFin.fingerprint()
    snapshot_assets = dict(PhiFin.ASSET_MAP)
    snapshot_stats = dict(PhiFin.STAT_MAP)
    _OVERRIDE_ACTIVE = True
    try:
        for surface in disable_assets:
            PhiFin.ASSET_MAP.pop(PhiFin._norm(surface), None)
        for surface in disable_stats:
            PhiFin.STAT_MAP.pop(PhiFin._norm(surface), None)
        yield
    finally:
        PhiFin.ASSET_MAP.clear()
        PhiFin.ASSET_MAP.update(snapshot_assets)
        PhiFin.STAT_MAP.clear()
        PhiFin.STAT_MAP.update(snapshot_stats)
        _OVERRIDE_ACTIVE = False
        after = PhiFin.fingerprint()
        if after != before:
            raise PhiIntegrityError(
                f"phi table was not restored: fingerprint {before} -> {after}. "
                f"Something mutated the table from inside the override block in a "
                f"way the snapshot did not capture."
            )


def assert_phi_intact(expected: str) -> None:
    """Raise if the table has drifted from `expected`. Used by the test guard."""
    actual = PhiFin.fingerprint()
    if actual != expected:
        raise PhiIntegrityError(
            f"phi table mutated and not restored: expected {expected}, got {actual}. "
            f"Phi is the trusted base; a leaked mutation means every later result in "
            f"this process was computed against a different table than the one that "
            f"was audited."
        )
