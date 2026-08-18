"""
Generative end-to-end fuzzing of the pipeline.

Why this file exists
--------------------
The example-based suites test specific inputs at specific stages. The meridian
exercise showed the failure mode of that approach: real books combine quirks
(currency symbols x shorts x partial mappings x typo'd mandates x corrupt
panels), and hand-writing a test per combination is quadratic in the number of
quirks -- it cannot be maintained and it will always lag reality.

The escape is that the pipeline is compositional. Each stage has a contract, so
correctness of a *combination* follows from the stage contracts plus a small set
of GLOBAL invariants that must hold for every input whatsoever:

  1. Totality: `run()` never raises, no matter how messy the book or mandate.
  2. Trichotomy with named reasons: every outcome is exactly one of
       VERIFIED   (certificate verified, tensor exported),
       GATE-FAIL  (certificate present, a named gate failed, no tensor),
       REFUSED    (no certificate; REJECTED with reasons, or a translation
                   error message) -- never a silent, unexplained nothing.
  3. Accounting: every CSV data row becomes a position or a named row hazard;
     every mandate clause becomes a declared intent or a named FH-UNPARSED
     hazard. Nothing is silently dropped.
  4. Determinism: identical inputs give identical hashes and outcomes.
  5. Permutation invariance: reordering the book's rows cannot change the
     blueprint hash, the admission verdict, or whether the program verifies.
  6. Corruption: a single non-finite value injected anywhere in the risk panel
     of a previously-VERIFIED book must prevent verification, with a named
     reason.

Hypothesis samples the combination space against these invariants, so new input
quirks cost O(1) new strategy entries instead of O(n) new pairwise tests.

Hypothesis is a dev-only dependency; this module skips without it.
"""

from __future__ import annotations

import csv
import io
import math

import pytest

hyp = pytest.importorskip("hypothesis", reason="hypothesis is a dev-only dependency")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from fin.ir import Periodicity, ReturnConvention  # noqa: E402
from fin.pipeline import run  # noqa: E402

SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)

# ---------------------------------------------------------------------------
# Strategies: books, mandates, risk panels -- deliberately including garbage
# ---------------------------------------------------------------------------

SYMBOLS = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO"]
SECTORS = ["Technology", "Energy", "Government", "Cash", ""]
# Known-EXACT, known-PARTIAL, unmapped, and absent classes all appear.
CLASSES = ["common stock", "treasury", "etf", "widgets", ""]

# Values as they appear in real exports: plain, currency-prefixed,
# comma-grouped, parenthesized negatives, and outright garbage.
QTY_FORMATS = ["100", "1,250", "(400)", "12.5", "", "n/a"]
PRICE_FORMATS = ["95.00", "$411.22", "1,234.56", "(3.20)", "NaN", "inf", ""]

# Clauses contain no internal [.;,] so each maps to exactly one mandate
# fragment; the accounting invariant depends on that.
CLAUSES = [
    "Long only",
    "Fully invested",
    "Minimize portfolio variance",
    "Keep Technology under 40%",
    "At least 10% in Government",
    "Keep Unobtainium under 10%",  # names a group no book contains
    "Minimize risk",  # ambiguous vocabulary -- must be refused
    "Maximum position of 5%",  # usually infeasible -- exercises the FEAS gate
    "Prefer sustainable vibes",  # matches no intent rule -- FH-UNPARSED
]

row_strategy = st.fixed_dictionaries(
    {
        "symbol": st.sampled_from(SYMBOLS + [""]),
        "qty": st.sampled_from(QTY_FORMATS),
        "price": st.sampled_from(PRICE_FORMATS),
        "asset_class": st.sampled_from(CLASSES),
        "sector": st.sampled_from(SECTORS),
    }
)

rows_strategy = st.lists(row_strategy, min_size=1, max_size=5).map(
    # Duplicate symbols are legal input but make row accounting ambiguous
    # (FIN-BND tests cover them separately); keep one row per symbol here.
    lambda rows: list({r["symbol"]: r for r in rows}.values())
)

mandate_strategy = st.lists(st.sampled_from(CLAUSES), unique=True, max_size=4).map(
    lambda cs: ". ".join(cs) + ("." if cs else "")
)

panel_kind = st.sampled_from(["none", "returns", "returns_unstated", "returns_nan"])


def _csv_text(rows: list[dict[str, str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["symbol", "quantity", "price", "asset_class", "sector"])
    for r in rows:
        w.writerow([r["symbol"], r["qty"], r["price"], r["asset_class"], r["sector"]])
    return buf.getvalue()


def _panel(symbols: list[str], n: int = 60) -> dict[str, list[float]]:
    return {
        s: [0.01 * math.sin(t * (0.2 + 0.07 * k) + k) for t in range(n)]
        for k, s in enumerate(symbols)
    }


def _run(rows, mandate, kind):
    symbols = [r["symbol"] for r in rows if r["symbol"]]
    returns = None
    convention, periodicity = ReturnConvention.UNKNOWN, Periodicity.UNKNOWN
    if kind != "none" and symbols:
        returns = _panel(symbols)
        if kind == "returns_nan":
            returns[symbols[0]][7] = float("nan")
        if kind != "returns_unstated":
            convention, periodicity = ReturnConvention.ARITHMETIC, Periodicity.DAILY
    return run(
        holdings_csv=_csv_text(rows),
        mandate=mandate or None,
        returns=returns,
        convention=convention,
        periodicity=periodicity,
        use_agent=False,
    )


# ---------------------------------------------------------------------------
# 1 + 2 + 3: totality, trichotomy with named reasons, accounting
# ---------------------------------------------------------------------------


@SETTINGS
@given(rows=rows_strategy, mandate=mandate_strategy, kind=panel_kind)
def test_every_input_ends_in_a_named_outcome(rows, mandate, kind):
    result = _run(rows, mandate, kind)  # (1) must not raise

    bp, cert = result.blueprint, result.certificate

    # (2) trichotomy
    if cert is not None and cert.verified:
        assert result.tensor is not None
        assert cert.program_hash == result.program.content_hash()
        assert cert.blueprint_hash == bp.content_hash()
    elif cert is not None:
        assert any(not g.passed for g in cert.gates), "unverified but no failed gate"
        assert result.tensor is None
    else:
        refused = result.check.verdict.value == "rejected" and result.check.reasons
        errored = bool(result.error)
        assert refused or errored, "no certificate and no stated reason"

    # (3a) row accounting: each data row -> position or named row hazard
    n_rows = len(rows)
    row_hazards = [h for h in bp.hazards if h.code in ("FH-NOSYM", "FH-NOVAL")]
    assert len(bp.positions) + len(row_hazards) == n_rows

    # (3b) mandate accounting: each clause -> declared intent, refusal, or grammar
    clauses = [c.strip() for c in mandate.split(".") if c.strip()]
    declared_phrases = {d.phrase.lower() for d in bp.declared}
    mandate_hazards = [h for h in bp.hazards if h.code in ("FH-UNPARSED", "FH-AMBIG", "FH-GRAMMAR")]
    for clause in clauses:
        norm = clause.rstrip(".").lower()
        assert (
            norm in declared_phrases
            or any(norm in d.phrase.lower() or d.phrase.lower().startswith(norm) for d in bp.declared)
            or any(norm in h.subject.lower() for h in mandate_hazards)
        ), f"mandate clause {clause!r} was silently dropped"


# ---------------------------------------------------------------------------
# 4: determinism
# ---------------------------------------------------------------------------


@SETTINGS
@given(rows=rows_strategy, mandate=mandate_strategy, kind=panel_kind)
def test_identical_inputs_give_identical_outcomes(rows, mandate, kind):
    a = _run(rows, mandate, kind)
    b = _run(rows, mandate, kind)
    assert a.blueprint.content_hash() == b.blueprint.content_hash()
    assert a.check.verdict == b.check.verdict
    assert bool(a.error) == bool(b.error)
    assert (a.certificate is None) == (b.certificate is None)
    if a.certificate is not None:
        assert a.certificate.verified == b.certificate.verified
        assert a.program.content_hash() == b.program.content_hash()
    if a.tensor is not None:
        assert b.tensor is not None and a.tensor.features == b.tensor.features


# ---------------------------------------------------------------------------
# 5: permutation invariance (books without a risk panel; a panel is bound to
#    row order by design, and misalignment is its own tested refusal)
# ---------------------------------------------------------------------------


@SETTINGS
@given(
    rows=rows_strategy.flatmap(lambda r: st.permutations(r).map(lambda p: (r, list(p)))),
    mandate=mandate_strategy,
)
def test_row_order_cannot_change_the_outcome(rows, mandate):
    original, permuted = rows
    a = _run(original, mandate, "none")
    b = _run(permuted, mandate, "none")
    assert a.blueprint.content_hash() == b.blueprint.content_hash()
    assert a.check.verdict == b.check.verdict
    assert a.ok == b.ok
    assert bool(a.error) == bool(b.error)


# ---------------------------------------------------------------------------
# 6: corruption -- one NaN anywhere in a good panel must block verification
# ---------------------------------------------------------------------------

GOOD_CSV = (
    "symbol,quantity,price,asset_class,sector\n"
    "AAPL,100,190.00,common stock,Technology\n"
    "MSFT,50,410.00,common stock,Technology\n"
    "IEF,200,95.00,treasury,Government\n"
)
GOOD_SYMBOLS = ["AAPL", "MSFT", "IEF"]


def _good_run(returns):
    return run(
        holdings_csv=GOOD_CSV,
        mandate="Long only and fully invested.",
        returns=returns,
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        use_agent=False,
    )


def test_baseline_book_verifies():
    """The corruption property below is vacuous unless the clean book passes."""
    assert _good_run(_panel(GOOD_SYMBOLS)).ok


@SETTINGS
@given(
    asset=st.integers(min_value=0, max_value=2),
    t=st.integers(min_value=0, max_value=59),
    bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_single_nonfinite_observation_blocks_verification(asset, t, bad):
    returns = _panel(GOOD_SYMBOLS)
    returns[GOOD_SYMBOLS[asset]][t] = bad
    result = _good_run(returns)
    assert not result.ok
    assert any("FH-NONFINITE" in r for r in result.check.reasons), result.check.reasons
