"""
Worked examples.

Three portfolios, chosen to exercise the three interesting outcomes:

  A. clean input, full risk model            -> ADMITTED, verified, exported
  B. ambiguous mandate + unmapped vocabulary -> REJECTED, then partially rescued
                                                 by the agent, with the residue
                                                 escalated for human sign-off
  C. contradictory mandate                    -> translated but the feasibility
                                                 gate FAILS, and export is refused

Case C is the one worth reading. The program is dimensionally sound, structurally
well-formed, and completely unsatisfiable. Nothing about its syntax reveals that;
only the gate does. That is the argument for having a verification shell at all.

Stdlib only. Synthetic data, deterministically generated -- no RNG seeds to drift.
"""

from __future__ import annotations

import math

from fin.ir import Periodicity, ReturnConvention
from fin.pipeline import run

# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

CLEAN_CSV = """symbol,quantity,price,asset_class,sector,currency
AAPL,500,190.00,common stock,Technology,USD
MSFT,300,410.00,common stock,Technology,USD
JNJ,400,155.00,common stock,Healthcare,USD
XOM,600,115.00,common stock,Energy,USD
IEF,800,95.00,treasury,Government,USD
CASH,50000,1.00,cash,Cash,USD
"""

MESSY_CSV = """ticker,shares,px,security_type,gics_sector,ccy
AAPL,500,190.00,Common Stock,Technology,USD
T 4.5 2031,250,"98.75",Sr Secured Nts,Corporate,USD
VWO,1200,42.10,ETF,Emerging Markets,USD
GLDM,900,"52.40",Precious Metals Trust,Commodities,USD
"""

CONTRADICTORY_CSV = """symbol,quantity,price,asset_class,sector
AAPL,500,190.00,common stock,Technology
MSFT,300,410.00,common stock,Technology
JNJ,400,155.00,common stock,Healthcare
"""


def _synthetic_returns(symbols: list[str], n: int = 300) -> dict[str, list[float]]:
    """
    Deterministic pseudo-returns with realistic correlation structure.

    Built from a common market factor plus idiosyncratic sinusoids at
    incommensurable frequencies. No RNG: the same numbers every run, so the demo's
    certificate hashes are stable and diffable.
    """
    out: dict[str, list[float]] = {}
    for k, sym in enumerate(symbols):
        beta = 0.6 + 0.25 * ((k % 4) + 1) / 4.0
        vol = 0.008 + 0.004 * (k % 3)
        series: list[float] = []
        for t in range(n):
            market = 0.010 * math.sin(t * 0.11) + 0.004 * math.cos(t * 0.037)
            idio = vol * math.sin(t * (0.23 + 0.07 * k) + k)
            series.append(beta * market + idio)
        out[sym] = series
    return out


# ---------------------------------------------------------------------------


def _banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def demo_a() -> None:
    _banner("CASE A -- clean holdings, stated conventions, well-posed mandate")
    symbols = ["AAPL", "MSFT", "JNJ", "XOM", "IEF", "CASH"]
    result = run(
        holdings_csv=CLEAN_CSV,
        mandate=(
            "The portfolio is long only and fully invested. "
            "Keep Technology under 40%. At least 10% in Government. "
            "Minimize portfolio variance."
        ),
        returns=_synthetic_returns(symbols),
        convention=ReturnConvention.ARITHMETIC,
        periodicity=Periodicity.DAILY,
        name="balanced_book",
    )
    print(result.summary())
    if result.program:
        print("\n--- emitted program (LaTeX) ---")
        print(result.program.latex())
    if result.tensor:
        named = result.tensor.named()
        print("\n--- tensor features (non-zero) ---")
        for k, v in named.items():
            if abs(v) > 1e-12:
                print(f"  {k:<28} {v: .6g}")


def demo_b() -> None:
    _banner("CASE B -- messy vocabulary and an ambiguous mandate")
    print(
        "Expect: extraction flags unmapped asset classes; the mandate's use of the\n"
        "bare word 'risk' is refused rather than guessed; the agent proposes\n"
        "classifications with evidence and escalates the ones it cannot justify.\n"
    )
    result = run(
        holdings_csv=MESSY_CSV,
        mandate="Long only. Minimize risk while keeping Technology under 30%.",
        name="messy_book",
        use_agent=True,  # opt-in: the agent is off the critical path by default
    )
    print(result.summary())
    if result.agent_report:
        print("\n--- agent proposals in full ---")
        for p in result.agent_report.proposals:
            print(f"\n  subject     : {p.subject!r}")
            print(f"  proposed    : {p.proposed_primitive}  (confidence {p.confidence:.2f})")
            print(f"  disposition : {p.disposition.value}")
            for e in p.evidence:
                print(f"    - {e}")


def demo_c() -> None:
    _banner("CASE C -- a mandate that cannot be satisfied")
    print(
        "Three positions, each capped at 20%, with a fully-invested budget of 100%.\n"
        "3 x 20% = 60% < 100%. The program is dimensionally sound and structurally\n"
        "valid; it is also unsatisfiable. Only the FEAS gate catches it, and the\n"
        "exporter then refuses to emit it as training data.\n"
    )
    result = run(
        holdings_csv=CONTRADICTORY_CSV,
        mandate="Long only and fully invested, with a maximum position of 20%.",
        name="contradictory_book",
        require_verified_export=True,
    )
    print(result.summary())
    print(
        "\nNote the export: no tensor record was produced. An unverified program is a\n"
        "diagnostic, not training data -- emitting it would teach a model that this\n"
        "constraint set is a legitimate example of an allocation problem."
    )


def run_demo() -> None:
    demo_a()
    demo_b()
    demo_c()
    print()
    print("=" * 78)
    print(
        "Summary: A verified, B escalated to a human, C rejected by a gate.\n"
        "Coverage was traded for assurance: unmapped vocabulary and unstated\n"
        "conventions are refused rather than approximated."
    )
    print("=" * 78)


if __name__ == "__main__":
    run_demo()
