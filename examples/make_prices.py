"""
Deterministic daily price history for examples/meridian_book.csv.

A common market factor plus idiosyncratic oscillators, compounded geometrically
from each instrument's actual mark. No RNG: rerunning reproduces the same file
byte-for-byte, so the certificate hashes in the walkthrough are stable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# (symbol, last price, beta to market, daily vol scale)
BOOK = [
    ("NVDA", 118.42, 1.6, 0.030),
    ("MSFT", 411.22, 1.1, 0.015),
    ("SHEL", 27.56, 0.8, 0.014),
    ("JNJ", 156.74, 0.5, 0.009),
    ("TLT", 92.85, -0.3, 0.008),
    ("T 4.25 2034", 96.50, -0.2, 0.004),
    ("XOM", 114.30, 0.9, 0.016),
    ("BIL", 91.44, 0.0, 0.0004),
]

N_DAYS = 260


def series(last: float, beta: float, vol: float, k: int) -> list[float]:
    rets = []
    for t in range(N_DAYS - 1):
        market = 0.008 * math.sin(t * 0.13) + 0.003 * math.cos(t * 0.041 + 1.0)
        idio = vol * math.sin(t * (0.29 + 0.05 * k) + 2.0 * k) + 0.2 * vol * math.cos(
            t * 0.77 + k
        )
        rets.append(beta * market + idio)
    # Walk backward from the book's mark so the final price matches the CSV.
    prices = [last]
    for r in reversed(rets):
        prices.append(prices[-1] / (1.0 + r))
    prices.reverse()
    return [round(p, 6) for p in prices]


def main() -> None:
    out = {sym: series(px, b, v, k) for k, (sym, px, b, v) in enumerate(BOOK)}
    path = Path(__file__).parent / "meridian_prices.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path} ({N_DAYS} daily prices x {len(out)} instruments)")


if __name__ == "__main__":
    main()
