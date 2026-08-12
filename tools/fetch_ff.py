#!/usr/bin/env python3
"""
Fetch the Fama-French research factors from the Ken French Data Library and parse
them into a returns panel the Wellformed factor model can consume.

Why this exists
---------------
The estimators and factor model had only ever run on synthetic return series. The
Ken French Data Library is the canonical public source of real factor returns
(Mkt-RF, SMB, HML, RF), free and citable, used across the academic literature.
Running `fin/factors.py` over real factor history validates the numeric side of the
pipeline against actual market data rather than sinusoids.

The file format, verified
--------------------------
The library ships a ZIP containing a fixed-width-ish CSV that is deliberately
awkward: several lines of human-readable header before the data, a monthly block,
a blank line, then an annual block, then a copyright footer. Dates are `YYYYMM`
(monthly) and returns are in **percent** (so 1.23 means 1.23%, i.e. 0.0123).
`parse_ff_factors` handles all of that and is separated from the fetch so it can be
tested offline against a real-format sample.

Source: Kenneth R. French Data Library,
mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

Stdlib only.

    python3 tools/fetch_ff.py --out examples/ff_factors.json
    # then, in Python:
    #   import json; from fin.factors import fit_factor_model
    #   panel = json.load(open("examples/ff_factors.json"))
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
import zipfile
from typing import Optional

FF3_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_CSV.zip"
)


# ---------------------------------------------------------------------------
# Parsing -- offline-testable, no network
# ---------------------------------------------------------------------------

_MONTHLY_DATE = re.compile(r"^\s*(\d{6})\s*,")


def parse_ff_factors(csv_text: str) -> dict[str, object]:
    """
    Parse the monthly block of an F-F factors CSV into a returns panel.

    Returns a dict with the four factor series as decimals (percent / 100), the
    `YYYYMM` dates, and the column order. Only the MONTHLY block is taken -- parsing
    stops at the first blank line after data begins, which is where the annual block
    starts.

    The header row is found by locating the line whose columns are the factor names
    rather than by counting fixed offsets, because the number of preamble lines
    differs between the library's files.
    """
    lines = csv_text.splitlines()

    header_idx: Optional[int] = None
    for i, line in enumerate(lines):
        cols = [c.strip() for c in line.split(",")]
        # The factor header has an empty first cell (the date column) followed by
        # the factor names. Mkt-RF is the unmistakable marker.
        if any(c.replace("-", "").replace(" ", "").lower() == "mktrf" for c in cols):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("could not locate the Mkt-RF header row; not an F-F factors file")

    names = [c.strip() for c in lines[header_idx].split(",")][1:]
    names = [n for n in names if n]

    dates: list[str] = []
    series: dict[str, list[float]] = {n: [] for n in names}
    gaps: list[str] = []
    started = False
    for line in lines[header_idx + 1 :]:
        if not _MONTHLY_DATE.match(line):
            if started:
                break  # blank line / annual block -> monthly section is done
            continue
        started = True
        cells = [c.strip() for c in line.split(",")]
        dates.append(cells[0])
        for j, n in enumerate(names):
            raw = cells[j + 1] if j + 1 < len(cells) else ""
            if _is_missing(raw):
                # French encodes missing data as -99.99 / -999. Left unhandled these
                # pass through as a -99.99% or -999% return and annihilate any moment
                # estimate. Record the gap; refuse the series below rather than
                # silently interpolating.
                gaps.append(f"{cells[0]}:{n}")
                series[n].append(float("nan"))
            else:
                # returns are quoted in percent; store decimals
                series[n].append(_to_float(raw) / 100.0)

    if not dates:
        raise ValueError("no monthly rows parsed")
    if gaps:
        head = ", ".join(gaps[:8]) + (" ..." if len(gaps) > 8 else "")
        raise ValueError(
            f"missing-value sentinels (-99.99 / -999) in {len(gaps)} cell(s): {head}. "
            f"Refusing to build a returns panel with gaps -- trim the date range to the "
            f"fully-populated window and re-run rather than interpolating."
        )
    return {"dates": dates, "columns": names, "factors": series}


_MISSING_SENTINELS = (-99.99, -999.0)


def _is_missing(s: str) -> bool:
    """French missing-data codes: -99.99 and -999 (documented in the library README)."""
    try:
        v = float(s)
    except ValueError:
        return False
    return any(abs(v - m) < 1e-9 for m in _MISSING_SENTINELS)


def _to_float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return 0.0


def to_returns_panel(parsed: dict[str, object]) -> dict[str, list[float]]:
    """Just the factor series, keyed by name -- the shape `fit_factor_model` wants."""
    factors = parsed["factors"]
    assert isinstance(factors, dict)
    return dict(factors)


# ---------------------------------------------------------------------------
# Fetch -- the network boundary
# ---------------------------------------------------------------------------


def fetch(url: str = FF3_URL, *, timeout: float = 30.0) -> str:
    """Download the F-F factors ZIP and return the CSV text inside it."""
    req = urllib.request.Request(url, headers={"User-Agent": "Wellformed/0.1 research"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed host
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        return zf.read(name).decode("latin-1", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch Fama-French factors into a returns panel")
    ap.add_argument("--url", default=FF3_URL)
    ap.add_argument("--out", required=True, help="Where to write the factor panel JSON")
    ap.add_argument("--tail", type=int, default=0, help="Keep only the last N months")
    args = ap.parse_args()

    try:
        csv_text = fetch(args.url)
    except Exception as e:  # noqa: BLE001 - report plainly, do not work around a failed fetch
        print(f"fetch failed: {e}", file=sys.stderr)
        print(
            "Download F-F_Research_Data_Factors_CSV.zip manually from the Ken French "
            "Data Library and re-run against the extracted CSV if needed.",
            file=sys.stderr,
        )
        return 2

    parsed = parse_ff_factors(csv_text)
    columns = parsed["columns"]
    factors = parsed["factors"]
    dates = parsed["dates"]
    assert isinstance(columns, list) and isinstance(factors, dict) and isinstance(dates, list)
    if args.tail > 0:
        for nm in columns:
            factors[nm] = factors[nm][-args.tail :]
        dates = dates[-args.tail :]
        parsed["dates"] = dates

    from pathlib import Path

    Path(args.out).write_text(json.dumps(parsed, indent=1))
    n = len(dates)
    print(f"parsed {n} monthly rows, factors {parsed['columns']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
