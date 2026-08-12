#!/usr/bin/env python3
"""
Fetch a real 13F institutional holdings filing from SEC EDGAR and convert its
INFORMATION TABLE into a holdings CSV the Wellformed pipeline can read.

Why this exists
---------------
The pipeline had never been run over a real portfolio. A 13F filing is a real
institutional book, filed quarterly, public, and free. Running the harvest over one
answers "how much of a real desk's vocabulary does phi actually cover" with real
data instead of a synthetic fixture.

Two honest boundaries
----------------------
1. **SEC fair-access.** EDGAR requires a declared `User-Agent` naming you and a
   contact email, and rate-limits to 10 requests/second. Without a compliant
   User-Agent the server returns 403. This script therefore REQUIRES `--user-agent`
   and refuses to run without it. (Source: SEC "Accessing EDGAR Data".)
2. **13F is equities-heavy and has no return history.** The information table
   carries names, CUSIPs, share counts and market values, plus a put/call flag. It
   does not carry prices-through-time, so this feeds the *coverage / vocabulary*
   side of the audit, not the risk-model side. That is exactly what it is good for.

The parsing of the information table (`parse_infotable`) is separated from the
network fetch so it can be tested offline against a bundled real-format sample.

Verified against the EDGAR Form 13F XML Technical Specification: each `infoTable`
carries nameOfIssuer, titleOfClass, cusip, value, shrsOrPrnAmt/{sshPrnamt,
sshPrnamtType}, and an optional putCall.

**Value units depend on the filing date.** SEC ended thousands-reporting at EDGAR
release 22.4.1 (3 January 2023); Column 4 "Value" is whole dollars for filings on or
after that date, thousands before. This tool scales by filing date and refuses to
run if the date cannot be determined -- a silent x1000 error would corrupt every
downstream weight. (Source: SEC Form 13F FAQ; 2022 Form 13F amendments.)

Stdlib only.

    python3 tools/fetch_13f.py \
        --url https://www.sec.gov/Archives/edgar/data/1067983/000095012324007740/infotable.xml \
        --user-agent "Your Name you@example.com" \
        --out examples/berkshire_13f.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

# SEC ended thousands-reporting of Form 13F Column 4 "Value" at EDGAR release 22.4.1.
# From this date, value is reported in WHOLE DOLLARS; before it, in thousands. The
# cutover is by *filing* date and applies to amendments of earlier periods too.
# Source: SEC Form 13F FAQ; EDGAR 22.4.1 release notes (3 January 2023).
VALUE_UNITS_CUTOVER = date(2023, 1, 3)

# No real 13F filer holds this much; a grand total above it means a units error
# (almost always a stray x1000). Used as a standing sanity guard.
IMPLAUSIBLE_TOTAL_USD = 1e13  # $10 trillion


def filing_value_multiplier(filed: date) -> float:
    """
    Dollars-per-reported-unit for a 13F, as a function of filing date.

    Whole dollars for filings on/after the 2023-01-03 cutover; thousands before.
    Refuse rather than guess: the caller must supply a real filing date.
    """
    if filed is None:
        raise ValueError(
            "a 13F filing date is required to scale <value> correctly (whole dollars "
            "since 2023-01-03, thousands before); refusing to guess the units"
        )
    return 1.0 if filed >= VALUE_UNITS_CUTOVER else 1000.0


def filed_date_from_cover(cover_xml: str) -> date:
    """
    Extract the filing date from a 13F cover page (primary_doc.xml).

    Uses <signatureDate> (the manager's signing date, format MM-DD-YYYY per the 13F
    spec). Raises if absent -- a missing date must stop the run, not default to a
    units convention.
    """
    root = ET.fromstring(cover_xml)

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    for node in root.iter():
        if local(node.tag) == "signatureDate" and node.text and node.text.strip():
            raw = node.text.strip()
            for fmt in ("%m-%d-%Y", "%Y-%m-%d", "%m/%d/%Y"):
                try:
                    return datetime.strptime(raw, fmt).date()
                except ValueError:
                    continue
            raise ValueError(f"unrecognised signatureDate format: {raw!r}")
    raise ValueError(
        "no <signatureDate> in the 13F cover page; cannot determine value units. "
        "Pass the filing date explicitly rather than guessing."
    )


@dataclass(frozen=True)
class Holding:
    issuer: str
    title_of_class: str
    cusip: str
    value_usd: float          # market value in dollars, already unit-scaled by the caller
    shares_or_principal: float
    amount_type: str          # "SH" (shares) or "PRN" (principal)
    put_call: str = ""        # "Put", "Call", or ""

    @property
    def asset_class(self) -> str:
        """
        The vocabulary string the harvest will try to map through phi.

        A put/call flag makes it a derivative outright. Otherwise the titleOfClass
        ("COM", "CLASS A", "NOTE", ...) is the desk's own term for the instrument --
        which is precisely the real-world vocabulary the audit wants to measure phi
        against. It is passed through UNMODIFIED; guessing here would defeat the
        purpose.
        """
        if self.put_call.strip():
            return f"{self.put_call.strip().lower()} option"
        return self.title_of_class.strip()

    @property
    def implied_price(self) -> Optional[float]:
        """
        Derived unit price = value / shares. Only meaningful for share-denominated,
        non-option positions.

        Returns None for principal (PRN) rows -- value / principal is not a price --
        and for option (put/call) rows, where 13F reports the value and share count of
        the *underlying*, not the option itself. Guessing a price there would attribute
        an underlying price to a derivative position.
        """
        if self.amount_type != "SH" or self.put_call.strip():
            return None
        if not self.shares_or_principal:
            return None
        return self.value_usd / self.shares_or_principal


# ---------------------------------------------------------------------------
# Parsing -- offline-testable, no network
# ---------------------------------------------------------------------------


def _text(node: Optional[ET.Element], default: str = "") -> str:
    return node.text.strip() if node is not None and node.text else default


def parse_infotable(xml_text: str, *, value_multiplier: float) -> list[Holding]:
    """
    Parse a 13F information table into holdings.

    `value_multiplier` is required (no default) because the units of Column 4 "Value"
    changed on 2023-01-03: whole dollars since, thousands before. Passing it in -- via
    `filing_value_multiplier(filed_date)` -- keeps this parser honest instead of baking
    in a convention that is only right for old filings. Use 1.0 for a modern filing,
    1000.0 for a pre-2023 one.

    EDGAR namespaces the elements inconsistently across filings (some use a default
    namespace, some none), so the tag local-name is matched rather than a fixed
    qualified name -- the robust choice for real-world filings.
    """
    root = ET.fromstring(xml_text)

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    holdings: list[Holding] = []
    for info in root.iter():
        if local(info.tag) != "infoTable":
            continue
        fields: dict[str, ET.Element] = {}
        shrs: dict[str, ET.Element] = {}
        for child in info.iter():
            name = local(child.tag)
            if name in ("sshPrnamt", "sshPrnamtType"):
                shrs[name] = child
            else:
                fields.setdefault(name, child)

        value_reported = _to_float(_text(fields.get("value")))
        sh = _to_float(_text(shrs.get("sshPrnamt")))
        holdings.append(
            Holding(
                issuer=_text(fields.get("nameOfIssuer"), "UNKNOWN"),
                title_of_class=_text(fields.get("titleOfClass")),
                cusip=_text(fields.get("cusip")),
                value_usd=value_reported * value_multiplier,
                shares_or_principal=sh,
                amount_type=_text(shrs.get("sshPrnamtType"), "SH"),
                put_call=_text(fields.get("putCall")),
            )
        )

    total = sum(h.value_usd for h in holdings)
    if total > IMPLAUSIBLE_TOTAL_USD:
        raise ValueError(
            f"13F grand total ${total:,.0f} exceeds ${IMPLAUSIBLE_TOTAL_USD:,.0f} -- "
            f"almost certainly a value-units error (stray x1000?). Check the filing "
            f"date and value_multiplier."
        )
    return holdings


def _to_float(s: str) -> float:
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return 0.0


def holdings_to_csv(holdings: list[Holding]) -> str:
    """
    Emit the holdings CSV the extractor reads: symbol, quantity, price, asset_class.

    `symbol` uses the CUSIP when present (a real identifier) and falls back to the
    issuer name. The asset_class is the desk's own titleOfClass, unmodified -- the
    point of the exercise.
    """
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["symbol", "quantity", "price", "asset_class", "sector"])
    for h in holdings:
        if h.shares_or_principal <= 0 or h.value_usd <= 0:
            continue  # a 13F line with no share count or value is not a usable position
        price = h.implied_price
        w.writerow(
            [
                h.cusip or h.issuer,
                f"{h.shares_or_principal:.0f}",
                "" if price is None else f"{price:.4f}",  # blank on PRN/option rows
                h.asset_class,
                "",
            ]
        )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fetch -- the network boundary
# ---------------------------------------------------------------------------


def fetch(url: str, user_agent: str, *, timeout: float = 30.0) -> str:
    """
    Fetch a URL from EDGAR with a compliant User-Agent.

    The User-Agent is validated to look like "Name email@domain" because EDGAR
    returns 403 for anything it cannot identify, and a silent 403 downstream is far
    harder to diagnose than an explicit refusal here.
    """
    if "@" not in user_agent or len(user_agent.split()) < 2:
        raise ValueError(
            "SEC EDGAR requires a User-Agent naming you and a contact email, e.g. "
            "'Jane Doe jane@example.com'. Anything else returns 403. See "
            "sec.gov/os/accessing-edgar-data."
        )
    req = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    )
    time.sleep(0.12)  # stay under EDGAR's 10 req/s fair-access limit
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed EDGAR host
        raw: bytes = resp.read()
        if resp.info().get("Content-Encoding") == "gzip":
            import gzip

            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch a 13F information table into a holdings CSV")
    ap.add_argument("--url", required=True, help="URL of the filing's infotable.xml on EDGAR")
    ap.add_argument(
        "--user-agent", required=True,
        help="Required by SEC. Format: 'Your Name you@example.com'",
    )
    ap.add_argument("--out", required=True, help="Where to write the holdings CSV")
    ap.add_argument(
        "--filed", default=None,
        help="Filing date YYYY-MM-DD, used to scale <value> (whole dollars since "
        "2023-01-03, thousands before). If omitted, read from the cover page.",
    )
    args = ap.parse_args()

    try:
        xml_text = fetch(args.url, args.user_agent)
    except Exception as e:  # noqa: BLE001 - report the network error plainly, do not scrape around
        print(f"fetch failed: {e}", file=sys.stderr)
        print(
            "The pipeline's web policy forbids working around a failed fetch. Verify "
            "the URL and User-Agent, or download the file manually and pass a local path.",
            file=sys.stderr,
        )
        return 2

    # Determine the value units from the filing date -- refuse rather than guess.
    try:
        if args.filed:
            filed = datetime.strptime(args.filed, "%Y-%m-%d").date()
        else:
            cover_url = args.url.rsplit("/", 1)[0] + "/primary_doc.xml"
            filed = filed_date_from_cover(fetch(cover_url, args.user_agent))
        multiplier = filing_value_multiplier(filed)
    except Exception as e:  # noqa: BLE001 - a units error is worse than a loud stop
        print(f"could not determine value units: {e}", file=sys.stderr)
        print("Pass --filed YYYY-MM-DD explicitly.", file=sys.stderr)
        return 2

    holdings = parse_infotable(xml_text, value_multiplier=multiplier)
    from pathlib import Path

    Path(args.out).write_text(holdings_to_csv(holdings))
    units = "whole dollars" if multiplier == 1.0 else "thousands"
    total = sum(h.value_usd for h in holdings)
    print(f"parsed {len(holdings)} holdings (filed {filed}, value in {units}) -> {args.out}")
    print(f"grand total: ${total:,.0f}")
    print("Now run the coverage audit over it:")
    print(f"  python3 fin_translate.py audit --portfolios {args.out} --harvest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
