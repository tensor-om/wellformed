"""
Extractors -- the trusted boundary.

The trusted boundary, crossed exactly once. Everything downstream is consistent
*with the extracted blueprint*; if extraction drops a position, mis-assigns a
currency, or guesses a convention, the whole chain is internally consistent and
wrong. There is no round trip back to the source document to catch it. Stated
plainly in DESIGN_FINANCE.md section 4.

Consequently these extractors are written to *fail loudly and record hazards*
rather than to fill gaps. An unknown return convention becomes a blocking hazard,
not a default.

Five entry points, matching the shapes of real input:
    from_holdings_csv   -- broker/OMS export
    from_holdings_json  -- API payload
    from_returns_panel  -- price/return history -> estimated risk model
    from_risk_model     -- a SUPPLIED covariance (vendor, desk, implied)
    from_mandate_text   -- free-text investment policy statement -> declared intent

Stdlib only.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from typing import Any, Mapping, Optional, Sequence

from fin.ir import (
    DeclaredIntent,
    Hazard,
    MappingConfidence,
    Periodicity,
    PortfolioBlueprint,
    Position,
    ReturnConvention,
    RiskModel,
    RiskModelOrigin,
    SourceInfo,
)
from fin.algebra import Measure
from fin.phi_fin import Domain, PhiFin, ResolutionContext

# ---------------------------------------------------------------------------
# Column-name resolution
# ---------------------------------------------------------------------------

# Real exports do not agree on column names. This is a *syntactic* alias table,
# distinct from Phi: getting a column name wrong is a parse error, getting a Phi
# entry wrong is a semantic error. Only the latter is in the trusted base.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "symbol": ("symbol", "ticker", "sym", "instrument", "security", "cusip", "isin", "id"),
    "quantity": ("quantity", "qty", "shares", "units", "position", "amount", "nominal"),
    "price": ("price", "px", "last", "mark", "close", "unit_price", "market_price"),
    "market_value": ("market_value", "mv", "value", "notional", "market value"),
    "currency": ("currency", "ccy", "curr", "denomination"),
    "asset_class": ("asset_class", "assetclass", "class", "type", "asset type", "category",
                    "instrument_type", "security_type"),
    "sector": ("sector", "gics_sector", "industry", "gics"),
    "region": ("region", "country", "geo", "domicile"),
    # "rate" is deliberately absent: it is how bond files label the COUPON, and
    # treating it as an fx rate silently multiplied every market value by it.
    "fx_rate": ("fx_rate", "fx", "fx_rate_to_base", "fxrate"),
}


def _resolve_columns(header: Sequence[str]) -> dict[str, str]:
    """Map canonical field -> actual column name present in the file."""
    # Collapse whitespace AFTER removing punctuation: "Market Value ($)" becomes
    # "market value $" then "market value " -- without the collapse the trailing
    # space defeats the alias lookup and the column silently vanishes.
    norm = {
        re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_ ]", "", h.strip().lower())).strip(): h
        for h in header
    }
    out: dict[str, str] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for a in aliases:
            if a in norm:
                out[canonical] = norm[a]
                break
    return out


def _to_float(raw: Any) -> Optional[float]:
    """
    Parse a number the way statements actually write them: '1,234.50', '(500)'
    for negative, '45%', '$1.2M', bare ''. Returns None on failure rather than 0.0
    -- a missing price and a zero price are different facts.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if math.isfinite(float(raw)) else None
    s = str(raw).strip()
    if not s:
        return None
    # Parenthesized negatives must be balanced. A truncated cell like '(400'
    # is NOT a positive 400 -- stripping the lone paren would silently flip a
    # short position's sign. Unbalanced parens make the cell unparseable.
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    elif "(" in s or ")" in s:
        return None
    s = re.sub(r"[,\s$€£¥]", "", s)
    mult = 1.0
    if s.endswith("%"):
        s, mult = s[:-1], 0.01
    elif s and s[-1] in "KkMmBb":
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}[s[-1].lower()]
        s = s[:-1]
    try:
        v = float(s) * mult
    except ValueError:
        return None
    # Non-finite numbers are refused at the boundary. A NaN price survives every
    # downstream comparison (NaN < x is False), so it would sail through admission
    # and the PSD gate and emerge inside a "verified" certificate. 'nan' and 'inf'
    # are parseable floats and are not portfolio data.
    if not math.isfinite(v):
        return None
    return -v if neg else v


# ---------------------------------------------------------------------------
# Position construction
# ---------------------------------------------------------------------------


def _build_position(
    row: dict[str, Any],
    cols: dict[str, str],
    base_currency: str,
    domain: Domain = Domain.UNKNOWN,
) -> tuple[Optional[Position], list[Hazard]]:
    hazards: list[Hazard] = []

    symbol = str(row.get(cols.get("symbol", ""), "")).strip()
    if not symbol:
        return None, [Hazard("FH-NOSYM", "Row has no resolvable instrument identifier.", True)]

    qty = _to_float(row.get(cols.get("quantity", "")))
    price = _to_float(row.get(cols.get("price", "")))
    mv = _to_float(row.get(cols.get("market_value", "")))

    # Reconcile quantity x price against a stated market value. Where both are
    # present and disagree by more than 1%, we do not silently pick one.
    if qty is None or price is None:
        if mv is None:
            return None, [
                Hazard(
                    "FH-NOVAL",
                    f"{symbol}: neither (quantity, price) nor market_value is parseable.",
                    True,
                    subject=symbol,
                )
            ]
        qty, price = mv, 1.0  # carry value as a unit-priced position
    elif mv is not None and abs(qty * price) > 1e-9:
        implied = qty * price
        if abs(implied - mv) / max(abs(mv), 1e-9) > 0.01:
            hazards.append(
                Hazard(
                    "FH-RECON",
                    f"{symbol}: quantity*price = {implied:,.2f} disagrees with stated "
                    f"market_value = {mv:,.2f} by more than 1%. Using quantity*price; "
                    f"the discrepancy is recorded rather than resolved.",
                    blocking=False,
                    subject=symbol,
                )
            )

    currency = str(row.get(cols.get("currency", ""), "") or base_currency).strip().upper()
    fx = _to_float(row.get(cols.get("fx_rate", "")))
    if fx is None:
        fx = 1.0
        if currency != base_currency:
            hazards.append(
                Hazard(
                    "FH-FXBASE",
                    f"{symbol}: denominated in {currency} but no fx rate to base "
                    f"{base_currency}. Weights would sum across incommensurable units.",
                    blocking=True,
                    subject=symbol,
                )
            )

    raw_class = str(row.get(cols.get("asset_class", ""), "")).strip()
    sector_val = str(row.get(cols.get("sector", ""), "") or "").strip()
    entry = PhiFin.asset(raw_class) if raw_class else None

    # Read the word IN CONTEXT. With no context this is exactly `asset()`, so this
    # can only add information; where the document decides the meaning, the decision
    # and the evidence for it are recorded.
    resolution = (
        PhiFin.resolve(
            raw_class,
            ResolutionContext(domain=domain, sector=sector_val, symbol=symbol),
        )
        if raw_class
        else None
    )
    primitive = entry.primitive if entry else ""
    if resolution is not None and resolution.primitive:
        primitive = resolution.primitive
        if resolution.conflict:
            hazards.append(
                Hazard(
                    "FH-SENSE-CONFLICT",
                    f"{symbol}: '{raw_class}' has two readings licensed by this "
                    f"document ({resolution.notes}). Refusing to choose.",
                    blocking=True,
                    subject=symbol,
                )
            )
        elif resolution.evidence and entry is not None and (
            resolution.confidence != entry.confidence
            or resolution.primitive != entry.primitive
        ):
            hazards.append(
                Hazard(
                    "FH-SENSE",
                    f"{symbol}: '{raw_class}' read as {resolution.primitive} "
                    f"({resolution.confidence.value}) in context -- "
                    f"{resolution.evidence[0]}",
                    blocking=False,
                    subject=symbol,
                )
            )
    if raw_class and entry is None:
        hazards.append(
            Hazard(
                "FH-UNMAPPED",
                f"{symbol}: asset class '{raw_class}' has no Phi entry. Not guessing.",
                blocking=True,
                subject=symbol,
            )
        )
    elif entry is not None and (
        # A reading resolved in context supersedes the table's standalone confidence:
        # if the document decided it, it is no longer a partial mapping.
        resolution.confidence if resolution is not None else entry.confidence
    ) == MappingConfidence.PARTIAL:
        note = resolution.notes if resolution is not None and resolution.notes else entry.notes
        hazards.append(
            Hazard(
                "FH-PARTIAL",
                f"{symbol}: '{raw_class}' -> {entry.primitive} is PARTIAL. {note}",
                blocking=False,
                subject=symbol,
            )
        )
    if entry is not None and entry.primitive == "DERIVATIVE":
        hazards.append(
            Hazard(
                "FH-DERIV",
                f"{symbol}: derivative position. Market value is not a linear exposure; "
                f"w'Sigma w does not apply without delta adjustment. Refusing until an "
                f"explicit exposure model is supplied.",
                blocking=True,
                subject=symbol,
            )
        )

    pos = Position(
        symbol=symbol,
        quantity=qty,
        price=price,
        currency=currency,
        raw_asset_class=raw_class,
        primitive=primitive,
        sector=(str(row.get(cols.get("sector", ""), "")).strip() or None),
        region=(str(row.get(cols.get("region", ""), "")).strip() or None),
        fx_rate_to_base=fx,
    )
    return pos, hazards


# ---------------------------------------------------------------------------
# Public extractors
# ---------------------------------------------------------------------------


def from_holdings_csv(
    text: str,
    *,
    name: str = "portfolio",
    base_currency: str = "USD",
    as_of: str = "",
    domain: Domain = Domain.PORTFOLIO_HOLDINGS,
) -> PortfolioBlueprint:
    """
    Parse a holdings CSV export into a blueprint.

    Malformed input produces a blocking hazard, never an exception. That is the
    module's whole posture -- a raw `csv.Error` escaping to the caller is neither
    loud nor recorded, and it stops the pipeline in a way that carries no
    diagnosis. NUL bytes in particular are common in exports that have passed
    through legacy systems, and a crash there would be indistinguishable from a
    bug in this code.
    """
    bp = PortfolioBlueprint(
        source=SourceInfo(name=name, origin="csv", base_currency=base_currency, as_of=as_of)
    )

    # Strip NULs before parsing rather than only catching the error. A file with a
    # stray NUL is usually otherwise readable, and the positions in it are real; the
    # damage is recorded as a non-blocking hazard so the data is not silently
    # "cleaned" without trace.
    if "\x00" in text:
        bp.hazards.append(
            Hazard(
                "FH-NULBYTE",
                "Input contained NUL bytes, which were stripped before parsing. This "
                "usually means the export passed through a system that pads fields; "
                "verify that no field was truncated.",
                blocking=False,
            )
        )
        text = text.replace("\x00", "")

    try:
        reader = csv.DictReader(io.StringIO(text))
        header = reader.fieldnames or []
        rows = [dict(r) for r in reader]
    except csv.Error as e:
        bp.hazards.append(
            Hazard("FH-CSVPARSE", f"CSV could not be parsed: {e}", blocking=True)
        )
        return bp

    cols = _resolve_columns(header)
    if "symbol" not in cols:
        bp.hazards.append(
            Hazard("FH-NOCOL", f"No identifier column found among {header!r}.", True)
        )
        return bp

    for row in rows:
        pos, hz = _build_position(row, cols, base_currency, domain)
        bp.hazards.extend(hz)
        if pos is not None:
            bp.positions.append(pos)

    _finalize_primitives(bp, domain)
    return bp


def from_holdings_json(
    payload: str | list[dict[str, Any]] | dict[str, Any],
    *,
    name: str = "portfolio",
    base_currency: str = "USD",
    as_of: str = "",
    domain: Domain = Domain.PORTFOLIO_HOLDINGS,
) -> PortfolioBlueprint:
    """Parse an API-shaped holdings payload. Accepts a list, or a dict with a
    'positions'/'holdings' key."""
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            bp = PortfolioBlueprint(
                source=SourceInfo(name=name, origin="json", base_currency=base_currency, as_of=as_of)
            )
            bp.hazards.append(
                Hazard("FH-JSONPARSE", f"JSON could not be parsed: {exc.msg}.", blocking=True)
            )
            return bp
    else:
        data = payload
    if isinstance(data, dict):
        for key in ("positions", "holdings", "lines", "items"):
            if key in data:
                data = data[key]
                break
    rows: list[dict[str, Any]] = list(data) if isinstance(data, list) else []

    bp = PortfolioBlueprint(
        source=SourceInfo(name=name, origin="json", base_currency=base_currency, as_of=as_of)
    )
    if not rows:
        bp.hazards.append(Hazard("FH-EMPTY", "Payload contained no position rows.", True))
        return bp

    cols = _resolve_columns(list(rows[0].keys()))
    for row in rows:
        pos, hz = _build_position(row, cols, base_currency, domain)
        bp.hazards.extend(hz)
        if pos is not None:
            bp.positions.append(pos)

    _finalize_primitives(bp, domain)
    return bp


def from_returns_panel(
    bp: PortfolioBlueprint,
    series: Mapping[str, Sequence[float]],
    *,
    convention: ReturnConvention,
    periodicity: Periodicity,
    are_prices: bool = False,
) -> PortfolioBlueprint:
    """
    Attach a risk model estimated from a returns (or price) panel.

    `convention` and `periodicity` are REQUIRED arguments with no default. That is
    deliberate and is the single most important design decision in this module: a
    default here would be a silent semantic assumption of exactly the kind the
    trusted-base discussion in DESIGN_FINANCE.md section 4 warns about. The caller must state
    what their numbers mean.
    """
    if are_prices:
        # Prices must be finite and strictly positive BEFORE conversion. A price at
        # or below zero has no return defined from it; the old behaviour of
        # inventing a 0.0 return would corrupt every moment estimated downstream
        # while looking perfectly plausible.
        bad_priced = sorted(
            s
            for s, prices in series.items()
            if any(not math.isfinite(float(p)) or float(p) <= 0.0 for p in prices)
        )
        if bad_priced:
            bp.hazards.append(
                Hazard(
                    "FH-BADPRICE",
                    f"Price series contain non-positive or non-finite values for: "
                    f"{bad_priced[:5]}{'...' if len(bad_priced) > 5 else ''}. Returns "
                    f"are undefined at those points; refusing to fabricate them.",
                    blocking=True,
                )
            )
            return bp
        series = {k: _to_returns(v, convention) for k, v in series.items()}  # noqa: PLW2901

    order = tuple(s for s in bp.symbols if s in series)
    missing = [s for s in bp.symbols if s not in series]
    if missing:
        bp.hazards.append(
            Hazard(
                "FH-NOHIST",
                f"No return history for {len(missing)} position(s): {missing[:5]}"
                f"{'...' if len(missing) > 5 else ''}. Risk model covers a strict subset "
                f"of the book, so w'Sigma w is not the portfolio's variance.",
                blocking=True,
            )
        )

    if not order:
        return bp

    lengths = {len(series[s]) for s in order}
    if len(lengths) != 1:
        bp.hazards.append(
            Hazard("FH-RAGGED", f"Return series have unequal lengths {sorted(lengths)}.", True)
        )
        return bp
    n_obs = lengths.pop()

    if n_obs < 2:
        bp.hazards.append(
            Hazard(
                "FH-EMPTYHIST",
                f"Return series contain only {n_obs} observation(s). Sample covariance "
                "requires at least two observations; refusing to fabricate zero risk.",
                blocking=True,
            )
        )
        return bp

    # Non-finite observations are refused, not averaged over. A single NaN return
    # poisons the whole covariance matrix, and NaN survives every downstream
    # comparison, so it must be stopped here at the boundary.
    bad = sorted(
        s for s in order if any(not math.isfinite(float(v)) for v in series[s])
    )
    if bad:
        bp.hazards.append(
            Hazard(
                "FH-NONFINITE",
                f"Return series contain non-finite values (NaN/Inf) for: {bad[:5]}"
                f"{'...' if len(bad) > 5 else ''}. Every moment estimated from them "
                f"would be undefined.",
                blocking=True,
            )
        )
        return bp

    cov = _sample_covariance([list(series[s]) for s in order])
    means = tuple(sum(series[s]) / n_obs for s in order)

    if n_obs < len(order):
        bp.hazards.append(
            Hazard(
                "FH-SMALLN",
                f"Covariance estimated from {n_obs} observations for {len(order)} assets "
                f"(n < p). The sample covariance is singular; minimum-variance solutions "
                f"are unstable and effectively unidentified. Refusing until the panel has "
                f"at least as many observations as assets or a declared regularized model.",
                blocking=True,
            )
        )
    if convention == ReturnConvention.UNKNOWN:
        bp.hazards.append(
            Hazard(
                "FH-RETCONV",
                "Return convention is UNKNOWN. Arithmetic and log returns yield different "
                "covariance matrices; every downstream program would be well-formed and "
                "wrong.",
                blocking=True,
            )
        )
    if periodicity == Periodicity.UNKNOWN:
        bp.hazards.append(
            Hazard(
                "FH-PERIOD",
                "Periodicity is UNKNOWN. Annualization becomes a partial function and any "
                "objective mixing a rate with a variance is dimensionally unsound.",
                blocking=True,
            )
        )

    bp.risk_model = RiskModel(
        asset_order=order,
        covariance=cov,
        expected_returns=means,
        periodicity=periodicity,
        return_convention=convention,
        n_observations=n_obs,
        origin=RiskModelOrigin.SAMPLE,
        source="sample",
    )
    return bp


def _to_nonneg_int(raw: Any) -> Optional[int]:
    """
    Strict non-negative integer parse for observation counts.

    Deliberately does NOT reuse `_to_float`: that helper accepts money cells
    (`2M`, `50%`, `(3)`), which are nonsense as counts and must be hazards, not
    silently reinterpreted. Uses `isdecimal()` rather than `isdigit()` so Unicode
    digit characters (e.g. '²') cannot pass the gate and then raise in `int()`.
    """
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, float):
        if math.isfinite(raw) and raw >= 0 and raw == int(raw):
            return int(raw)
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("+"):
            s = s[1:]
        if s.isdecimal():
            try:
                return int(s)
            except ValueError:
                return None
    return None


def from_risk_model(
    bp: PortfolioBlueprint,
    payload: str | Mapping[str, Any],
    *,
    convention: ReturnConvention,
    periodicity: Periodicity,
    measure: Measure,
    mu_periodicity: Optional[Periodicity] = None,
    mu_measure: Optional[Measure] = None,
    source: str = "supplied",
) -> PortfolioBlueprint:
    """
    Attach a PRE-COMPUTED risk model: a covariance (and optionally expected returns)
    that this system did not estimate.

    Why this exists
    ---------------
    Until now the only way to obtain a second moment was `from_returns_panel`, which
    estimates it from a sample. That single path silently guarantees three things:
    the result is physical, positive semidefinite by construction, and stated at one
    frequency. Real desks do not work that way -- the covariance comes from a vendor
    (Barra, Axioma, MSCI), the alpha forecast comes from research at a *different*
    frequency, and an implied covariance from the options desk is risk-neutral.

    Those are precisely the inputs the MEASURE, HORIZON and PSD gates were built to
    check, and while `from_returns_panel` was the only door, none of them could be
    reached from a file. This opens that door.

    Everything is DECLARED, nothing inferred
    ----------------------------------------
    `convention`, `periodicity` and `measure` are required keyword arguments with no
    defaults, for the same reason they are on `from_returns_panel`: a default would
    be a silent semantic assumption about numbers this system did not compute and
    cannot check. `mu_periodicity` / `mu_measure` may differ from the covariance's --
    daily vendor risk with monthly physical alpha is routine, and the gates refuse
    an inconsistent combination rather than assume a conversion.

    `source` is the CALLER'S free-text label. The payload cannot override it: letting
    an input file write `"source": "sample"` would make the certificate claim this
    system estimated numbers it never saw. Origin is always SUPPLIED on this path.

    A matrix that is not positive semidefinite is REFUSED, never repaired. Projecting
    to the nearest PSD matrix would change numbers the caller never agreed to; the
    non-PSD-ness is a real finding about their data and is reported as one. Symmetry
    and shape are checked here because they are parse-level facts; definiteness is
    left to the PSD gate, which is where it belongs.

    When the payload declares `asset_order`, it must be a JSON array that matches
    the book's order exactly. Omitting `asset_order` is refused: silent positional
    binding is the failure class this boundary exists to prevent.
    """
    # A call replaces any prior model. Failure leaves none -- never a stale attach
    # paired with new blocking hazards. Drop prior risk-model provenance hazards so
    # a certificate cannot claim two different supplied sources at once.
    bp.risk_model = None
    _RISK_HAZARD_CODES = {
        "FH-SUPPLIED",
        "FH-ORDER",
        "FH-ASYMM",
        "FH-MEASURE",
        "FH-NOBS",
        "FH-RAGGED",
        "FH-NONFINITE",
        "FH-JSONPARSE",
        "FH-NOVAL",
    }
    bp.hazards = [h for h in bp.hazards if h.code not in _RISK_HAZARD_CODES]

    data: Mapping[str, Any]
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as e:
            bp.hazards.append(Hazard("FH-JSONPARSE", f"risk model is not valid JSON: {e}", True))
            return bp
        if not isinstance(parsed, dict):
            bp.hazards.append(Hazard("FH-NOCOL", "risk model must be a JSON object", True))
            return bp
        data = parsed
    elif isinstance(payload, Mapping):
        data = payload
    else:
        bp.hazards.append(
            Hazard(
                "FH-NOCOL",
                f"risk model payload must be a JSON object or mapping, got {type(payload).__name__}",
                True,
            )
        )
        return bp

    book_order = tuple(bp.symbols)
    raw_order = data.get("asset_order")
    if raw_order is None:
        bp.hazards.append(
            Hazard(
                "FH-ORDER",
                "asset_order is required for a supplied risk model. Omitting it would "
                "bind covariance rows positionally to the book with no check that the "
                "vendor's order matches -- the silent misbind this boundary exists to stop.",
                True,
            )
        )
        return bp
    if isinstance(raw_order, (str, bytes)) or not isinstance(raw_order, (list, tuple)):
        bp.hazards.append(
            Hazard(
                "FH-ORDER",
                "asset_order must be a JSON array of symbols (a string would be read "
                "character-by-character)",
                True,
            )
        )
        return bp
    try:
        declared = tuple(str(s) for s in raw_order)
    except TypeError:
        bp.hazards.append(
            Hazard("FH-ORDER", "asset_order must be a sequence of symbols", True)
        )
        return bp
    if not declared:
        bp.hazards.append(Hazard("FH-EMPTY", "asset_order is empty", True))
        return bp
    if book_order:
        if declared != book_order:
            bp.hazards.append(
                Hazard(
                    "FH-ORDER",
                    f"asset_order {list(declared)[:5]}{'...' if len(declared) > 5 else ''} "
                    f"does not match the book's order {list(book_order)[:5]}"
                    f"{'...' if len(book_order) > 5 else ''}. Refusing rather than "
                    f"binding rows positionally to the wrong instruments.",
                    True,
                )
            )
            return bp
        order = book_order
    else:
        order = declared

    raw_cov = data.get("covariance")
    if not isinstance(raw_cov, list) or not raw_cov:
        bp.hazards.append(Hazard("FH-NOVAL", "risk model has no 'covariance' matrix", True))
        return bp
    if not all(isinstance(r, (list, tuple)) for r in raw_cov):
        bp.hazards.append(
            Hazard(
                "FH-RAGGED",
                "covariance rows must be lists (a string row would be read digit-by-digit)",
                True,
            )
        )
        return bp

    n = len(order)
    try:
        cov = tuple(tuple(float(v) for v in row) for row in raw_cov)
    except (TypeError, ValueError) as e:
        bp.hazards.append(Hazard("FH-NONFINITE", f"covariance has non-numeric entries: {e}", True))
        return bp

    if len(cov) != n or any(len(r) != n for r in cov):
        bp.hazards.append(
            Hazard(
                "FH-RAGGED",
                f"covariance is {len(cov)}x{len(cov[0]) if cov else 0} but the book has "
                f"{n} position(s); a risk model must cover exactly the assets held",
                True,
            )
        )
        return bp

    if any(not math.isfinite(v) for row in cov for v in row):
        bp.hazards.append(
            Hazard("FH-NONFINITE", "covariance contains NaN or Inf; refusing at the boundary", True)
        )
        return bp

    # Relative tolerance matches the PSD gate: absolute 1e-9 falsely refuses
    # large-scale matrices whose asymmetry is below double-precision noise.
    asym = max(
        (
            abs(cov[i][j] - cov[j][i]) / max(1.0, abs(cov[i][j]))
            for i in range(n)
            for j in range(i + 1, n)
        ),
        default=0.0,
    )
    if asym > 1e-9:
        bp.hazards.append(
            Hazard(
                "FH-ASYMM",
                f"covariance is not symmetric (max relative |C_ij - C_ji| = {asym:.3e}). "
                f"A covariance matrix is symmetric by definition; refusing rather than "
                f"symmetrising, which would change numbers you did not agree to.",
                True,
            )
        )
        return bp

    means: Optional[tuple[float, ...]] = None
    raw_mu = data.get("expected_returns")
    if raw_mu is not None:
        if not isinstance(raw_mu, (list, tuple)):
            bp.hazards.append(
                Hazard("FH-RAGGED", "expected_returns must be a list of numbers", True)
            )
            return bp
        try:
            means = tuple(float(v) for v in raw_mu)
        except (TypeError, ValueError) as e:
            bp.hazards.append(Hazard("FH-NONFINITE", f"expected_returns non-numeric: {e}", True))
            return bp
        if len(means) != n:
            bp.hazards.append(
                Hazard("FH-RAGGED", f"expected_returns has {len(means)} entries, book has {n}", True)
            )
            return bp
        if any(not math.isfinite(v) for v in means):
            bp.hazards.append(Hazard("FH-NONFINITE", "expected_returns has NaN or Inf", True))
            return bp

    if mu_periodicity is None and "mu_periodicity" in data:
        try:
            mu_periodicity = Periodicity(str(data["mu_periodicity"]))
        except ValueError:
            bp.hazards.append(
                Hazard(
                    "FH-PERIOD",
                    f"mu_periodicity {data['mu_periodicity']!r} is not a recognized frequency",
                    True,
                )
            )
            return bp
    if mu_measure is None and "mu_measure" in data:
        try:
            mu_measure = Measure(str(data["mu_measure"]))
        except ValueError:
            bp.hazards.append(
                Hazard(
                    "FH-MEASURE",
                    f"mu_measure {data['mu_measure']!r} is not PHYSICAL or RISK_NEUTRAL",
                    True,
                )
            )
            return bp

    refused = False
    if convention == ReturnConvention.UNKNOWN:
        bp.hazards.append(
            Hazard("FH-RETCONV", "return convention is UNKNOWN for a supplied risk model", True)
        )
        refused = True
    if periodicity == Periodicity.UNKNOWN:
        bp.hazards.append(
            Hazard("FH-PERIOD", "periodicity is UNKNOWN for a supplied risk model", True)
        )
        refused = True
    if not measure.is_measured():
        bp.hazards.append(
            Hazard(
                "FH-MEASURE",
                f"covariance measure is {measure.value!r}; supply PHYSICAL or RISK_NEUTRAL. "
                f"An unmeasured covariance makes the MEASURE gate pass vacuously.",
                True,
            )
        )
        refused = True
    if mu_measure is not None and not mu_measure.is_measured():
        bp.hazards.append(
            Hazard(
                "FH-MEASURE",
                f"expected-return measure is {mu_measure.value!r}; supply PHYSICAL or "
                f"RISK_NEUTRAL.",
                True,
            )
        )
        refused = True
    if mu_periodicity is not None and means is None:
        bp.hazards.append(
            Hazard(
                "FH-PERIOD",
                "mu_periodicity was declared but expected_returns are absent; a frequency "
                "claim on a missing forecast is refused.",
                True,
            )
        )
        refused = True
    if means is not None and mu_periodicity == Periodicity.UNKNOWN:
        bp.hazards.append(
            Hazard(
                "FH-PERIOD",
                "mu_periodicity is UNKNOWN for supplied expected returns; refusing rather "
                "than tagging them Horizon.UNSPECIFIED (which would make HORIZON pass).",
                True,
            )
        )
        refused = True
    if means is not None and mu_periodicity is None:
        bp.hazards.append(
            Hazard(
                "FH-PERIOD",
                "expected_returns are present but mu_periodicity was not declared in the "
                "payload or at the call site; refusing to inherit the covariance's "
                "frequency as a silent claim about the forecast.",
                True,
            )
        )
        refused = True
    if means is not None and mu_measure is None:
        bp.hazards.append(
            Hazard(
                "FH-MEASURE",
                "expected_returns are present but mu_measure was not declared in the "
                "payload or at the call site; refusing to inherit the covariance's "
                "measure as a silent claim about the forecast.",
                True,
            )
        )
        refused = True
    if refused:
        return bp

    # n_observations is metadata. Malformed values must not raise -- recorded and
    # dropped. Parsed with a strict integer rule, not the money-cell float helper.
    n_obs = 0
    if "n_observations" in data:
        n_obs_raw = data["n_observations"]
        parsed_obs = _to_nonneg_int(n_obs_raw)
        if parsed_obs is None:
            bp.hazards.append(
                Hazard(
                    "FH-NOBS",
                    f"n_observations {n_obs_raw!r} is not a non-negative integer count; "
                    f"recorded as unknown rather than guessed.",
                    blocking=False,
                )
            )
        else:
            n_obs = parsed_obs

    bp.risk_model = RiskModel(
        asset_order=order,
        covariance=cov,
        expected_returns=means,
        periodicity=periodicity,
        return_convention=convention,
        n_observations=n_obs,
        measure=measure,
        mu_measure=mu_measure,
        mu_periodicity=mu_periodicity,
        origin=RiskModelOrigin.SUPPLIED,
        source=str(source),
    )
    mu_note = ""
    if means is not None:
        assert mu_measure is not None and mu_periodicity is not None
        if mu_measure != measure or mu_periodicity != periodicity:
            mu_note = f", expected returns at {mu_periodicity.value} under {mu_measure.value}"
    bp.hazards.append(
        Hazard(
            "FH-SUPPLIED",
            f"risk model supplied from {bp.risk_model.source!r}, not estimated here: "
            f"{periodicity.value} {measure.value}-measure covariance{mu_note}. "
            f"Its construction is outside this system's evidence.",
            blocking=False,
        )
    )
    return bp


def from_mandate_text(bp: PortfolioBlueprint, text: str) -> PortfolioBlueprint:
    """
    Resolve a free-text investment mandate into DeclaredIntent entries.

    Splits on sentence and clause boundaries, runs each fragment through Phi's
    intent rules, and -- critically -- also scans for bare ambiguous words. A
    mandate saying 'minimize risk' produces a blocking hazard, not a variance
    objective, because 'risk' does not denote one thing.
    """
    # Split on sentence boundaries, and on a comma ONLY when followed by
    # "and"/"then". The lookahead must be mandatory: with a trailing '?' it
    # always succeeded, so every bare comma split its clause in half.
    fragments = [
        f.strip()
        for f in re.split(r"(?<!\d)[.;\n](?!\d)|,\s*(?=and\b|then\b)", text)
        if f.strip()
    ]

    for frag in fragments:
        matches = PhiFin.parse_intent_matches(frag)
        for kind, primitive, conf, params, _, _ in matches:
            bp.declared.append(
                DeclaredIntent(
                    phrase=frag, kind=kind, primitive=primitive, confidence=conf, params=params
                )
            )
        residual = _unmatched_policy_text(frag, [(start, end) for *_, start, end in matches])
        raw_residual = _raw_unmatched_policy_text(frag, [(start, end) for *_, start, end in matches])
        if not raw_residual:
            continue
        if not residual:
            # "and" between two parsed intents is not an auditable fact.
            # Record FH-GRAMMAR only when copulas, modals, or framing remain
            # ("The portfolio must be").
            if PhiFin.strip_connectives(raw_residual):
                bp.hazards.append(
                    Hazard(
                        "FH-GRAMMAR",
                        f"Mandate residue {raw_residual!r} is English function words only; "
                        f"the constraint vocabulary in this clause was parsed elsewhere.",
                        blocking=False,
                        subject=raw_residual,
                    )
                )
            continue
        if residual:
            # Did it use an ambiguous word? Then this is a refusal, not a no-op.
            #
            # Scan every 1-, 2- and 3-word window, longest first. Longest-first
            # matters: "log return" must be recognized as EXACT before the bare
            # "return" inside it is flagged ambiguous, otherwise every qualified
            # phrase would trip its own unqualified substring.
            flagged_ambiguous = False
            for word in _ngrams(residual.lower(), max_n=3):
                entry = PhiFin.lookup(word)
                if entry is not None and entry.confidence != MappingConfidence.UNKNOWN:
                    break  # a qualified term resolved; stop scanning this fragment
                if PhiFin.is_ambiguous(word):
                    bp.declared.append(
                        DeclaredIntent(
                            phrase=residual,
                            kind="objective",
                            primitive="",
                            confidence=MappingConfidence.UNKNOWN,
                            notes=entry.notes if entry else "",
                        )
                    )
                    bp.hazards.append(
                        Hazard(
                            "FH-AMBIG",
                            f"Mandate fragment {residual!r} rests on the ambiguous term "
                            f"'{word.strip()}'. {entry.notes if entry else ''}",
                            blocking=True,
                            subject=residual,
                        )
                    )
                    flagged_ambiguous = True
                    break
            if not flagged_ambiguous:
                # Any unmatched remainder is policy text this system cannot
                # translate. A recognized phrase elsewhere in the same sentence
                # does not excuse dropping it.
                bp.hazards.append(
                    Hazard(
                        "FH-UNPARSED",
                        f"Mandate fragment {residual!r} matched no intent rule and contains "
                        f"policy vocabulary this system cannot express; refusing to emit "
                        f"a program that silently omits it. Rephrase using covered "
                        f"vocabulary or remove the clause.",
                        blocking=True,
                        subject=residual,
                    )
                )
    return bp


def _raw_unmatched_policy_text(fragment: str, spans: Sequence[tuple[int, int]]) -> str:
    """Text not covered by an intent rule, before function-word stripping."""
    covered = [False] * len(fragment)
    for start, end in spans:
        for i in range(max(0, start), min(len(fragment), end)):
            covered[i] = True
    remaining = "".join(char if not covered[i] else " " for i, char in enumerate(fragment))
    return re.sub(r"\s+", " ", remaining).strip(" ,")


def _unmatched_policy_text(fragment: str, spans: Sequence[tuple[int, int]]) -> str:
    """Return mandate *content* not covered by an intent rule.

    Rule matches are masked rather than removed so overlapping matches cannot
    change positions. Function words (PhiFin.FUNCTION_WORDS) are grammar, not
    policy -- they are stripped here rather than living in a private regex.
    """
    return PhiFin.strip_function_words(_raw_unmatched_policy_text(fragment, spans))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ngrams(text: str, max_n: int = 3) -> list[str]:
    """
    Word windows, longest first.

    Ordering is the whole point: 'log return' must be tested before 'return', so
    that a qualified phrase is never flagged ambiguous on account of the bare word
    it contains.
    """
    words = re.findall(r"[a-z][a-z-]*", text)
    out: list[str] = []
    for n in range(max_n, 0, -1):
        for i in range(len(words) - n + 1):
            out.append(" ".join(words[i : i + n]))
    return out


def _to_returns(prices: Sequence[float], convention: ReturnConvention) -> list[float]:
    """
    Prices -> returns. Callers must have validated that every price is finite and
    strictly positive (from_returns_panel does); a non-positive price raises here
    rather than fabricating a return, because an invented 0.0 would flow into the
    covariance matrix indistinguishably from a real observation.
    """
    out: list[float] = []
    for prev, cur in zip(prices, list(prices)[1:]):
        if prev <= 0 or cur <= 0:
            raise ValueError(
                f"return undefined for price pair ({prev}, {cur}); prices must be "
                f"validated positive before conversion"
            )
        if convention == ReturnConvention.LOG:
            out.append(math.log(cur / prev))
        else:
            out.append((cur - prev) / prev)
    return out


def _sample_covariance(cols: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    """Unbiased (n-1) sample covariance. Pure stdlib, deterministic ordering."""
    p = len(cols)
    n = len(cols[0]) if p else 0
    if n < 2:
        return tuple(tuple(0.0 for _ in range(p)) for _ in range(p))
    means = [sum(c) / n for c in cols]
    out: list[tuple[float, ...]] = []
    for i in range(p):
        row: list[float] = []
        for j in range(p):
            s = sum((cols[i][t] - means[i]) * (cols[j][t] - means[j]) for t in range(n))
            row.append(s / (n - 1))
        out.append(tuple(row))
    return tuple(out)


def _finalize_primitives(bp: PortfolioBlueprint, domain: Domain = Domain.UNKNOWN) -> None:
    """Record which Phi primitives the blueprint touched, with their confidence."""
    for p in bp.positions:
        if not p.primitive:
            continue
        # Use the CONTEXT-resolved confidence, so a reading the document decided is
        # not recorded as a partial mapping.
        res = PhiFin.resolve(
            p.raw_asset_class,
            ResolutionContext(domain=domain, sector=p.sector or "", symbol=p.symbol),
        )
        entry = PhiFin.asset(p.raw_asset_class)
        conf = res.confidence if res is not None else (
            entry.confidence if entry else MappingConfidence.UNKNOWN
        )
        prior = bp.primitives.get(p.primitive)
        # keep the weakest confidence seen for a primitive
        rank = {MappingConfidence.EXACT: 2, MappingConfidence.PARTIAL: 1, MappingConfidence.UNKNOWN: 0}
        if prior is None or rank[conf] < rank[prior]:
            bp.primitives[p.primitive] = conf
