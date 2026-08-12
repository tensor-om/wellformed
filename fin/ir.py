"""
The Portfolio Blueprint IR.

The IR makes a portfolio's *statistical content* fully explicit: every instrument
resolved to a primitive, every ambiguous finance word resolved to one statistical
estimator, every declared intent resolved to a constraint. Nothing downstream has
to re-read the source document, and nothing downstream may guess.

The design rule: the IR carries no ambiguity. If a
field could mean two things, it is not one field -- it is a field plus a
disambiguating convention recorded alongside it. See ReturnConvention below for
the canonical example.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

# fin.algebra is a leaf module (it imports nothing from fin), so this cannot cycle.
from fin.algebra import Measure

SCHEMA_VERSION = "0.1.0"


def _quantize(v: float) -> str:
    """
    Canonical 12-significant-digit rendering of a float, for hashing.

    Significant digits rather than a fixed decimal place, because covariance
    entries live around 1e-5 while market values live around 1e6; a fixed
    absolute rounding would erase one or bloat the other. Rendered as a string so
    that NaN/Inf (which json encodes non-portably) cannot slip into a hash
    unnoticed -- they render as 'nan'/'inf' and differ from every real number.
    """
    return f"{float(v):.12g}"


# ---------------------------------------------------------------------------
# Conventions -- the disambiguators
# ---------------------------------------------------------------------------


class ReturnConvention(Enum):
    """
    How a 'return' number was computed.

    'Return' is the single most overloaded word
    in the domain: arithmetic and log returns differ at second order, are not
    additive in the same dimension, and silently produce a well-formed but wrong
    optimization program when confused. The IR therefore refuses to store a
    return series without stating which one it is.
    """

    ARITHMETIC = "arithmetic"  # (P_t - P_{t-1}) / P_{t-1}   -- additive across assets
    LOG = "log"  # ln(P_t / P_{t-1})           -- additive across time
    UNKNOWN = "unknown"  # extraction could not determine; blocks admission


class Periodicity(Enum):
    """Sampling frequency of a series. Required to make annualization total."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    ANNUAL = "annual"
    UNKNOWN = "unknown"

    def periods_per_year(self) -> Optional[float]:
        return {
            Periodicity.DAILY: 252.0,
            Periodicity.WEEKLY: 52.0,
            Periodicity.MONTHLY: 12.0,
            Periodicity.QUARTERLY: 4.0,
            Periodicity.ANNUAL: 1.0,
        }.get(self)


class MappingConfidence(Enum):
    """How exactly a source term maps to its target. Only EXACT reaches the
    deterministic path."""

    EXACT = "exact"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class Sense(Enum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


# ---------------------------------------------------------------------------
# Positions and holdings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Position:
    """
    One line item of a portfolio, after normalization.

    `raw_asset_class` preserves whatever the source document said ("Common Stock",
    "EQ", "equities"); `primitive` is the Phi image of that word. Keeping both is
    what makes the translation auditable -- the analog of a blueprint recording
    both `lean_name` and `rocq_equivalent`.
    """

    symbol: str
    quantity: float
    price: float
    currency: str = "USD"
    raw_asset_class: str = ""
    primitive: str = ""  # Phi image: EQUITY, BOND, CASH, DERIVATIVE, FUND, ...
    sector: Optional[str] = None
    region: Optional[str] = None
    fx_rate_to_base: float = 1.0

    @property
    def market_value(self) -> float:
        """Signed market value in base currency. Negative quantity = short."""
        return self.quantity * self.price * self.fx_rate_to_base


class RiskModelOrigin(Enum):
    """
    How the second moment entered the system. Distinct from the free-text `source`
    label: an input file must never be able to claim `origin=SAMPLE` by writing
    `"source": "sample"` into its payload.
    """

    SAMPLE = "sample"
    SUPPLIED = "supplied"


@dataclass(frozen=True)
class RiskModel:
    """
    The second-moment structure. Optional: a portfolio with holdings but no
    history admits only first-moment programs (exposure, budget, box constraints).

    `covariance` is stored in the periodicity it was estimated at. Annualization
    is a verifier-checked operation, never an implicit one.

    Provenance fields
    -----------------
    A risk model estimated from a return sample is physical, positive semidefinite
    by construction, and single-frequency. One supplied by a vendor or a desk is
    none of those guaranteed. These fields let a caller SAY what their numbers are,
    so the verifier can check the combination rather than assume it:

    `measure`         P for a historical covariance, Q for one implied from option
                      prices. Mixing measures across blocks is what MEASURE catches.
    `mu_measure`      measure of `expected_returns` when it differs from Sigma's.
                      None means "same as `measure`". A physical alpha with a
                      risk-neutral implied covariance is the motivating case.
    `mu_periodicity`  the frequency of `expected_returns` when it differs from the
                      covariance's. A daily vendor risk model paired with a monthly
                      alpha forecast is routine on a real desk, and is exactly the
                      mismatch the HORIZON gate exists to catch. None means "same
                      as `periodicity`".
    `origin`          SAMPLE (estimated here) or SUPPLIED (caller-provided). The
                      certificate narrative branches on this enum, never on free text.
    `source`          free-text provenance label ("barra_gem3", "desk_implied"),
                      recorded for audit. Does not control certificate wording.
    """

    asset_order: tuple[str, ...]
    covariance: tuple[tuple[float, ...], ...]
    expected_returns: Optional[tuple[float, ...]] = None
    periodicity: Periodicity = Periodicity.UNKNOWN
    return_convention: ReturnConvention = ReturnConvention.UNKNOWN
    n_observations: int = 0
    factor_loadings: Optional[tuple[tuple[float, ...], ...]] = None
    factor_names: tuple[str, ...] = ()
    measure: Measure = Measure.PHYSICAL
    mu_measure: Optional[Measure] = None
    mu_periodicity: Optional[Periodicity] = None
    origin: RiskModelOrigin = RiskModelOrigin.SAMPLE
    source: str = "sample"

    @property
    def n_assets(self) -> int:
        return len(self.asset_order)

    @property
    def mu_frequency(self) -> Periodicity:
        """Frequency of the expected-return block; defaults to the covariance's."""
        return self.mu_periodicity or self.periodicity

    @property
    def mu_measure_resolved(self) -> Measure:
        """Measure of the expected-return block; defaults to the covariance's."""
        return self.mu_measure if self.mu_measure is not None else self.measure


# ---------------------------------------------------------------------------
# Declared intent -- what the human said they wanted
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeclaredIntent:
    """
    A natural-language statement of objective or constraint, plus its Phi image.

    "long only", "keep tech under 30%", "maximize risk-adjusted return" all land
    here. `phrase` is the source text; `primitive` is the resolved statistical or
    algebraic object; `confidence` gates admission exactly as in the parent
    project -- only EXACT reaches the deterministic path.
    """

    phrase: str
    kind: str  # "objective" | "constraint"
    primitive: str = ""
    confidence: MappingConfidence = MappingConfidence.UNKNOWN
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


# ---------------------------------------------------------------------------
# Hazards -- the semantic traps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hazard:
    """
    A known place where the finance vocabulary and its statistical meaning
    disagree, or where a required convention is missing.

    A blocking hazard prevents admission; a non-blocking one is recorded on the
    certificate for audit.
    """

    code: str
    message: str
    blocking: bool = True
    subject: str = ""


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuralFingerprint:
    """Compact numeric summary, used for fast comparison and regression replay."""

    n_positions: int
    n_long: int
    n_short: int
    n_currencies: int
    n_asset_classes: int
    n_sectors: int
    has_risk_model: bool
    n_factors: int
    n_declared_constraints: int
    gross_exposure: float
    net_exposure: float
    concentration_hhi: float
    total_complexity: int


@dataclass(frozen=True)
class SourceInfo:
    name: str
    origin: str  # "csv" | "json" | "timeseries" | "text" | "synthetic"
    base_currency: str = "USD"
    as_of: str = ""
    notes: str = ""


# ---------------------------------------------------------------------------
# The blueprint
# ---------------------------------------------------------------------------


@dataclass
class PortfolioBlueprint:
    """
    Fully explicit, language-neutral description of a portfolio.

    Everything downstream -- checker, translator, verifier, tensor export -- reads
    only this object. Nothing downstream re-reads the source document. That is the
    the extractor is the trusted boundary, and it is crossed exactly once.
    """

    source: SourceInfo
    positions: list[Position] = field(default_factory=list)
    risk_model: Optional[RiskModel] = None
    declared: list[DeclaredIntent] = field(default_factory=list)
    hazards: list[Hazard] = field(default_factory=list)
    primitives: dict[str, MappingConfidence] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- derived quantities -------------------------------------------------

    @property
    def n_assets(self) -> int:
        return len(self.positions)

    @property
    def symbols(self) -> list[str]:
        return [p.symbol for p in self.positions]

    def gross_market_value(self) -> float:
        return sum(abs(p.market_value) for p in self.positions)

    def net_market_value(self) -> float:
        return sum(p.market_value for p in self.positions)

    def weights(self) -> dict[str, float]:
        """
        Net-market-value weights. Uses gross as the denominator so that long/short
        books do not divide by a near-zero net and produce exploding weights --
        a totality concern directly analogous to the `Nat.div` partiality note in
        the parent phi-table.
        """
        gross = self.gross_market_value()
        if gross == 0.0:
            return {p.symbol: 0.0 for p in self.positions}
        return {p.symbol: p.market_value / gross for p in self.positions}

    def exposure_by(self, attr: str) -> dict[str, float]:
        """Aggregate weight by 'primitive', 'sector', 'region', or 'currency'."""
        out: dict[str, float] = {}
        w = self.weights()
        for p in self.positions:
            key = getattr(p, attr, None) or "UNCLASSIFIED"
            out[str(key)] = out.get(str(key), 0.0) + w[p.symbol]
        return out

    def blocking_hazards(self) -> list[Hazard]:
        return [h for h in self.hazards if h.blocking]

    # -- fingerprint --------------------------------------------------------

    def fingerprint(self) -> StructuralFingerprint:
        w = self.weights()
        hhi = sum(x * x for x in w.values())
        return StructuralFingerprint(
            n_positions=len(self.positions),
            n_long=sum(1 for p in self.positions if p.market_value > 0),
            n_short=sum(1 for p in self.positions if p.market_value < 0),
            n_currencies=len({p.currency for p in self.positions}),
            n_asset_classes=len({p.primitive for p in self.positions if p.primitive}),
            n_sectors=len({p.sector for p in self.positions if p.sector}),
            has_risk_model=self.risk_model is not None,
            n_factors=len(self.risk_model.factor_names) if self.risk_model else 0,
            n_declared_constraints=sum(1 for d in self.declared if d.kind == "constraint"),
            gross_exposure=round(self.gross_market_value(), 6),
            net_exposure=round(self.net_market_value(), 6),
            concentration_hhi=round(hhi, 8),
            total_complexity=(
                len(self.positions) * 3
                + len(self.declared) * 5
                + (len(self.positions) ** 2 if self.risk_model else 0)
            ),
        )

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        def enc(o: Any) -> Any:
            if isinstance(o, Enum):
                return o.value
            if isinstance(o, dict):
                return {k: enc(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [enc(v) for v in o]
            return o

        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "source": asdict(self.source),
            "positions": [asdict(p) for p in self.positions],
            "risk_model": enc(asdict(self.risk_model)) if self.risk_model else None,
            "declared": [enc(asdict(x)) for x in self.declared],
            "hazards": [asdict(h) for h in self.hazards],
            "primitives": {k: v.value for k, v in self.primitives.items()},
            "derived": {
                "weights": self.weights(),
                "gross_market_value": self.gross_market_value(),
                "net_market_value": self.net_market_value(),
                "exposure_by_primitive": self.exposure_by("primitive"),
                "exposure_by_sector": self.exposure_by("sector"),
            },
            "structural_fingerprint": asdict(self.fingerprint()),
            "metadata": self.metadata,
        }
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def content_hash(self) -> str:
        """
        Stable hash over the semantic content. Two portfolios that differ only in
        position ordering or float noise below 1e-9 hash identically. Used to key
        certificates and training records.

        The risk model's numbers are part of the semantic content and are hashed:
        two books that differ only in their covariance matrices are different
        inputs, and a certificate keyed to this hash must not be transferable
        between them.
        """
        rm = self.risk_model
        core = {
            "positions": sorted(
                [
                    (
                        p.symbol,
                        _quantize(p.quantity),
                        _quantize(p.price),
                        p.currency,
                        p.raw_asset_class,
                        p.primitive,
                        p.sector or "",
                        p.region or "",
                        _quantize(p.fx_rate_to_base),
                    )
                    for p in self.positions
                ]
            ),
            "declared": sorted(
                [
                    (
                        d.phrase,
                        d.primitive,
                        d.kind,
                        d.confidence.value,
                        _canonical(d.params),
                        d.notes,
                    )
                    for d in self.declared
                ],
                key=repr,
            ),
            "hazards": sorted(
                [(h.code, h.message, h.blocking, h.subject) for h in self.hazards],
                key=repr,
            ),
            "primitives": sorted((k, v.value) for k, v in self.primitives.items()),
            "metadata": _canonical(self.metadata),
            "has_risk": rm is not None,
            "periodicity": rm.periodicity.value if rm else "",
            "convention": rm.return_convention.value if rm else "",
            "risk_measure": rm.measure.value if rm else "",
            "risk_mu_measure": (
                (rm.mu_measure.value if rm.mu_measure is not None else "") if rm else ""
            ),
            "risk_mu_periodicity": (
                (rm.mu_periodicity.value if rm.mu_periodicity is not None else "")
                if rm
                else ""
            ),
            "risk_origin": rm.origin.value if rm else "",
            "risk_source": rm.source if rm else "",
            "risk_asset_order": list(rm.asset_order) if rm else [],
            "risk_n_observations": rm.n_observations if rm else 0,
            "risk_covariance": (
                [[_quantize(v) for v in row] for row in rm.covariance] if rm else []
            ),
            "risk_expected_returns": (
                [_quantize(v) for v in rm.expected_returns]
                if rm and rm.expected_returns is not None
                else []
            ),
        }
        blob = json.dumps(core, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _canonical(value: Any) -> Any:
    """Stable JSON-compatible representation for hashes."""
    if isinstance(value, float):
        return _quantize(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value
