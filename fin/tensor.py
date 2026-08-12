"""
Tensor export -- deterministic lowering of a verified Program to model-training form.

The Program AST is the canonical object; this module is one backend over it.
Nothing here decides anything semantic. If the encoding needs a fact, that fact
must already be in the Program.

Why a fixed schema matters more here than usual
-----------------------------------------------
The reason to do any of this is to train models on portfolio structure. That only
works if feature index k means the same thing in every record, forever. So the
schema is:

  * **declared once**, in SCHEMA below, with a version string;
  * **positionally frozen** -- new features append, never insert;
  * **hashed** into every record, so a record encoded under a different schema
    cannot be silently mixed into a training set.

Silent schema drift is to a training corpus what a wrong Phi entry is to a
translation: invisible, systematic, and fatal.

Only verified programs are exportable. A program that failed a gate is not training
data; it is a diagnostic. Exporting it would teach a model to reproduce the defect.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from fin.algebra import BinOp, Const, Dot, Norm, Program, Quad, Sense, Sqrt, Weights
from fin.ir import MappingConfidence, PortfolioBlueprint
from fin.phi_fin import PhiFin
from fin.verifier import Certificate

SCHEMA_VERSION = "fin-tensor-1.1.0"

# Positionally frozen. Append only.
SCHEMA: tuple[str, ...] = (
    # --- structure (0-7) ---
    "n_assets",
    "n_long",
    "n_short",
    "n_currencies",
    "n_asset_classes",
    "n_sectors",
    "has_risk_model",
    "n_constraints",
    # --- exposure (8-15) ---
    "gross_exposure_norm",
    "net_exposure_norm",
    "concentration_hhi",
    "effective_n",
    "max_abs_weight",
    "weight_entropy",
    "long_weight",
    "short_weight",
    # --- risk (16-23) ---
    "portfolio_variance",
    "portfolio_volatility",
    "mean_asset_variance",
    "mean_pairwise_correlation",
    "diversification_ratio",
    "condition_number_log",
    "n_observations_log",
    "obs_per_asset",
    # --- program shape (24-33) ---
    "objective_is_minimize",
    "objective_is_quadratic",
    "objective_is_linear",
    "objective_is_ratio",
    "has_budget",
    "has_long_only",
    "has_position_cap",
    "has_group_constraint",
    "has_turnover",
    "n_assumptions",
    # --- provenance quality (34-39) ---
    "n_partial_mappings",
    "n_nonblocking_hazards",
    "all_gates_passed",
    "psd_is_strict",
    "feasibility_checked",
    "degraded_admission",
)


def schema_hash() -> str:
    return hashlib.sha256(("|".join(SCHEMA) + SCHEMA_VERSION).encode()).hexdigest()[:16]


@dataclass
class TensorRecord:
    """One training record. `features` is positionally aligned with SCHEMA."""

    features: list[float]
    schema_version: str = SCHEMA_VERSION
    schema_hash: str = field(default_factory=schema_hash)
    program_hash: str = ""
    blueprint_hash: str = ""
    asset_order: tuple[str, ...] = ()
    targets: dict[str, float] = field(default_factory=dict)
    dense: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
            "program_hash": self.program_hash,
            "blueprint_hash": self.blueprint_hash,
            "asset_order": list(self.asset_order),
            "features": self.features,
            "feature_names": list(SCHEMA),
            "targets": self.targets,
            "dense": self.dense,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    def named(self) -> dict[str, float]:
        return dict(zip(SCHEMA, self.features))


class TensorExporter:
    """
    Program + Certificate -> TensorRecord.

    `include_dense` additionally emits the variable-length blocks (w, mu, Sigma)
    which most sequence or graph models want. They are kept separate from the
    fixed feature vector because their length varies with n, and mixing
    variable-length data into a positional schema is exactly how schemas rot.
    """

    def export(
        self,
        prog: Program,
        cert: Certificate,
        bp: Optional[PortfolioBlueprint] = None,
        *,
        include_dense: bool = True,
        require_verified: bool = True,
    ) -> TensorRecord:
        # Identity binding comes first and is unconditional: the certificate must
        # be about THIS program. A stale certificate paired with a mutated program
        # (different Sigma, different constraints) would otherwise export numbers
        # that were never verified, under a hash that says they were.
        actual = prog.content_hash()
        if cert.program_hash != actual:
            raise ValueError(
                f"certificate/program mismatch: certificate was issued for program "
                f"{cert.program_hash} but this program hashes to {actual}. The program "
                f"was modified after verification (or the certificate belongs to a "
                f"different program); re-verify before exporting."
            )
        if bp is not None:
            if not cert.blueprint_hash:
                raise ValueError(
                    "certificate has no blueprint hash; refusing to mix a blueprint with "
                    "a certificate that cannot bind it. Re-verify with the blueprint."
                )
            bp_actual = bp.content_hash()
            if cert.blueprint_hash != bp_actual:
                raise ValueError(
                    f"certificate/blueprint mismatch: certificate was issued for "
                    f"blueprint {cert.blueprint_hash} but this blueprint hashes to "
                    f"{bp_actual}. Re-run the pipeline on the current blueprint."
                )

        if require_verified and not cert.verified:
            failed = ", ".join(g.code for g in cert.failures())
            raise ValueError(
                f"refusing to export an unverified program (failed gates: {failed}). "
                f"An unverified program is a diagnostic, not training data -- exporting "
                f"it teaches a model to reproduce the defect. Pass require_verified=False "
                f"only to build a deliberately-labelled negative set."
            )

        f: list[float] = [0.0] * len(SCHEMA)
        idx = {name: i for i, name in enumerate(SCHEMA)}

        def put(name: str, v: float) -> None:
            f[idx[name]] = float(v)

        n = prog.n_assets
        w = prog.param_values.get("w_current", [0.0] * n)
        S = prog.param_values.get("Sigma")
        m = prog.param_values.get("mu")

        # --- structure -----------------------------------------------------
        put("n_assets", n)
        put("n_long", sum(1 for x in w if x > 0))
        put("n_short", sum(1 for x in w if x < 0))
        put("n_constraints", len(prog.constraints))
        put("has_risk_model", 1.0 if S is not None else 0.0)
        if bp is not None:
            fp = bp.fingerprint()
            put("n_currencies", fp.n_currencies)
            put("n_asset_classes", fp.n_asset_classes)
            put("n_sectors", fp.n_sectors)
            put("n_nonblocking_hazards", sum(1 for h in bp.hazards if not h.blocking))
            put(
                "n_partial_mappings",
                sum(
                    1
                    for position in bp.positions
                    if (entry := PhiFin.asset(position.raw_asset_class)) is not None
                    and entry.confidence == MappingConfidence.PARTIAL
                ),
            )

        # --- exposure ------------------------------------------------------
        gross = sum(abs(x) for x in w)
        net = sum(w)
        hhi = sum(x * x for x in w)
        put("gross_exposure_norm", gross)
        put("net_exposure_norm", net)
        put("concentration_hhi", hhi)
        put("effective_n", 1.0 / hhi if hhi > 0 else 0.0)
        put("max_abs_weight", max((abs(x) for x in w), default=0.0))
        put("weight_entropy", _entropy([abs(x) for x in w]))
        put("long_weight", sum(x for x in w if x > 0))
        put("short_weight", sum(x for x in w if x < 0))

        # --- risk ----------------------------------------------------------
        if S is not None:
            pvar = _quad(w, S)
            put("portfolio_variance", pvar)
            put("portfolio_volatility", math.sqrt(max(pvar, 0.0)))
            diag = [S[i][i] for i in range(len(S))]
            put("mean_asset_variance", sum(diag) / len(diag) if diag else 0.0)
            put("mean_pairwise_correlation", _mean_corr(S))
            put("diversification_ratio", _diversification_ratio(w, S))
            put("condition_number_log", _log_condition_estimate(S))
            if bp is not None and bp.risk_model is not None:
                nobs = bp.risk_model.n_observations
                put("n_observations_log", math.log1p(nobs))
                put("obs_per_asset", nobs / n if n else 0.0)
        del m

        # --- program shape ---------------------------------------------------
        obj = prog.objective
        if obj is not None:
            put("objective_is_minimize", 1.0 if obj.sense == Sense.MINIMIZE else 0.0)
            put("objective_is_quadratic", 1.0 if _contains(obj.expr, Quad) else 0.0)
            put("objective_is_linear", 1.0 if isinstance(obj.expr, Dot) else 0.0)
            put(
                "objective_is_ratio",
                1.0 if isinstance(obj.expr, BinOp) and _contains(obj.expr, Sqrt) else 0.0,
            )
        labels = {c.label for c in prog.constraints}
        put("has_budget", 1.0 if "budget" in labels else 0.0)
        put("has_long_only", 1.0 if "long_only" in labels else 0.0)
        put("has_position_cap", 1.0 if "position_cap" in labels else 0.0)
        put("has_group_constraint", 1.0 if any(l.endswith(("_cap", "_floor")) for l in labels) else 0.0)
        put("has_turnover", 1.0 if "turnover" in labels else 0.0)
        put("n_assumptions", len(prog.assumptions))

        # --- provenance quality ----------------------------------------------
        put("all_gates_passed", 1.0 if cert.verified else 0.0)
        psd = next((g for g in cert.gates if g.code == "PSD"), None)
        put("psd_is_strict", 1.0 if psd and "positive definite" in psd.detail else 0.0)
        put("feasibility_checked", 1.0 if any(g.code == "FEAS" for g in cert.gates) else 0.0)
        put("degraded_admission", 1.0 if prog.metadata.get("verdict") == "degraded" else 0.0)

        rec = TensorRecord(
            features=f,
            program_hash=prog.content_hash(),
            blueprint_hash=cert.blueprint_hash,
            asset_order=prog.asset_order,
        )

        if include_dense:
            rec.dense = {
                "w_current": list(w),
                "mu": list(prog.param_values.get("mu", [])),
                "Sigma": [list(r) for r in (S or [])],
                "constraint_matrix": _constraint_matrix(prog),
                "program_ast": prog.to_dict(),
            }
        return rec


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def _quad(w: list[float], S: list[list[float]]) -> float:
    n = min(len(w), len(S))
    return sum(w[i] * S[i][j] * w[j] for i in range(n) for j in range(n))


def _entropy(x: list[float]) -> float:
    t = sum(x)
    if t <= 0:
        return 0.0
    p = [v / t for v in x if v > 0]
    return -sum(v * math.log(v) for v in p)


def _mean_corr(S: list[list[float]]) -> float:
    n = len(S)
    vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = math.sqrt(max(S[i][i], 0.0) * max(S[j][j], 0.0))
            if d > 0:
                vals.append(S[i][j] / d)
    return sum(vals) / len(vals) if vals else 0.0


def _diversification_ratio(w: list[float], S: list[list[float]]) -> float:
    """Weighted average asset vol divided by portfolio vol. 1.0 = no diversification."""
    n = min(len(w), len(S))
    num = sum(abs(w[i]) * math.sqrt(max(S[i][i], 0.0)) for i in range(n))
    den = math.sqrt(max(_quad(w, S), 0.0))
    return num / den if den > 1e-15 else 0.0


def _log_condition_estimate(S: list[list[float]]) -> float:
    """
    Cheap conditioning proxy: log10(max diag / min positive diag).

    A true condition number needs an eigen-decomposition. This proxy is monotone in
    the quantity that actually matters for a training feature -- how badly scaled
    the covariance is -- and is exact for diagonal matrices. Labelled honestly.
    """
    diag = [S[i][i] for i in range(len(S))]
    pos = [d for d in diag if d > 0]
    if not pos:
        return 0.0
    return math.log10(max(pos) / min(pos)) if min(pos) > 0 else 0.0


def _constraint_matrix(prog: Program) -> dict[str, Any]:
    """
    Linear constraints as (A, sense, b) with A rows aligned to asset_order.

    Box constraints on w expand to n rows so that a downstream model sees a uniform
    representation rather than having to special-case them.
    """
    n = prog.n_assets
    A: list[list[float]] = []
    sense: list[str] = []
    b: list[float] = []
    labels: list[str] = []
    nonlinear: list[str] = []

    for c in prog.constraints:
        if not isinstance(c.rhs, Const):
            continue
        if isinstance(c.expr, Dot):
            left = c.expr.left
            vec = prog.param_values.get(getattr(left, "name", ""), None)
            if vec is None or len(vec) != n:
                continue
            A.append([float(v) for v in vec])
            sense.append(c.rel.value)
            b.append(c.rhs.value)
            labels.append(c.label)
        elif isinstance(c.expr, Weights):
            for i in range(n):
                row = [0.0] * n
                row[i] = 1.0
                A.append(row)
                sense.append(c.rel.value)
                b.append(c.rhs.value)
                labels.append(f"{c.label}[{i}]")
        elif isinstance(c.expr, Norm):
            # L1 turnover is not linear; it must not shift labels away from
            # their corresponding dense rows.
            nonlinear.append(f"{c.label}(nonlinear:L1)")
    return {"A": A, "sense": sense, "b": b, "labels": labels, "nonlinear": nonlinear}


def _contains(e: Any, cls: type) -> bool:
    if isinstance(e, cls):
        return True
    for attr in ("left", "right", "inner", "matrix", "vector", "expr"):
        sub = getattr(e, attr, None)
        if sub is not None and _contains(sub, cls):
            return True
    return False


def export(
    prog: Program,
    cert: Certificate,
    bp: Optional[PortfolioBlueprint] = None,
    *,
    include_dense: bool = True,
    require_verified: bool = True,
) -> TensorRecord:
    return TensorExporter().export(
        prog, cert, bp, include_dense=include_dense, require_verified=require_verified
    )
