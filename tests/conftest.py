"""
Shared pytest configuration.

The autouse fixture below is the important part: it checks the phi table and the
estimator registry after EVERY test in the suite. Both are module-level mutable
state, and a test that mutates one without restoring it would corrupt every test
that runs after it -- surfacing as an unrelated failure elsewhere, or worse, as a
test that starts passing for the wrong reason.

`fin/audit.py::blast_radius` mutates phi deliberately, which is legitimate. The
risk is not that function; it is the next one someone writes.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fin.phi_fin as _phi_fin  # noqa: E402
import fin.stats as _fin_stats  # noqa: E402


def _registry_fingerprint() -> str:
    """
    Hash of the estimator registry.

    Included alongside phi because `fin/stats.py` rewrites every entry at import
    time to attach measures, and rebuilds the surface index against the replaced
    objects. A test that re-ran that block, or mutated an Estimator in place, would
    leave lookups pointing at stale objects -- silently returning untagged
    estimators and defeating the MEASURE gate.
    """
    payload = sorted(
        (name, e.measure.value, e.dim.value, e.scaling.value, tuple(e.surfaces))
        for name, e in _fin_stats.REGISTRY.items()
    )
    return hashlib.sha256(json.dumps(payload, default=str).encode()).hexdigest()[:16]


@pytest.fixture(autouse=True)
def _global_state_is_restored():
    """
    Autouse guard: fails any test that leaves phi or the estimator registry mutated.

    Runs for every test with no opt-in, because a guard you have to remember to
    apply is a guard that will be forgotten exactly where it matters.
    """
    phi_before = _phi_fin.PhiFin.fingerprint()
    reg_before = _registry_fingerprint()

    yield

    phi_after = _phi_fin.PhiFin.fingerprint()
    reg_after = _registry_fingerprint()

    assert phi_after == phi_before, (
        f"This test mutated the phi table and did not restore it "
        f"({phi_before} -> {phi_after}). Phi is the trusted base: a leaked mutation "
        f"means every later result in this process was computed against a different "
        f"table than the one that was audited. Use "
        f"`fin.phi_fin.phi_override(...)` as a context manager instead of editing "
        f"PhiFin.ASSET_MAP directly."
    )
    assert reg_after == reg_before, (
        f"This test mutated the estimator registry and did not restore it "
        f"({reg_before} -> {reg_after}). Lookups would point at stale objects and "
        f"silently return untagged estimators, defeating the MEASURE gate."
    )
