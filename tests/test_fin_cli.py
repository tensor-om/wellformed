"""
Smoke tests for the CLI entry points.

The CLI had no coverage, and that is exactly how a real bug shipped: the `audit`
subcommand's default path referenced `PhiFin` while a conditionally-executed local
import shadowed the module-level one, so `fin_translate.py audit` crashed with
UnboundLocalError unless `--cfi` was passed. These tests exercise each audit path so
that regression cannot return unseen.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fin_translate  # noqa: E402


def _run(argv: list[str]) -> int:
    old = sys.argv
    sys.argv = ["fin_translate", *argv]
    try:
        return fin_translate.main()
    finally:
        sys.argv = old


def test_audit_default_path_does_not_crash(capsys):
    """The regression: plain `audit` reaches PhiFin.coverage() and must not raise."""
    rc = _run(["audit"])
    assert rc == 0
    assert "Phi table audit" in capsys.readouterr().out


def test_audit_cfi_path_runs(capsys):
    rc = _run(["audit", "--cfi"])
    assert rc == 0
    assert "ISO 10962" in capsys.readouterr().out


def test_audit_signoff_status_runs(capsys):
    rc = _run(["audit", "--signoff-status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "signed off" in out


def test_stats_and_schema_run(capsys):
    assert _run(["stats"]) == 0
    assert _run(["schema"]) == 0
