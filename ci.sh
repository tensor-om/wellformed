#!/bin/sh
# The CI gate. All three must pass before a change lands (README "Commands").
# The replay baseline is re-blessed only as a deliberate act with the diff read.
set -e
cd "$(dirname "$0")"

echo "== pytest =="
python3 -m pytest tests/ -q

echo "== mypy (strict via pyproject) =="
python3 -m mypy fin fin_translate.py

echo "== replay =="
python3 benchmarks/fin_replay.py replay

echo "== installed CLI smoke =="
INSTALL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wellformed-ci.XXXXXX")"
python3 -m pip install . --target "$INSTALL_DIR" >/dev/null
PYTHONPATH="$INSTALL_DIR" "$INSTALL_DIR/bin/fin-translate" --help >/dev/null
PYTHONPATH="$INSTALL_DIR" "$INSTALL_DIR/bin/fin-translate" corpus --out "$INSTALL_DIR/corpus" >/dev/null

echo "CI GATE PASS"
