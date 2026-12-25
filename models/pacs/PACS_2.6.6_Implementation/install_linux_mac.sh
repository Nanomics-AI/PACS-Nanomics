#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PACS_PYTHON:-python3}"
"$PY" -c 'import sys; assert (3,10)<=sys.version_info[:2]< (3,14), "PACS requires Python 3.10–3.13"'
"$PY" -m venv .venv
shopt -s nullglob
w=(wheels/pacs_proteomics-*.whl)
if [[ ${#w[@]} -ne 1 ]]; then echo 'Expected exactly one bundled PACS wheel'; exit 1; fi
.venv/bin/python -m pip install "${w[0]}"
.venv/bin/python -m pip check
.venv/bin/pacs --version
printf 'Installation completed. See START_ZH.md.\n'
