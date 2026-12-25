#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec "$ROOT/.venv/bin/python" "$ROOT/pacs_app/tools/validate_deployment.py" --baseline "$ROOT/baselines/PACS_2.0/run_pacs.py" "$@"
