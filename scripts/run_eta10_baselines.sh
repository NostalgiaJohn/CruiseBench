#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ETA_PERCENT=10 bash "${SCRIPT_DIR}/run_baseline_grid.sh" "$@"
