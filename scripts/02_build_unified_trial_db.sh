#!/usr/bin/env bash
set -euo pipefail

# Build one unified PostgreSQL retrieval database from standardized trial exports.
#
# Inputs:
# - default: data/fuscc_local/trials_fuscc_local_standard.json
# - optional public add-on: data/public/trials_public_standard.json
#
# Outputs:
# - PostgreSQL tables: trials / criteria / metadata
# - data/unified/manifest_retrieval.json
#
# Default behavior:
# - local_fuscc only
# - public/all requires ENABLE_PUBLIC=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE_FLAG="${FORCE_FLAG:-0}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
if [[ -n "${SOURCE_FILTER:-}" ]]; then
  SOURCE_MODE="$SOURCE_FILTER"
else
  SOURCE_MODE="local_fuscc"
fi

if [[ "$SOURCE_MODE" == "public" || "$SOURCE_MODE" == "all" ]]; then
  if [[ "$ENABLE_PUBLIC" != "1" ]]; then
    echo "Public trial data is optional and disabled by default. Set ENABLE_PUBLIC=1 to use SOURCE_FILTER=$SOURCE_MODE." >&2
    exit 2
  fi
fi

echo "[1/1] Building trial database in PostgreSQL (source=${SOURCE_MODE})"

ARGS=(--source "$SOURCE_MODE")
if [[ "$FORCE_FLAG" == "1" ]]; then
  ARGS+=(--force)
fi

"$PYTHON_BIN" utils/Database/build_unified_trial_db.py "${ARGS[@]}"
