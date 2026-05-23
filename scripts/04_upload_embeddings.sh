#!/usr/bin/env bash
set -euo pipefail

# Upload prepared embedding parquet datasets into the retrieval PostgreSQL database.
#
# Default:
# - local_fuscc only
# - upload both:
#   - trial split-field embeddings
#   - criterion embeddings
#
# Optional environment variables:
# - PYTHON_BIN
# - ENABLE_PUBLIC=1 allows SOURCE_FILTER=public|all
# - FORCE_FLAG=1
# - SOURCE_FILTER=local_fuscc|public|all
# - LIMIT=100

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE_FLAG="${FORCE_FLAG:-0}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
SOURCE_FILTER="${SOURCE_FILTER:-local_fuscc}"
LIMIT="${LIMIT:-}"

if [[ "$SOURCE_FILTER" == "public" || "$SOURCE_FILTER" == "all" ]]; then
  if [[ "$ENABLE_PUBLIC" != "1" ]]; then
    echo "Public trial embedding upload is optional and disabled by default. Set ENABLE_PUBLIC=1 to use SOURCE_FILTER=$SOURCE_FILTER." >&2
    exit 2
  fi
fi

echo "[1/1] Uploading embedding parquet datasets to PostgreSQL (source=${SOURCE_FILTER})"

ARGS=(--source "$SOURCE_FILTER")

if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

if [[ "$FORCE_FLAG" == "1" ]]; then
  ARGS+=(--force)
fi

"$PYTHON_BIN" utils/Database/upload_embedding_parquet.py "${ARGS[@]}"
