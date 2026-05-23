#!/usr/bin/env bash
set -euo pipefail

# Build resumable embedding parquet datasets from the retrieval PostgreSQL database.
#
# Default:
# - local_fuscc only
# - repo-local models/bge-m3
# - build both:
#   - trial split-field embeddings
#   - criterion embeddings
# - write parquet datasets that can resume safely
#
# Optional environment variables:
# - PYTHON_BIN
# - ENABLE_PUBLIC=1 allows SOURCE_FILTER=public|all
# - FORCE_FLAG=1
# - SOURCE_FILTER=local_fuscc|public|all
# - LIMIT=100
# - MODEL_NAME=/path/to/local/model
# - DEVICE=auto|cpu|cuda
# - DTYPE=auto|fp32|fp16|bf16
# - TRIAL_BATCH_SIZE=16
# - CRITERIA_BATCH_SIZE=32

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE_FLAG="${FORCE_FLAG:-0}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
SOURCE_FILTER="${SOURCE_FILTER:-local_fuscc}"
LIMIT="${LIMIT:-}"
MODEL_NAME="${MODEL_NAME:-$ROOT_DIR/models/bge-m3}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-auto}"
TRIAL_BATCH_SIZE="${TRIAL_BATCH_SIZE:-16}"
CRITERIA_BATCH_SIZE="${CRITERIA_BATCH_SIZE:-32}"

if [[ "$SOURCE_FILTER" == "public" || "$SOURCE_FILTER" == "all" ]]; then
  if [[ "$ENABLE_PUBLIC" != "1" ]]; then
    echo "Public trial embeddings are optional and disabled by default. Set ENABLE_PUBLIC=1 to use SOURCE_FILTER=$SOURCE_FILTER." >&2
    exit 2
  fi
fi

echo "[1/1] Building embedding parquet datasets (source=${SOURCE_FILTER}, trial split-fields + criteria)"

ARGS=(
  --model-name "$MODEL_NAME"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --trial-batch-size "$TRIAL_BATCH_SIZE"
  --criteria-batch-size "$CRITERIA_BATCH_SIZE"
)

ARGS+=(--source "$SOURCE_FILTER")

if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

if [[ "$FORCE_FLAG" == "1" ]]; then
  ARGS+=(--force)
fi

"$PYTHON_BIN" utils/Database/build_embedding_parquet.py "${ARGS[@]}"
