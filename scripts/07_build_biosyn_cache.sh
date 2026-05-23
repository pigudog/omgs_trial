#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
FORCE_FLAG="${FORCE_FLAG:-0}"
USE_CUDA="${USE_CUDA:-0}"

DICTIONARY_DIR="${DICTIONARY_DIR:-$ROOT_DIR/data/vocabulary/biosyn_ready}"
CACHE_DIR="${CACHE_DIR:-$ROOT_DIR/data/vocabulary/biosyn_cache}"
MANIFEST_PATH="${MANIFEST_PATH:-$CACHE_DIR/manifest_biosyn_cache.json}"
CATEGORIES="${CATEGORIES:-disease gene drug}"

BUILD_CMD=(
  "$PYTHON_BIN"
  "$ROOT_DIR/utils/Vocabulary/build_biosyn_cache.py"
  --dictionary-dir "$DICTIONARY_DIR"
  --cache-dir "$CACHE_DIR"
  --manifest-path "$MANIFEST_PATH"
  --categories
)

# shellcheck disable=SC2206
CATEGORY_ARRAY=($CATEGORIES)
BUILD_CMD+=("${CATEGORY_ARRAY[@]}")

if [[ "$USE_CUDA" == "1" ]]; then
  BUILD_CMD+=(--use-cuda)
fi

if [[ "$FORCE_FLAG" == "1" ]]; then
  BUILD_CMD+=(--force)
fi

"${BUILD_CMD[@]}"
