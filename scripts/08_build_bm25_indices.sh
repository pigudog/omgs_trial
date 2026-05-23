#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
SOURCE_FILTER="${SOURCE_FILTER:-local_fuscc}"
FORCE_FLAG="${FORCE_FLAG:-0}"
HIDE_PROGRESS="${HIDE_PROGRESS:-0}"

if [[ "${SOURCE_FILTER}" == "public" || "${SOURCE_FILTER}" == "all" ]]; then
  if [[ "${ENABLE_PUBLIC}" != "1" ]]; then
    echo "Public BM25 indices are optional and disabled by default. Set ENABLE_PUBLIC=1 to use SOURCE_FILTER=${SOURCE_FILTER}." >&2
    exit 2
  fi
fi

CMD=(
  "${PYTHON_BIN}"
  "${ROOT_DIR}/utils/Retrieval/build_bm25_indices.py"
  "--source" "${SOURCE_FILTER}"
)

if [[ "${FORCE_FLAG}" == "1" ]]; then
  CMD+=("--force")
fi
if [[ "${HIDE_PROGRESS}" == "1" ]]; then
  CMD+=("--hide-progress")
fi

echo "[1/1] Building bm25 indices (source=${SOURCE_FILTER})"
"${CMD[@]}"
