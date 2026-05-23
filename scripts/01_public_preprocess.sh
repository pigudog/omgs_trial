#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Public preprocessing wrapper.
#
# Purpose:
# - provide one bash entrypoint for the whole `public` data path
# - make it easy to run inside a conda environment
# - skip work that has already been completed
#
# Steps:
# 1. download raw ClinicalTrials.gov API v2 page dumps
# 2. build standard public exports under `data/public/`
#
# Default behavior:
# - completed downloads are skipped
# - existing derived outputs are skipped
#
# Optional environment variables:
# - PYTHON_BIN: python executable to use
# - ENABLE_PUBLIC=1: explicitly enable this optional public reproducibility path
# - FORCE_FLAG=1: rebuild derived outputs
# - SMOKE_PAGES=5: optional smoke run on only the first N pages

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
FORCE_FLAG="${FORCE_FLAG:-0}"
SMOKE_PAGES="${SMOKE_PAGES:-}"

if [[ "$ENABLE_PUBLIC" != "1" ]]; then
  cat >&2 <<'EOF'
Public trial preprocessing is disabled by default.

This repository's primary trial path is local_fuscc / user-owned institutional
trial data. The ClinicalTrials.gov path is an optional public reproducibility
add-on for reviewers and users who cannot obtain or disclose an institutional
clinical-trial inventory.

To run it explicitly:
  ENABLE_PUBLIC=1 bash scripts/01_public_preprocess.sh
EOF
  exit 2
fi

DOWNLOAD_ARGS=()
SIMPLIFY_ARGS=()
EXPORT_ARGS=()

if [[ "$FORCE_FLAG" == "1" ]]; then
  EXPORT_ARGS+=(--force)
fi

if [[ -n "$SMOKE_PAGES" ]]; then
  DOWNLOAD_ARGS+=(--max-pages "$SMOKE_PAGES")
  EXPORT_ARGS+=(--max-pages "$SMOKE_PAGES")
fi

echo "[1/2] Downloading ClinicalTrials.gov API v2 pages"
"$PYTHON_BIN" utils/Preprocessor/download_ctgov_full_json.py "${DOWNLOAD_ARGS[@]}"

echo "[2/2] Building standard public exports (json/csv/parquet/sqlite)"
"$PYTHON_BIN" utils/Preprocessor/build_public_standard_exports.py "${EXPORT_ARGS[@]}"
