#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"
DEFAULT_PUBLIC_DB="${ROOT_DIR}/data/public/trials_public_standard.sqlite"
DEFAULT_CACHE_DB="${ROOT_DIR}/data/public/site_geocode_cache.sqlite"
DEFAULT_OVERRIDES="${ROOT_DIR}/data/public/site_geocode_manual_overrides.csv"
DEFAULT_FAILURES="${ROOT_DIR}/tmp/public_site_geocode_failures.csv"

if [[ "${ENABLE_PUBLIC}" != "1" ]]; then
  cat >&2 <<'EOF'
Public site geocoding is disabled by default.

This is only needed for the optional ClinicalTrials.gov reproducibility path.
To run it explicitly:
  ENABLE_PUBLIC=1 bash scripts/09_build_public_site_geocode_cache.sh
EOF
  exit 2
fi

exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/build_public_site_geocode_cache.py" \
  --public-db "${DEFAULT_PUBLIC_DB}" \
  --cache-db "${DEFAULT_CACHE_DB}" \
  --overrides-csv "${DEFAULT_OVERRIDES}" \
  --failures-csv "${DEFAULT_FAILURES}" \
  "$@"
