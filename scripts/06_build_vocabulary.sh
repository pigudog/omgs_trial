#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
FORCE_FLAG="${FORCE_FLAG:-0}"
GENE_TAX_IDS="${GENE_TAX_IDS:-9606}"

GENE_URL="${GENE_URL:-https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz}"
DISEASE_URL="${DISEASE_URL:-https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/mesh_browser/desc2026.xml}"
DISEASE_CTD_URL="${DISEASE_CTD_URL:-https://ctdbase.org/reports/CTD_diseases.tsv.gz}"
CHEMICAL_URL="${CHEMICAL_URL:-https://ftp.ebi.ac.uk/pub/databases/chebi/ontology/chebi.obo}"
CHEMICAL_CTD_URL="${CHEMICAL_CTD_URL:-https://ctdbase.org/reports/CTD_chemicals.tsv.gz}"
SPECIES_URL="${SPECIES_URL:-https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz}"
CELLLINE_URL="${CELLLINE_URL:-https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt}"
CELLTYPE_URL="${CELLTYPE_URL:-https://github.com/obophenotype/cell-ontology/releases/latest/download/cl.obo}"
UMLS_ROOT="${UMLS_ROOT:-$ROOT_DIR/data/raw/2025AB-full}"
UMLS_VERSION="${UMLS_VERSION:-2025AB}"
ENABLE_PROCEDURE="${ENABLE_PROCEDURE:-1}"
ENABLE_SIGN_SYMPTOM="${ENABLE_SIGN_SYMPTOM:-1}"

CACHE_DIR="${CACHE_DIR:-$ROOT_DIR/data/vocabulary/download_cache}"
ORIGINAL_DIR="${ORIGINAL_DIR:-$ROOT_DIR/data/vocabulary/original}"
STRUCTURED_DIR="${STRUCTURED_DIR:-$ROOT_DIR/data/vocabulary/structured}"
BIOSYN_DIR="${BIOSYN_DIR:-$ROOT_DIR/data/vocabulary/biosyn_ready}"
PIPELINE_MANIFEST="${PIPELINE_MANIFEST:-$ROOT_DIR/data/vocabulary/manifest_vocabulary_pipeline.json}"

BUILD_PIPELINE_CMD=(
  "$PYTHON_BIN"
  "$ROOT_DIR/utils/Vocabulary/build_vocabulary_pipeline.py"
  --gene-url "$GENE_URL"
  --disease-url "$DISEASE_URL"
  --disease-ctd-url "$DISEASE_CTD_URL"
  --chemical-url "$CHEMICAL_URL"
  --chemical-ctd-url "$CHEMICAL_CTD_URL"
  --species-url "$SPECIES_URL"
  --cellline-url "$CELLLINE_URL"
  --celltype-url "$CELLTYPE_URL"
  --umls-root "$UMLS_ROOT"
  --umls-version "$UMLS_VERSION"
  --cache-dir "$CACHE_DIR"
  --original-dir "$ORIGINAL_DIR"
  --structured-dir "$STRUCTURED_DIR"
  --biosyn-dir "$BIOSYN_DIR"
  --manifest-path "$PIPELINE_MANIFEST"
)

if [[ "$FORCE_FLAG" == "1" ]]; then
  BUILD_PIPELINE_CMD+=(--force)
fi

if [[ -n "${GENE_TAX_IDS:-}" ]]; then
  # shellcheck disable=SC2206
  GENE_TAX_ID_ARRAY=($GENE_TAX_IDS)
  BUILD_PIPELINE_CMD+=(--gene-tax-ids "${GENE_TAX_ID_ARRAY[@]}")
fi

if [[ -n "${DISEASE_TREE_PREFIXES:-}" ]]; then
  # shellcheck disable=SC2206
  DISEASE_TREE_PREFIX_ARRAY=($DISEASE_TREE_PREFIXES)
  BUILD_PIPELINE_CMD+=(--disease-tree-prefixes "${DISEASE_TREE_PREFIX_ARRAY[@]}")
fi

if [[ "$ENABLE_PROCEDURE" == "0" ]]; then
  BUILD_PIPELINE_CMD+=(--disable-procedure)
else
  BUILD_PIPELINE_CMD+=(--enable-procedure)
fi

if [[ "$ENABLE_SIGN_SYMPTOM" == "0" ]]; then
  BUILD_PIPELINE_CMD+=(--disable-sign-symptom)
else
  BUILD_PIPELINE_CMD+=(--enable-sign-symptom)
fi

"${BUILD_PIPELINE_CMD[@]}"
