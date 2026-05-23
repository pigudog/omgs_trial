#!/usr/bin/env bash
set -euo pipefail

# Build the reproducible local_fuscc lexical lexicon.
#
# Default behavior:
# - input: data/fuscc_local/trials_fuscc_local_standard.json
# - output: data/lexicon/local_fuscc_lexicon.json
# - backend: azure_gpt51
# - model: gpt-5.1
# - device: auto (used by local_qwen only)
#
# Useful overrides:
# - PYTHON_BIN=/path/to/python
# - BACKEND=azure_gpt51|local_qwen
# - MODEL_NAME=/path/to/model
# - DEVICE=cpu
# - OUTPUT_JSON=data/lexicon/local_fuscc_lexicon.preview.json
# - MAX_CONCEPTS_PER_CATEGORY=4
# - FORCE_FLAG=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
INPUT_JSON="${INPUT_JSON:-$ROOT_DIR/data/fuscc_local/trials_fuscc_local_standard.json}"
OUTPUT_JSON="${OUTPUT_JSON:-$ROOT_DIR/data/lexicon/local_fuscc_lexicon.json}"
BACKEND="${BACKEND:-azure_gpt51}"
MODEL_NAME="${MODEL_NAME:-gpt-5.1}"
DEVICE="${DEVICE:-auto}"
MAX_CONCEPTS_PER_CATEGORY="${MAX_CONCEPTS_PER_CATEGORY:-}"
FORCE_FLAG="${FORCE_FLAG:-0}"

CMD=(
  "$PYTHON_BIN"
  "$ROOT_DIR/utils/Lexicon/build_local_fuscc_lexicon.py"
  --input-json "$INPUT_JSON"
  --output-json "$OUTPUT_JSON"
  --backend "$BACKEND"
  --model-name "$MODEL_NAME"
  --device "$DEVICE"
)

if [[ -n "$MAX_CONCEPTS_PER_CATEGORY" ]]; then
  CMD+=(--max-concepts-per-category "$MAX_CONCEPTS_PER_CATEGORY")
fi

if [[ "$FORCE_FLAG" == "1" ]]; then
  CMD+=(--force)
fi

echo "[1/1] Building local_fuscc lexical lexicon"
"${CMD[@]}"
