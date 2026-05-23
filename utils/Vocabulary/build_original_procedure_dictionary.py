#!/usr/bin/env python3
"""
Build our original procedure dictionary from UMLS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_original_umls_dictionary_common import collect_aliases_for_cuis
from build_original_umls_dictionary_common import collect_target_cuis
from build_original_umls_dictionary_common import write_dictionary
from build_original_umls_dictionary_common import write_manifest
from build_original_umls_dictionary_common import REPO_ROOT


DEFAULT_UMLS_ROOT = REPO_ROOT / "data/raw/2025AB-full"
DEFAULT_UMLS_VERSION = "2025AB"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/vocabulary/original/dict_Procedures.txt"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data/vocabulary/original/manifest_dict_Procedures.json"
DEFAULT_SEMANTIC_TYPES = (
    "Diagnostic Procedure",
    "Therapeutic or Preventive Procedure",
    "Laboratory Procedure",
    "Health Care Activity",
)


def build_dictionary(
    umls_root: Path,
    umls_version: str,
    output_path: Path,
    manifest_path: Path,
    force: bool,
    semantic_types: tuple[str, ...],
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    selected_cuis = collect_target_cuis(umls_root, semantic_types)
    alias_rows = collect_aliases_for_cuis(umls_root, selected_cuis)
    written_rows = write_dictionary(output_path, alias_rows)
    return write_manifest(
        manifest_path=manifest_path,
        source_root=umls_root,
        umls_version=umls_version,
        semantic_types=semantic_types,
        output_path=output_path,
        written_rows=written_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build procedure dictionary from UMLS.")
    parser.add_argument("--umls-root", default=str(DEFAULT_UMLS_ROOT))
    parser.add_argument("--umls-version", default=DEFAULT_UMLS_VERSION)
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--semantic-types", nargs="*", default=list(DEFAULT_SEMANTIC_TYPES))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = build_dictionary(
        umls_root=Path(args.umls_root),
        umls_version=args.umls_version,
        output_path=Path(args.output_path),
        manifest_path=Path(args.manifest_path),
        force=args.force,
        semantic_types=tuple(args.semantic_types),
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
