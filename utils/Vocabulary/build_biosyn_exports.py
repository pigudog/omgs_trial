#!/usr/bin/env python3
"""
Export BioSyn-ready dictionaries from our `dict_*.txt` files.

Input format:
    ID1,ID2||alias1|alias2|alias3

BioSyn-ready output format:
    canonical_id||alias

Notes:
    - BioSyn expects one alias per line.
    - If an input line has multiple IDs, this exporter uses the first ID as
      the canonical concept ID for BioSyn output.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = REPO_ROOT / "data/vocabulary/original"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data/vocabulary/biosyn_ready"

DICT_CATEGORY_MAP: dict[str, str] = {
    "dict_Disease.txt": "disease",
    "dict_Gene.txt": "gene",
    "dict_ChemicalsDrugs.txt": "drug",
    "dict_CellLine.txt": "cell_line",
    "dict_CellType.txt": "cell_type",
    "dict_Procedures.txt": "procedure",
    "dict_SignSymptom.txt": "sign_symptom",
    "dict_Species.txt": "species",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def normalize_space(text: str) -> str:
    return " ".join(text.split()).strip()


def parse_dictionary_line(line: str) -> tuple[list[str], list[str]] | None:
    text = line.strip()
    if not text or "||" not in text:
        return None
    left, right = text.split("||", 1)
    ids = [token.strip() for token in left.split(",") if token.strip()]
    aliases = [normalize_space(token) for token in right.split("|") if normalize_space(token)]
    if not ids or not aliases:
        return None
    return ids, aliases


@dataclass
class BioSynRow:
    source_dict: str
    category: str
    canonical_id: str
    alias: str


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def build_biosyn_exports(
    source_dir: Path,
    output_dir: Path,
    force: bool,
    dictionary_files: list[str] | None = None,
) -> dict:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source vocabulary directory not found: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "biosyn_dictionary_all.txt"
    manifest_path = output_dir / "manifest_biosyn_exports.json"

    if not force and combined_path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    if dictionary_files is None:
        dict_files = sorted(path for path in source_dir.glob("dict_*.txt") if path.is_file())
    else:
        dict_files = [source_dir / name for name in dictionary_files if (source_dir / name).is_file()]
    if not dict_files:
        raise FileNotFoundError(f"No dict_*.txt files found under {source_dir}")

    total_rows = 0
    per_file_rows: dict[str, int] = {}
    per_category_rows: Counter[str] = Counter()

    tmp_combined = combined_path.with_suffix(combined_path.suffix + ".part")
    if tmp_combined.exists():
        tmp_combined.unlink()

    with tmp_combined.open("w", encoding="utf-8") as combined_handle:
        for dict_file in dict_files:
            category = DICT_CATEGORY_MAP.get(dict_file.name, "unknown")
            rows_for_file = 0
            per_dict_output = output_dir / dict_file.name
            tmp_per_dict = per_dict_output.with_suffix(per_dict_output.suffix + ".part")
            if tmp_per_dict.exists():
                tmp_per_dict.unlink()

            with dict_file.open("r", encoding="utf-8") as src, tmp_per_dict.open("w", encoding="utf-8") as out:
                for raw_line in src:
                    parsed = parse_dictionary_line(raw_line)
                    if not parsed:
                        continue
                    ids, aliases = parsed
                    canonical_id = ids[0]
                    for alias in aliases:
                        row = BioSynRow(
                            source_dict=dict_file.name,
                            category=category,
                            canonical_id=canonical_id,
                            alias=alias,
                        )
                        line = f"{row.canonical_id}||{row.alias}\n"
                        out.write(line)
                        combined_handle.write(line)
                        rows_for_file += 1
                        total_rows += 1

            tmp_per_dict.replace(per_dict_output)
            per_file_rows[dict_file.name] = rows_for_file
            per_category_rows[category] += rows_for_file

    tmp_combined.replace(combined_path)

    manifest = {
        "built_at": utc_now(),
        "source_dir": repo_rel(source_dir),
        "output_dir": repo_rel(output_dir),
        "format": "canonical_id||alias",
        "dictionary_files": [path.name for path in dict_files],
        "outputs": {
            "combined_dictionary": repo_rel(combined_path),
        },
        "total_rows": total_rows,
        "per_file_rows": per_file_rows,
        "per_category_rows": dict(per_category_rows),
        "note": "BioSyn-ready export uses the first ID in each original dictionary line as canonical_id.",
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BioSyn-ready dictionaries from dict_*.txt files.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dictionary-files", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = build_biosyn_exports(
        source_dir=Path(args.source_dir),
        output_dir=Path(args.output_dir),
        dictionary_files=args.dictionary_files,
        force=args.force,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
