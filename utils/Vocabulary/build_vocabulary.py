#!/usr/bin/env python3
"""
Build a reproducible structured vocabulary bundle from dictionary text files.

Input dictionary line format:
    ID1,ID2||alias1|alias2|alias3

Outputs:
    - one JSONL per source dictionary
    - one combined JSONL
    - one alias-hits JSONL
    - one manifest JSON

The builder applies a lightweight canonical string normalization suitable for
dictionary-style biomedical alias matching:
    - lowercase
    - remove punctuation except underscores/word chars
    - remove spaces and hyphens for normalized matching
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = REPO_ROOT / "data/vocabulary/original"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data/vocabulary/structured"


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
    return re.sub(r"\s+", " ", text).strip()


def normalize_dictionary_alias(name: str) -> str:
    cleaned_name = re.sub(r"[^\w\s-]", "", name.lower())
    return re.sub(r"[\s-]", "", cleaned_name.lower())


@dataclass
class VocabularyEntry:
    source_dict: str
    category: str
    ids: list[str]
    canonical_id: str
    aliases: list[str]
    normalized_aliases: list[str]
    alias_count: int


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


def build_entries_for_file(path: Path) -> list[VocabularyEntry]:
    category = DICT_CATEGORY_MAP.get(path.name, "unknown")
    entries: list[VocabularyEntry] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            parsed = parse_dictionary_line(raw_line)
            if not parsed:
                continue
            ids, aliases = parsed
            normalized_aliases = [normalize_dictionary_alias(alias) for alias in aliases]
            entries.append(
                VocabularyEntry(
                    source_dict=path.name,
                    category=category,
                    ids=ids,
                    canonical_id=ids[0],
                    aliases=aliases,
                    normalized_aliases=normalized_aliases,
                    alias_count=len(aliases),
                )
            )
    return entries


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_vocabulary(
    source_dir: Path,
    output_dir: Path,
    force: bool,
    dictionary_files: list[str] | None = None,
) -> dict[str, Any]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source vocabulary directory not found: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_jsonl = output_dir / "vocabulary_combined.jsonl"
    alias_hits_jsonl = output_dir / "alias_hits.jsonl"
    manifest_json = output_dir / "manifest_vocabulary.json"

    if not force and combined_jsonl.exists() and alias_hits_jsonl.exists() and manifest_json.exists():
        return json.loads(manifest_json.read_text(encoding="utf-8"))

    if dictionary_files is None:
        dict_files = sorted(path for path in source_dir.glob("dict_*.txt") if path.is_file())
    else:
        dict_files = [source_dir / name for name in dictionary_files if (source_dir / name).is_file()]
    if not dict_files:
        raise FileNotFoundError(f"No dict_*.txt files found under {source_dir}")

    per_file_counts: dict[str, int] = {}
    per_category_counts: Counter[str] = Counter()
    collision_counter: Counter[str] = Counter()
    total_entries = 0
    total_alias_hits = 0

    tmp_combined = combined_jsonl.with_suffix(combined_jsonl.suffix + ".part")
    tmp_alias_hits = alias_hits_jsonl.with_suffix(alias_hits_jsonl.suffix + ".part")
    if tmp_combined.exists():
        tmp_combined.unlink()
    if tmp_alias_hits.exists():
        tmp_alias_hits.unlink()

    with tmp_combined.open("w", encoding="utf-8") as combined_handle, tmp_alias_hits.open(
        "w", encoding="utf-8"
    ) as alias_handle:
        for dict_file in dict_files:
            entries = build_entries_for_file(dict_file)
            per_file_counts[dict_file.name] = len(entries)
            per_category_counts[DICT_CATEGORY_MAP.get(dict_file.name, "unknown")] += len(entries)
            total_entries += len(entries)

            jsonl_path = output_dir / f"{dict_file.stem}.jsonl"
            tmp_jsonl_path = jsonl_path.with_suffix(jsonl_path.suffix + ".part")
            if tmp_jsonl_path.exists():
                tmp_jsonl_path.unlink()
            with tmp_jsonl_path.open("w", encoding="utf-8") as per_file_handle:
                for entry in entries:
                    row = asdict(entry)
                    line = json.dumps(row, ensure_ascii=False)
                    per_file_handle.write(line + "\n")
                    combined_handle.write(line + "\n")

                    for alias, normalized in zip(entry.aliases, entry.normalized_aliases):
                        alias_row = {
                            "source_dict": entry.source_dict,
                            "category": entry.category,
                            "canonical_id": entry.canonical_id,
                            "alias": alias,
                            "normalized_alias": normalized,
                        }
                        alias_handle.write(json.dumps(alias_row, ensure_ascii=False) + "\n")
                        collision_counter[normalized] += 1
                        total_alias_hits += 1
            tmp_jsonl_path.replace(jsonl_path)

    tmp_combined.replace(combined_jsonl)
    tmp_alias_hits.replace(alias_hits_jsonl)

    manifest = {
        "built_at": utc_now(),
        "source_dir": repo_rel(source_dir),
        "output_dir": repo_rel(output_dir),
        "dictionary_files": [path.name for path in dict_files],
        "total_entries": total_entries,
        "per_file_counts": per_file_counts,
        "per_category_counts": dict(per_category_counts),
        "total_alias_hits": total_alias_hits,
        "collision_count": sum(1 for value in collision_counter.values() if value > 1),
        "format": "ID1,ID2||alias1|alias2|alias3",
        "normalization_rule": "lowercase + strip punctuation except word chars + remove spaces and hyphens",
        "outputs": {
            "combined_jsonl": repo_rel(combined_jsonl),
            "alias_hits_jsonl": repo_rel(alias_hits_jsonl),
        },
    }
    tmp_manifest = manifest_json.with_suffix(manifest_json.suffix + ".part")
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_json)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build structured vocabulary assets from dictionary text files.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dictionary-files", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = build_vocabulary(
        source_dir=Path(args.source_dir),
        output_dir=Path(args.output_dir),
        dictionary_files=args.dictionary_files,
        force=args.force,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
