#!/usr/bin/env python3
"""
Shared helpers for building UMLS-derived original dictionaries.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]

PREFERRED_TTYS = {
    "PT",
    "PN",
    "MH",
    "HT",
    "ET",
    "SY",
}


@dataclass(frozen=True)
class UMLSConceptAlias:
    alias: str
    rank_key: tuple[int, int, int, int, str]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def unique_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = normalize_space(item)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_gzip_text_lines(path: Path) -> Iterator[str]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        yield from handle


def _iter_archive_gzip_text_lines(archive_path: Path, member_name: str) -> Iterator[str]:
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member_name) as raw_handle:
            with gzip.GzipFile(fileobj=raw_handle) as gz_handle:
                with io.TextIOWrapper(gz_handle, encoding="utf-8", errors="replace", newline="") as text_handle:
                    yield from text_handle


def _find_direct_members(umls_root: Path, member_patterns: Sequence[str]) -> list[Path]:
    matches: list[Path] = []
    for pattern in member_patterns:
        matches.extend(sorted(umls_root.rglob(pattern)))
    return matches


def _find_archive_members(umls_root: Path, member_patterns: Sequence[str]) -> list[tuple[Path, str]]:
    matches: list[tuple[Path, str]] = []
    archives = sorted(path for path in umls_root.iterdir() if path.is_file() and path.suffix in {".nlm", ".zip"})
    for archive_path in archives:
        try:
            with zipfile.ZipFile(archive_path) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile:
            continue
        for pattern in member_patterns:
            pattern_lower = pattern.lower()
            for name in names:
                if name.lower().endswith(pattern_lower):
                    matches.append((archive_path, name))
    def archive_priority(path: Path) -> tuple[int, str]:
        return (0 if path.suffix == ".zip" else 1, path.name.lower())

    matches.sort(key=lambda item: (archive_priority(item[0]), item[1].lower()))
    return matches


def iter_umls_text_lines(umls_root: Path, member_patterns: Sequence[str]) -> Iterator[str]:
    direct_members = _find_direct_members(umls_root, member_patterns)
    if direct_members:
        for path in direct_members:
            yield from _iter_gzip_text_lines(path)
        return

    archive_members = _find_archive_members(umls_root, member_patterns)
    if archive_members:
        for archive_path, member_name in archive_members:
            yield from _iter_archive_gzip_text_lines(archive_path, member_name)
        return

    raise FileNotFoundError(
        f"Could not locate UMLS members matching {list(member_patterns)} under {umls_root}"
    )


def iter_mrsty_rows(umls_root: Path) -> Iterator[dict[str, str]]:
    for raw_line in iter_umls_text_lines(umls_root, ["MRSTY.RRF.gz"]):
        parts = raw_line.rstrip("\n").split("|")
        if len(parts) < 6:
            continue
        yield {
            "cui": parts[0].strip(),
            "tui": parts[1].strip(),
            "sty": normalize_space(parts[3]),
        }


def iter_mrconso_rows(umls_root: Path) -> Iterator[dict[str, str]]:
    for raw_line in iter_umls_text_lines(
        umls_root,
        [
            "MRCONSO.RRF.aa.gz",
            "MRCONSO.RRF.ab.gz",
            "MRCONSO.RRF.ac.gz",
            "MRCONSO.RRF.gz",
        ],
    ):
        parts = raw_line.rstrip("\n").split("|")
        if len(parts) < 17:
            continue
        yield {
            "cui": parts[0].strip(),
            "lat": parts[1].strip(),
            "ts": parts[2].strip(),
            "stt": parts[4].strip(),
            "ispref": parts[6].strip(),
            "sab": parts[11].strip(),
            "tty": parts[12].strip(),
            "str": normalize_space(parts[14]),
            "suppress": parts[16].strip(),
        }


def collect_target_cuis(umls_root: Path, semantic_types: Sequence[str]) -> set[str]:
    target_types = {normalize_space(value) for value in semantic_types if normalize_space(value)}
    selected: set[str] = set()
    for row in iter_mrsty_rows(umls_root):
        if row["sty"] in target_types:
            selected.add(row["cui"])
    return selected


def alias_rank_key(row: dict[str, str]) -> tuple[int, int, int, int, str]:
    return (
        1 if row["ispref"] == "Y" else 0,
        1 if row["ts"] == "P" else 0,
        1 if row["stt"] == "PF" else 0,
        1 if row["tty"] in PREFERRED_TTYS else 0,
        row["sab"],
    )


def collect_aliases_for_cuis(umls_root: Path, selected_cuis: set[str]) -> OrderedDict[str, list[str]]:
    concepts: OrderedDict[str, OrderedDict[str, tuple[int, int, int, int, str]]] = OrderedDict()
    for row in iter_mrconso_rows(umls_root):
        cui = row["cui"]
        if cui not in selected_cuis:
            continue
        if row["lat"] != "ENG":
            continue
        if row["suppress"] not in {"", "N"}:
            continue
        alias = row["str"]
        if not alias:
            continue

        rank_key = alias_rank_key(row)
        alias_store = concepts.setdefault(cui, OrderedDict())
        existing = alias_store.get(alias)
        if existing is None or rank_key > existing:
            alias_store[alias] = rank_key

    finalized: OrderedDict[str, list[str]] = OrderedDict()
    for cui, alias_map in concepts.items():
        ranked_aliases = sorted(alias_map.items(), key=lambda item: (item[1], item[0]), reverse=True)
        finalized[cui] = unique_preserve([alias for alias, _ in ranked_aliases])
    return finalized


def write_dictionary(path: Path, rows: OrderedDict[str, list[str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    written_rows = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for cui, aliases in rows.items():
            if not aliases:
                continue
            handle.write(f"UMLS:{cui}||{'|'.join(aliases)}\n")
            written_rows += 1
    tmp_path.replace(path)
    return written_rows


def write_manifest(
    *,
    manifest_path: Path,
    source_root: Path,
    umls_version: str,
    semantic_types: Sequence[str],
    output_path: Path,
    written_rows: int,
) -> dict:
    payload = {
        "built_at": utc_now(),
        "source_root": repo_rel(source_root),
        "umls_version": umls_version,
        "semantic_types": list(semantic_types),
        "output_path": repo_rel(output_path),
        "format": "UMLS:<CUI>||alias1|alias2|alias3",
        "written_rows": written_rows,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
