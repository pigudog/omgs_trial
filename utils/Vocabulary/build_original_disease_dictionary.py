#!/usr/bin/env python3
"""
Download and build our own disease dictionary from official MeSH + CTD sources.

Default source:
    https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/mesh_browser/desc2026.xml
    https://ctdbase.org/reports/CTD_diseases.tsv.gz

Current version:
    - parses MeSH Descriptors
    - keeps only disease tree prefixes by default (C)
    - optionally merges CTD Diseases aliases and alternate IDs
    - emits ID1,ID2||alias1|alias2|alias3
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/mesh_browser/desc2026.xml"
DEFAULT_CTD_URL = "https://ctdbase.org/reports/CTD_diseases.tsv.gz"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/vocabulary/download_cache"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/vocabulary/original/dict_Disease.txt"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data/vocabulary/original/manifest_dict_Disease.json"
DEFAULT_TREE_PREFIXES = ("C",)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def unique_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = normalize_space(item)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def unique_preserve_ids(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = normalize_space(item)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def download_file(url: str, dest: Path, force: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    if tmp_dest.exists():
        tmp_dest.unlink()

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", "0"))
        with tmp_dest.open("wb") as handle, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc="Downloading MeSH",
        ) as pbar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                pbar.update(len(chunk))
    if tmp_dest.stat().st_size == 0:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")
    tmp_dest.replace(dest)


def text_of(element: ET.Element | None, path: str) -> str:
    if element is None:
        return ""
    node = element.find(path)
    if node is None or node.text is None:
        return ""
    return normalize_space(node.text)


def descriptor_matches_tree_prefixes(descriptor: ET.Element, prefixes: tuple[str, ...]) -> bool:
    for tree_node in descriptor.findall("./TreeNumberList/TreeNumber"):
        if tree_node.text and any(tree_node.text.startswith(prefix) for prefix in prefixes):
            return True
    return False


def extract_aliases(descriptor: ET.Element) -> list[str]:
    aliases: list[str] = []

    descriptor_name = text_of(descriptor, "./DescriptorName/String")
    if descriptor_name:
        aliases.append(descriptor_name)

    for term in descriptor.findall(".//ConceptList/Concept/TermList/Term"):
        value = text_of(term, "./String")
        if value:
            aliases.append(value)

    return unique_preserve(aliases)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pick_canonical_id(ids: list[str]) -> str:
    for value in ids:
        if value.startswith("MESH:"):
            return value
    return ids[0]


def merge_row(store: OrderedDict[str, dict[str, list[str] | str]], ids: list[str], aliases: list[str]) -> None:
    clean_ids = unique_preserve_ids(ids)
    clean_aliases = unique_preserve(aliases)
    if not clean_ids or not clean_aliases:
        return

    canonical_id = pick_canonical_id(clean_ids)
    existing = store.get(canonical_id)
    if existing is None:
        store[canonical_id] = {
            "canonical_id": canonical_id,
            "ids": clean_ids,
            "aliases": clean_aliases,
        }
        return

    existing_ids = unique_preserve_ids(list(existing["ids"]) + clean_ids)
    if canonical_id in existing_ids:
        existing_ids = [canonical_id] + [value for value in existing_ids if value != canonical_id]
    existing["ids"] = existing_ids
    existing["aliases"] = unique_preserve(list(existing["aliases"]) + clean_aliases)


def parse_ctd_ids(raw_id: str, raw_alt_ids: str) -> list[str]:
    ids: list[str] = []
    if raw_id:
        ids.append(raw_id.strip())
    if raw_alt_ids:
        ids.extend(token.strip() for token in raw_alt_ids.split("|") if token.strip())
    return unique_preserve_ids(ids)


def parse_ctd_aliases(raw_name: str, raw_synonyms: str) -> list[str]:
    aliases: list[str] = []
    if raw_name:
        aliases.append(raw_name.strip())
    if raw_synonyms:
        aliases.extend(token.strip() for token in raw_synonyms.split("|") if token.strip())
    return unique_preserve(aliases)


def merge_ctd_diseases(store: OrderedDict[str, dict[str, list[str] | str]], source_tsv_gz: Path) -> dict[str, int]:
    total_rows = 0
    merged_rows = 0
    with gzip.open(source_tsv_gz, "rt", encoding="utf-8", newline="") as handle:
        fieldnames: list[str] | None = None
        data_lines: list[str] = []
        expect_field_line = False
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            if line.startswith("# Fields:"):
                expect_field_line = True
                continue
            if expect_field_line and line.startswith("#"):
                header_text = line.lstrip("#").strip()
                fieldnames = [token.strip() for token in header_text.split("\t")]
                expect_field_line = False
                continue
            if line.startswith("#"):
                continue
            data_lines.append(raw_line)

        if not fieldnames:
            raise RuntimeError(f"Could not find '# Fields:' header in CTD file: {source_tsv_gz}")

        reader = csv.DictReader(data_lines, fieldnames=fieldnames, delimiter="\t")
        for row in tqdm(reader, desc="Merging CTD diseases", unit="row"):
            total_rows += 1
            ids = parse_ctd_ids(row.get("DiseaseID", ""), row.get("AltDiseaseIDs", ""))
            aliases = parse_ctd_aliases(row.get("DiseaseName", ""), row.get("Synonyms", ""))
            if not ids or not aliases:
                continue
            merge_row(store, ids, aliases)
            merged_rows += 1
    return {
        "total_ctd_rows_seen": total_rows,
        "merged_ctd_rows": merged_rows,
    }


def build_dictionary(
    source_url: str,
    source_xml: Path,
    ctd_url: str | None,
    source_ctd_gz: Path | None,
    output_path: Path,
    manifest_path: Path,
    force: bool,
    tree_prefixes: tuple[str, ...],
    enable_ctd_merge: bool,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    total_descriptors = 0
    kept_descriptors = 0
    rows: OrderedDict[str, dict[str, list[str] | str]] = OrderedDict()

    context = ET.iterparse(source_xml, events=("end",))
    for event, elem in tqdm(context, desc="Building dict_Disease from MeSH", unit="descriptor"):
        if elem.tag != "DescriptorRecord":
            continue

        total_descriptors += 1
        if not descriptor_matches_tree_prefixes(elem, tree_prefixes):
            elem.clear()
            continue

        descriptor_ui = text_of(elem, "./DescriptorUI")
        aliases = extract_aliases(elem)
        if descriptor_ui and aliases:
            merge_row(rows, [f"MESH:{descriptor_ui}"], aliases)
            kept_descriptors += 1

        elem.clear()

    ctd_stats = {
        "total_ctd_rows_seen": 0,
        "merged_ctd_rows": 0,
    }
    if enable_ctd_merge and source_ctd_gz is not None:
        ctd_stats = merge_ctd_diseases(rows, source_ctd_gz)

    tmp_output = output_path.with_suffix(output_path.suffix + ".part")
    if tmp_output.exists():
        tmp_output.unlink()
    with tmp_output.open("w", encoding="utf-8") as out:
        for row in rows.values():
            ids = list(row["ids"])
            aliases = list(row["aliases"])
            out.write(f"{','.join(ids)}||{'|'.join(aliases)}\n")
    tmp_output.replace(output_path)

    manifest = {
        "built_at": utc_now(),
        "source_url": source_url,
        "source_xml": repo_rel(source_xml),
        "source_sha256": sha256_file(source_xml),
        "ctd_url": ctd_url if enable_ctd_merge else None,
        "source_ctd_gz": repo_rel(source_ctd_gz) if source_ctd_gz is not None and enable_ctd_merge else None,
        "source_ctd_sha256": sha256_file(source_ctd_gz) if source_ctd_gz is not None and enable_ctd_merge else None,
        "output_path": repo_rel(output_path),
        "format": "ID1,ID2||alias1|alias2|alias3",
        "tree_prefixes": list(tree_prefixes),
        "total_descriptors_seen": total_descriptors,
        "mesh_rows_kept": kept_descriptors,
        "written_rows": len(rows),
        "ctd_merge_enabled": enable_ctd_merge,
        **ctd_stats,
        "notes": "Current version keeps MeSH disease descriptors and optionally merges CTD disease aliases / alternate IDs.",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build our original disease dictionary from MeSH + optional CTD merge.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--ctd-url", default=DEFAULT_CTD_URL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument(
        "--tree-prefixes",
        nargs="*",
        default=list(DEFAULT_TREE_PREFIXES),
        help="MeSH tree number prefixes to keep. Default: C",
    )
    parser.add_argument("--disable-ctd-merge", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_xml = cache_dir / Path(args.url).name
    source_ctd_gz = cache_dir / Path(args.ctd_url).name

    download_file(args.url, source_xml, force=args.force)
    if not args.disable_ctd_merge:
        download_file(args.ctd_url, source_ctd_gz, force=args.force)
    manifest = build_dictionary(
        source_url=args.url,
        source_xml=source_xml,
        ctd_url=args.ctd_url,
        source_ctd_gz=source_ctd_gz if not args.disable_ctd_merge else None,
        output_path=Path(args.output_path),
        manifest_path=Path(args.manifest_path),
        force=args.force,
        tree_prefixes=tuple(args.tree_prefixes),
        enable_ctd_merge=not args.disable_ctd_merge,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
