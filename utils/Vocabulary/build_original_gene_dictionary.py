#!/usr/bin/env python3
"""
Download and build our own gene dictionary from NCBI Gene.

Default source:
    https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz

Output line format:
    EntrezGene:<gene_id>||alias1|alias2|alias3
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/vocabulary/download_cache"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/vocabulary/original/dict_Gene.txt"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data/vocabulary/original/manifest_dict_Gene.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def normalize_space(text: str) -> str:
    return " ".join(text.split()).strip()


def unique_preserve(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = normalize_space(item)
        if not text or text == "-" or text in seen:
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
            desc="Downloading gene_info",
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


def build_aliases(row: dict[str, str]) -> list[str]:
    aliases: list[str] = []
    aliases.append(row["Symbol"])

    synonyms = row.get("Synonyms", "")
    if synonyms and synonyms != "-":
        aliases.extend(token.strip() for token in synonyms.split("|"))

    description = row.get("description", "")
    if description and description != "-":
        aliases.append(description)

    auth_symbol = row.get("Symbol_from_nomenclature_authority", "")
    if auth_symbol and auth_symbol != "-":
        aliases.append(auth_symbol)

    auth_full = row.get("Full_name_from_nomenclature_authority", "")
    if auth_full and auth_full != "-":
        aliases.append(auth_full)

    other_designations = row.get("Other_designations", "")
    if other_designations and other_designations != "-":
        aliases.extend(token.strip() for token in other_designations.split("|"))

    return unique_preserve(aliases)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_dictionary(
    source_url: str,
    source_gz: Path,
    output_path: Path,
    manifest_path: Path,
    force: bool,
    tax_ids: set[str] | None,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    total_rows = 0
    written_rows = 0
    kept_tax_ids: dict[str, int] = {}

    tmp_output = output_path.with_suffix(output_path.suffix + ".part")
    if tmp_output.exists():
        tmp_output.unlink()

    with gzip.open(source_gz, "rt", encoding="utf-8", newline="") as handle, tmp_output.open(
        "w", encoding="utf-8"
    ) as out:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in tqdm(reader, desc="Building dict_Gene", unit="row"):
            total_rows += 1
            tax_id = row["#tax_id"]
            if tax_ids is not None and tax_id not in tax_ids:
                continue

            gene_id = row["GeneID"].strip()
            if not gene_id or gene_id == "-":
                continue

            aliases = build_aliases(row)
            if not aliases:
                continue

            out.write(f"EntrezGene:{gene_id}||{'|'.join(aliases)}\n")
            written_rows += 1
            kept_tax_ids[tax_id] = kept_tax_ids.get(tax_id, 0) + 1

    tmp_output.replace(output_path)

    manifest = {
        "built_at": utc_now(),
        "source_url": source_url,
        "source_gz": repo_rel(source_gz),
        "source_sha256": sha256_file(source_gz),
        "output_path": repo_rel(output_path),
        "format": "EntrezGene:<gene_id>||alias1|alias2|alias3",
        "total_rows_seen": total_rows,
        "written_rows": written_rows,
        "tax_id_filter": sorted(tax_ids) if tax_ids is not None else "all",
        "kept_tax_ids": kept_tax_ids,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build our original gene dictionary from NCBI Gene.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument(
        "--tax-ids",
        nargs="*",
        default=None,
        help="Optional NCBI tax ids to keep, e.g. 9606 10090. Default keeps all rows in source file.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_gz = cache_dir / Path(args.url).name

    download_file(args.url, source_gz, force=args.force)
    manifest = build_dictionary(
        source_url=args.url,
        source_gz=source_gz,
        output_path=Path(args.output_path),
        manifest_path=Path(args.manifest_path),
        force=args.force,
        tax_ids=set(args.tax_ids) if args.tax_ids else None,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
