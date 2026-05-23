#!/usr/bin/env python3
"""
Build our original cell line dictionary from Cellosaurus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/vocabulary/download_cache"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/vocabulary/original/dict_CellLine.txt"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data/vocabulary/original/manifest_dict_CellLine.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def unique_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = " ".join(item.split()).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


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
        with tmp_dest.open("wb") as handle, tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc="Downloading Cellosaurus") as pbar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                pbar.update(len(chunk))
    if tmp_dest.stat().st_size == 0:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")
    tmp_dest.replace(dest)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_entries(path: Path):
    current: dict[str, object] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line == "//":
                if current is not None:
                    yield current
                current = None
                continue
            if not line:
                continue
            if current is None:
                current = {"ac": "", "id": "", "synonyms": []}
            tag = line[:2]
            value = line[5:].strip() if len(line) > 5 else ""
            if tag == "AC":
                current["ac"] = value.rstrip(";")
            elif tag == "ID":
                current["id"] = value
            elif tag == "SY":
                casted = current["synonyms"]
                assert isinstance(casted, list)
                casted.extend(token.strip() for token in value.rstrip(";").split(";") if token.strip())
    if current is not None:
        yield current


def build_dictionary(source_url: str, source_txt: Path, output_path: Path, manifest_path: Path, force: bool) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    tmp_output = output_path.with_suffix(output_path.suffix + ".part")
    if tmp_output.exists():
        tmp_output.unlink()
    written_rows = 0
    with tmp_output.open("w", encoding="utf-8") as out:
        for entry in tqdm(parse_entries(source_txt), desc="Building dict_CellLine", unit="entry"):
            ac = str(entry["ac"]).strip()
            aliases = unique_preserve([str(entry["id"])] + [str(x) for x in entry["synonyms"]])
            if not ac or not aliases:
                continue
            out.write(f"Cellosaurus:{ac}||{'|'.join(aliases)}\n")
            written_rows += 1
    tmp_output.replace(output_path)

    manifest = {
        "built_at": utc_now(),
        "source_url": source_url,
        "source_txt": repo_rel(source_txt),
        "source_sha256": sha256_file(source_txt),
        "output_path": repo_rel(output_path),
        "format": "Cellosaurus:<accession>||alias1|alias2|alias3",
        "written_rows": written_rows,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_txt = cache_dir / Path(args.url).name
    download_file(args.url, source_txt, force=args.force)
    manifest = build_dictionary(args.url, source_txt, Path(args.output_path), Path(args.manifest_path), args.force)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
