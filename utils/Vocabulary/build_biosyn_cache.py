#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from omgs_t.matchtrial.biosyn_linker import BioSynLinker


DEFAULT_DICTIONARY_DIR = REPO_ROOT / "data" / "vocabulary" / "biosyn_ready"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "vocabulary" / "biosyn_cache"
DEFAULT_MANIFEST_PATH = DEFAULT_CACHE_DIR / "manifest_biosyn_cache.json"
DEFAULT_CATEGORIES = ("disease", "gene", "drug")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def validate_non_empty(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise RuntimeError(f"{label} is empty: {path}")
    return {"path": repo_rel(path), "size_bytes": size_bytes}


def build_biosyn_cache(
    *,
    dictionary_dir: Path,
    cache_dir: Path,
    manifest_path: Path,
    categories: tuple[str, ...],
    use_cuda: bool,
    force: bool,
) -> dict[str, Any]:
    dictionary_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    linker = BioSynLinker(dictionary_dir=dictionary_dir, cache_dir=cache_dir, use_cuda=use_cuda)
    per_category: dict[str, Any] = {}
    outputs: dict[str, Any] = {}

    for category in tqdm(categories, desc="Building BioSyn cache", unit="category"):
        cache_path = linker._cache_path(category)  # intentional internal use for build step
        action = "rebuilt" if force or not cache_path.exists() else "reused"
        if force and cache_path.exists():
            cache_path.unlink()
        linker._load_assets(category)
        per_category[category] = {
            "action": action,
            "model_name_or_path": linker.resolve_model_name_or_path(category),
            "dictionary_path": repo_rel(dictionary_dir / linker.dict_by_category[category]),
        }
        outputs[category] = validate_non_empty(cache_path, f"{category} biosyn cache")

    manifest = {
        "built_at": utc_now(),
        "dictionary_dir": repo_rel(dictionary_dir),
        "cache_dir": repo_rel(cache_dir),
        "categories": list(categories),
        "use_cuda": use_cuda,
        "outputs": outputs,
        "per_category": per_category,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persistent BioSyn cache from biosyn_ready dictionaries.")
    parser.add_argument("--dictionary-dir", default=str(DEFAULT_DICTIONARY_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = build_biosyn_cache(
        dictionary_dir=Path(args.dictionary_dir),
        cache_dir=Path(args.cache_dir),
        manifest_path=Path(args.manifest_path),
        categories=tuple(args.categories),
        use_cuda=args.use_cuda,
        force=args.force,
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
