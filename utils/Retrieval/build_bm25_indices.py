#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bm25s
from tqdm import tqdm

from utils.Database.db_runtime import connect_postgres, load_postgres_config


OUTPUT_ROOT = REPO_ROOT / "data" / "unified" / "bm25_indices"
RETRIEVAL_MANIFEST = REPO_ROOT / "data" / "unified" / "manifest_retrieval.json"

TRIAL_FIELDS: dict[str, float] = {
    "condition": 6.0,
    "eligibility_criteria": 4.0,
    "brief_title": 3.0,
    "brief_summary": 2.0,
    "detailed_description": 1.0,
    "official_title": 1.0,
}
CRITERIA_FIELDS: dict[str, float] = {
    "criterion": 2.0,
    "sentence": 1.0,
}
BM25_K1 = 1.2
BM25_B = 0.6
SOURCE_CHOICES = ("public", "local_fuscc")


@dataclass
class BuildStats:
    source: str
    level: str
    row_count: int
    fields: list[str]
    dataset_dir: str
    rows_path: str
    manifest_path: str


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_text_for_tokens(text: str) -> str:
    text = normalize_space(text).lower()
    replacements = {
        "α": " alpha ",
        "β": " beta ",
        "γ": " gamma ",
        "≥": " ge ",
        "≤": " le ",
        ">": " gt ",
        "<": " lt ",
        "/": " ",
        "-": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def iter_cjk_bigrams(text: str) -> list[str]:
    tokens: list[str] = []
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(span) == 1:
            tokens.append(span)
            continue
        tokens.append(span)
        tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
    return tokens


def tokenize_text(text: str) -> list[str]:
    normalized = normalize_text_for_tokens(text)
    english_tokens = re.findall(r"[a-z0-9.+]+", re.sub(r"[^a-z0-9.+\u4e00-\u9fff ]+", " ", normalized))
    cjk_tokens = iter_cjk_bigrams(normalized)
    combined = english_tokens + cjk_tokens
    return [token for token in combined if token]


def flatten_json_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(normalize_space(item) for item in value if normalize_space(item))
    if isinstance(value, dict):
        parts: list[str] = []
        for key in sorted(value):
            parts.append(flatten_json_text(value[key]))
        return "; ".join(part for part in parts if part)
    text = str(value)
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        if parsed is not None:
            return flatten_json_text(parsed)
    return normalize_space(text)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def fetch_trial_rows(source: str) -> list[dict[str, Any]]:
    cfg = load_postgres_config()
    with connect_postgres(cfg) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                trial_id,
                source_trial_id,
                brief_title,
                official_title,
                brief_summary,
                detailed_description,
                eligibility_criteria,
                condition_json
            FROM trials
            WHERE source = %s
            ORDER BY trial_id
            """,
            (source,),
        )
        rows = cur.fetchall()

    payload: list[dict[str, Any]] = []
    for row in rows:
        payload.append(
            {
                "trial_id": row[0],
                "source_trial_id": row[1],
                "brief_title": normalize_space(row[2]),
                "official_title": normalize_space(row[3]),
                "brief_summary": normalize_space(row[4]),
                "detailed_description": normalize_space(row[5]),
                "eligibility_criteria": normalize_space(row[6]),
                "condition": flatten_json_text(row[7]),
            }
        )
    return payload


def fetch_criteria_rows(source: str) -> list[dict[str, Any]]:
    cfg = load_postgres_config()
    with connect_postgres(cfg) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                criteria_id,
                trial_id,
                eligibility_type,
                criterion,
                sentence
            FROM criteria
            WHERE source = %s
            ORDER BY criteria_id
            """,
            (source,),
        )
        rows = cur.fetchall()

    payload: list[dict[str, Any]] = []
    for row in rows:
        payload.append(
            {
                "criteria_id": row[0],
                "trial_id": row[1],
                "eligibility_type": normalize_space(row[2]),
                "criterion": normalize_space(row[3]),
                "sentence": normalize_space(row[4]),
            }
        )
    return payload


def build_field_index(
    rows: list[dict[str, Any]],
    field_name: str,
    output_dir: Path,
    show_progress: bool,
) -> dict[str, Any]:
    corpus_tokens: list[list[str]] = []
    iterator = rows
    if show_progress:
        iterator = tqdm(rows, desc=f"Tokenizing {output_dir.parent.name}/{field_name}", unit="row")
    for row in iterator:
        corpus_tokens.append(tokenize_text(row.get(field_name, "")))

    retriever = bm25s.BM25(k1=BM25_K1, b=BM25_B, method="lucene")
    retriever.index(corpus_tokens, show_progress=show_progress, leave_progress=False)
    retriever.save(output_dir, corpus=None)
    return {
        "field_name": field_name,
        "index_dir": str(output_dir.relative_to(REPO_ROOT)),
        "document_count": len(rows),
        "weight": (TRIAL_FIELDS.get(field_name) or CRITERIA_FIELDS.get(field_name) or 1.0),
    }


def build_level(
    *,
    source: str,
    level: str,
    rows: list[dict[str, Any]],
    field_weights: dict[str, float],
    output_root: Path,
    force: bool,
    show_progress: bool,
) -> BuildStats:
    dataset_dir = output_root / source / level
    if force and dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    row_id_field = "trial_id" if level == "trial" else "criteria_id"
    rows_path = dataset_dir / "rows.jsonl"
    write_jsonl(rows_path, rows)

    field_manifests: list[dict[str, Any]] = []
    for field_name in field_weights:
        field_dir = dataset_dir / field_name
        if force and field_dir.exists():
            shutil.rmtree(field_dir)
        field_dir.mkdir(parents=True, exist_ok=True)
        field_manifests.append(
            build_field_index(
                rows=rows,
                field_name=field_name,
                output_dir=field_dir,
                show_progress=show_progress,
            )
        )

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "level": level,
        "row_id_field": row_id_field,
        "row_count": len(rows),
        "field_weights": field_weights,
        "dataset_dir": str(dataset_dir.relative_to(REPO_ROOT)),
        "rows_path": str(rows_path.relative_to(REPO_ROOT)),
        "fields": field_manifests,
        "bm25_backend": "bm25s",
        "bm25_params": {"k1": BM25_K1, "b": BM25_B},
        "tokenizer": "regex_english_plus_cjk_bigrams",
    }
    manifest_path = dataset_dir / f"manifest_{level}_bm25.json"
    write_json(manifest_path, manifest)
    return BuildStats(
        source=source,
        level=level,
        row_count=len(rows),
        fields=list(field_weights.keys()),
        dataset_dir=str(dataset_dir.relative_to(REPO_ROOT)),
        rows_path=str(rows_path.relative_to(REPO_ROOT)),
        manifest_path=str(manifest_path.relative_to(REPO_ROOT)),
    )


def update_retrieval_manifest(payload: dict[str, Any]) -> None:
    if RETRIEVAL_MANIFEST.exists():
        manifest = json.loads(RETRIEVAL_MANIFEST.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest["bm25_index_status"] = payload
    write_json(RETRIEVAL_MANIFEST, manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build bm25s indices for trial-level and criteria-level retrieval.")
    parser.add_argument("--source", choices=SOURCE_CHOICES + ("all",), default="local_fuscc")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--hide-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = list(SOURCE_CHOICES if args.source == "all" else (args.source,))
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    trial_stats: list[BuildStats] = []
    criteria_stats: list[BuildStats] = []
    for source in sources:
        trial_rows = fetch_trial_rows(source)
        trial_stats.append(
            build_level(
                source=source,
                level="trial",
                rows=trial_rows,
                field_weights=TRIAL_FIELDS,
                output_root=output_root,
                force=args.force,
                show_progress=not args.hide_progress,
            )
        )

        criteria_rows = fetch_criteria_rows(source)
        criteria_stats.append(
            build_level(
                source=source,
                level="criteria",
                rows=criteria_rows,
                field_weights=CRITERIA_FIELDS,
                output_root=output_root,
                force=args.force,
                show_progress=not args.hide_progress,
            )
        )

    cfg = load_postgres_config()
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db_backend": "postgresql",
        "db": cfg.redacted(),
        "sources": sources,
        "bm25_backend": "bm25s",
        "bm25_params": {"k1": BM25_K1, "b": BM25_B},
        "trial_field_weights": TRIAL_FIELDS,
        "criteria_field_weights": CRITERIA_FIELDS,
        "output_root": str(output_root.relative_to(REPO_ROOT)),
        "trial_indices": [asdict(item) for item in trial_stats],
        "criteria_indices": [asdict(item) for item in criteria_stats],
    }
    write_json(output_root / "manifest_bm25_indices.json", summary)
    update_retrieval_manifest(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
