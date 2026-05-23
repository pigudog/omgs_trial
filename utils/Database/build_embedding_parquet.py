#!/usr/bin/env python3
"""
Build resumable embedding parquet datasets from the PostgreSQL retrieval database.

Inputs:
- PostgreSQL tables:
  - trials
  - criteria

Outputs:
- data/unified/embedding_parquet/trial_field_embeddings/*.parquet
- data/unified/embedding_parquet/criteria_embeddings/*.parquet
- data/unified/embedding_parquet/manifest_embedding_parquet.json

This stage does not upload embeddings back to PostgreSQL. It only prepares
embedding parquet artifacts that can be resumed safely across interrupted runs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.Database.db_runtime import ensure_database_exists, load_postgres_config, connect_postgres

DEFAULT_EMBEDDING_MODEL = REPO_ROOT / "models/bge-m3"
PARQUET_ROOT = REPO_ROOT / "data/unified/embedding_parquet"
TRIAL_PARQUET_DIR = PARQUET_ROOT / "trial_field_embeddings"
CRITERIA_PARQUET_DIR = PARQUET_ROOT / "criteria_embeddings"
PARQUET_MANIFEST = PARQUET_ROOT / "manifest_embedding_parquet.json"
RETRIEVAL_MANIFEST = REPO_ROOT / "data/unified/manifest_retrieval.json"
FIELD_ORDER = (
    "brief_title",
    "brief_summary",
    "condition",
    "eligibility_criteria",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


class SentenceEmbedder:
    def __init__(
        self,
        model_name: str = str(DEFAULT_EMBEDDING_MODEL),
        device: str = "auto",
        dtype: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype_name = self.resolve_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = self.load_model(model_name)
        self.model.eval()

    def resolve_dtype(self, dtype: str):
        if dtype == "auto":
            if self.device.type == "cuda":
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
                return torch.float16
            return torch.float32
        mapping = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        return mapping[dtype]

    def load_model(self, model_name: str):
        model_kwargs = {}
        if self.device.type == "cuda":
            model_kwargs["dtype"] = self.dtype_name
        return AutoModel.from_pretrained(model_name, **model_kwargs).to(self.device)

    @staticmethod
    def mean_pool(model_output, attention_mask):
        tokens = model_output[0]
        mask = attention_mask.unsqueeze(-1).expand(tokens.size()).float()
        return torch.sum(tokens * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            if self.device.type == "cuda" and self.dtype_name in {torch.float16, torch.bfloat16}:
                with torch.autocast(device_type="cuda", dtype=self.dtype_name):
                    out = self.model(**enc)
            else:
                out = self.model(**enc)
        emb = self.mean_pool(out, enc["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        return emb.cpu().tolist()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def build_field_texts(
    brief_title: str | None,
    brief_summary: str | None,
    condition_json: str | None,
    eligibility_criteria: str | None,
) -> dict[str, str]:
    field_texts: dict[str, str] = {}
    if brief_title:
        field_texts["brief_title"] = brief_title.strip()
    if brief_summary:
        field_texts["brief_summary"] = brief_summary.strip()
    if condition_json:
        try:
            conditions = json.loads(condition_json)
            if isinstance(conditions, list):
                text = "; ".join(str(x).strip() for x in conditions if str(x).strip())
                if text:
                    field_texts["condition"] = text
        except Exception:
            pass
    if eligibility_criteria:
        field_texts["eligibility_criteria"] = eligibility_criteria.strip()
    return field_texts


def load_trials(conn, source: str | None = None, limit: int | None = None) -> list[tuple]:
    sql = """
    SELECT source, trial_id, brief_title, brief_summary, condition_json::text, eligibility_criteria
    FROM trials
    """
    params: list[object] = []
    if source:
        sql += " WHERE source = %s"
        params.append(source)
    sql += " ORDER BY source, trial_id"
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()


def load_criteria(conn, source: str | None = None, limit: int | None = None) -> list[tuple]:
    sql = """
    SELECT source, trial_id, criteria_id, eligibility_type, criterion
    FROM criteria
    WHERE criterion IS NOT NULL AND criterion <> ''
    """
    params: list[object] = []
    if source:
        sql += " AND source = %s"
        params.append(source)
    sql += " ORDER BY source, trial_id, criteria_id"
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()


def existing_trial_keys() -> set[tuple[str, str, str, str]]:
    if not TRIAL_PARQUET_DIR.exists():
        return set()
    table = ds.dataset(TRIAL_PARQUET_DIR, format="parquet").to_table(
        columns=["source", "trial_id", "field_name", "embedding_model"]
    )
    return set(zip(*(table.column(i).to_pylist() for i in range(4))))


def existing_criteria_keys() -> set[tuple[str, str, str]]:
    if not CRITERIA_PARQUET_DIR.exists():
        return set()
    table = ds.dataset(CRITERIA_PARQUET_DIR, format="parquet").to_table(
        columns=["source", "criteria_id", "embedding_model"]
    )
    return set(zip(*(table.column(i).to_pylist() for i in range(3))))


def write_parquet_rows(rows: list[dict], out_dir: Path, prefix: str) -> int:
    if not rows:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    out_path = out_dir / f"{prefix}_{uuid.uuid4().hex}.parquet"
    pq.write_table(table, out_path)
    return len(rows)


def rebuild_dir_if_forced(path: Path, force: bool) -> None:
    if force and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def build_trial_embeddings(
    conn,
    embedder: SentenceEmbedder,
    model_name: str,
    source: str | None,
    limit: int | None,
    batch_size: int,
    force: bool,
) -> dict[str, int]:
    rebuild_dir_if_forced(TRIAL_PARQUET_DIR, force)
    existing = set() if force else existing_trial_keys()
    trials = load_trials(conn, source=source, limit=limit)
    payloads: list[tuple[str, str, str, str]] = []
    skipped = 0

    for row_source, trial_id, brief_title, brief_summary, condition_json, eligibility_criteria in tqdm(
        trials, desc="Trial fields", unit="trial"
    ):
        field_texts = build_field_texts(brief_title, brief_summary, condition_json, eligibility_criteria)
        for field_name in FIELD_ORDER:
            text = field_texts.get(field_name)
            if not text:
                skipped += 1
                continue
            key = (row_source, trial_id, field_name, model_name)
            if key in existing:
                skipped += 1
                continue
            payloads.append((row_source, trial_id, field_name, text))

    built = 0
    total_batches = (len(payloads) + batch_size - 1) // batch_size if payloads else 0
    for idx, start in enumerate(
        tqdm(range(0, len(payloads), batch_size), total=total_batches, desc="Trial field embeddings", unit="batch"),
        start=1,
    ):
        batch = payloads[start : start + batch_size]
        vectors = embedder.embed_batch([x[3] for x in batch])
        now = utc_now()
        rows = [
            {
                "source": row_source,
                "trial_id": trial_id,
                "embedding_model": model_name,
                "field_name": field_name,
                "field_text": text,
                "embedding_json": json_text(vec),
                "built_at": now,
            }
            for (row_source, trial_id, field_name, text), vec in zip(batch, vectors)
        ]
        built += write_parquet_rows(rows, TRIAL_PARQUET_DIR, f"trial_fields_{idx:06d}")
    return {"built": built, "skipped": skipped}


def build_criteria_embeddings(
    conn,
    embedder: SentenceEmbedder,
    model_name: str,
    source: str | None,
    limit: int | None,
    batch_size: int,
    force: bool,
) -> dict[str, int]:
    rebuild_dir_if_forced(CRITERIA_PARQUET_DIR, force)
    existing = set() if force else existing_criteria_keys()
    criteria = load_criteria(conn, source=source, limit=limit)
    payloads: list[tuple[str, str, str, str | None, str]] = []
    skipped = 0

    for row_source, trial_id, criteria_id, eligibility_type, criterion in tqdm(
        criteria, desc="Criteria rows", unit="criterion"
    ):
        key = (row_source, criteria_id, model_name)
        if key in existing:
            skipped += 1
            continue
        payloads.append((row_source, trial_id, criteria_id, eligibility_type, criterion))

    built = 0
    total_batches = (len(payloads) + batch_size - 1) // batch_size if payloads else 0
    for idx, start in enumerate(
        tqdm(range(0, len(payloads), batch_size), total=total_batches, desc="Criteria embeddings", unit="batch"),
        start=1,
    ):
        batch = payloads[start : start + batch_size]
        vectors = embedder.embed_batch([x[4] for x in batch])
        now = utc_now()
        rows = [
            {
                "source": row_source,
                "trial_id": trial_id,
                "criteria_id": criteria_id,
                "embedding_model": model_name,
                "eligibility_type": eligibility_type,
                "criterion_text": criterion_text,
                "embedding_json": json_text(vec),
                "built_at": now,
            }
            for (row_source, trial_id, criteria_id, eligibility_type, criterion_text), vec in zip(batch, vectors)
        ]
        built += write_parquet_rows(rows, CRITERIA_PARQUET_DIR, f"criteria_{idx:06d}")
    return {"built": built, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embedding parquet datasets from PostgreSQL")
    parser.add_argument("--model-name", default=str(DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--source", choices=["local_fuscc", "public", "all"], default="local_fuscc")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--trial-batch-size", type=int, default=16)
    parser.add_argument("--criteria-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_postgres_config()
    ensure_database_exists(cfg)
    PARQUET_ROOT.mkdir(parents=True, exist_ok=True)

    model_name_out = repo_rel(Path(args.model_name)) if str(args.model_name).startswith(str(REPO_ROOT)) else args.model_name
    trial_embedder = SentenceEmbedder(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    criteria_embedder = SentenceEmbedder(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    source_filter = None if args.source == "all" else args.source

    with connect_postgres(cfg) as conn:
        trial_stats = build_trial_embeddings(
            conn,
            trial_embedder,
            model_name=model_name_out,
            source=source_filter,
            limit=args.limit,
            batch_size=args.trial_batch_size,
            force=args.force,
        )
        criteria_stats = build_criteria_embeddings(
            conn,
            criteria_embedder,
            model_name=model_name_out,
            source=source_filter,
            limit=args.limit,
            batch_size=args.criteria_batch_size,
            force=args.force,
        )

    manifest = {
        "built_at": utc_now(),
        "db_backend": "postgresql",
        "db": cfg.redacted(),
        "model_name": model_name_out,
        "source_filter": args.source,
        "device": str(trial_embedder.device),
        "dtype": args.dtype,
        "trial_field_embeddings": {
            "dataset_dir": repo_rel(TRIAL_PARQUET_DIR),
            "built_rows": trial_stats["built"],
            "skipped_rows": trial_stats["skipped"],
            "field_names": list(FIELD_ORDER),
            "batch_size": args.trial_batch_size,
        },
        "criteria_embeddings": {
            "dataset_dir": repo_rel(CRITERIA_PARQUET_DIR),
            "built_rows": criteria_stats["built"],
            "skipped_rows": criteria_stats["skipped"],
            "batch_size": args.criteria_batch_size,
        },
    }
    PARQUET_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    retrieval_manifest = json.loads(RETRIEVAL_MANIFEST.read_text()) if RETRIEVAL_MANIFEST.exists() else {}
    retrieval_manifest["embedding_parquet_status"] = manifest
    RETRIEVAL_MANIFEST.write_text(json.dumps(retrieval_manifest, ensure_ascii=False, indent=2))

    print(
        json.dumps(
            {
                "manifest_path": repo_rel(PARQUET_MANIFEST),
                "db_backend": "postgresql",
                "db": cfg.redacted(),
                "model_name": model_name_out,
                "source_filter": args.source,
                "device": str(trial_embedder.device),
                "dtype": args.dtype,
                "trial_field_built_rows": trial_stats["built"],
                "trial_field_skipped_rows": trial_stats["skipped"],
                "criteria_built_rows": criteria_stats["built"],
                "criteria_skipped_rows": criteria_stats["skipped"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
