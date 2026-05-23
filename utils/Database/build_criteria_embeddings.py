#!/usr/bin/env python3
"""
Build criterion-level embeddings inside the retrieval PostgreSQL database.

Outputs:
- PostgreSQL table `criteria_embeddings`
- data/unified/manifest_retrieval.json updated with criteria embedding build status
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from psycopg2.extras import execute_batch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
RETRIEVAL_MANIFEST = REPO_ROOT / "data/unified/manifest_retrieval.json"
DEFAULT_EMBEDDING_MODEL = REPO_ROOT / "models/bge-m3"

from utils.Database.db_runtime import ensure_database_exists, load_postgres_config, connect_postgres


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


class SentenceEmbedder:
    def __init__(self, model_name: str = str(DEFAULT_EMBEDDING_MODEL)):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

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
            max_length=2048,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        emb = self.mean_pool(out, enc["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        return emb.cpu().tolist()


def create_embedding_table(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS criteria_embeddings (
            source TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            criteria_id TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            eligibility_type TEXT,
            criterion_text TEXT NOT NULL,
            embedding_json JSONB NOT NULL,
            built_at TEXT NOT NULL,
            PRIMARY KEY (criteria_id, embedding_model)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_embeddings_source ON criteria_embeddings(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_embeddings_trial ON criteria_embeddings(source, trial_id)")
    conn.commit()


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


def fetch_existing_keys(conn, model_name: str, source_filter: str | None) -> set[tuple[str, str]]:
    sql = "SELECT criteria_id, source FROM criteria_embeddings WHERE embedding_model = %s"
    params: list[object] = [model_name]
    if source_filter:
        sql += " AND source = %s"
        params.append(source_filter)
    cur = conn.cursor()
    cur.execute(sql, params)
    return {(r[0], r[1]) for r in cur.fetchall()}


def delete_existing_rows(conn, model_name: str, source_filter: str | None) -> None:
    cur = conn.cursor()
    if source_filter:
        cur.execute(
            "DELETE FROM criteria_embeddings WHERE embedding_model = %s AND source = %s",
            (model_name, source_filter),
        )
    else:
        cur.execute("DELETE FROM criteria_embeddings WHERE embedding_model = %s", (model_name,))
    conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build criterion-level embeddings in PostgreSQL")
    parser.add_argument("--model-name", default=str(DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--source", choices=["local_fuscc", "public", "all"], default="local_fuscc")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_postgres_config()
    ensure_database_exists(cfg)
    RETRIEVAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    source_filter = None if args.source == "all" else args.source

    with connect_postgres(cfg) as conn:
        create_embedding_table(conn)
        criteria = load_criteria(conn, source=source_filter, limit=args.limit)
        if not criteria:
            print(json.dumps({"db": cfg.redacted(), "skipped": True, "reason": "no_criteria"}, ensure_ascii=False))
            return

        if args.force:
            delete_existing_rows(conn, args.model_name, source_filter)
        existing = set() if args.force else fetch_existing_keys(conn, args.model_name, source_filter)
        payloads: list[tuple[str, str, str, str | None, str]] = []
        skipped = 0
        for source, trial_id, criteria_id, eligibility_type, criterion in tqdm(criteria, desc="Criteria rows", unit="criterion"):
            if (criteria_id, source) in existing:
                skipped += 1
                continue
            payloads.append((source, trial_id, criteria_id, eligibility_type, criterion))

        embedder = SentenceEmbedder(model_name=args.model_name)
        built = 0
        cur = conn.cursor()
        total_batches = (len(payloads) + args.batch_size - 1) // args.batch_size if payloads else 0
        for start in tqdm(range(0, len(payloads), args.batch_size), total=total_batches, desc="Criteria embeddings", unit="batch"):
            batch = payloads[start : start + args.batch_size]
            vectors = embedder.embed_batch([x[4] for x in batch])
            now = utc_now()
            rows = [
                (source, trial_id, criteria_id, args.model_name, eligibility_type, criterion_text, json.dumps(vec), now)
                for (source, trial_id, criteria_id, eligibility_type, criterion_text), vec in zip(batch, vectors)
            ]
            execute_batch(
                cur,
                """
                INSERT INTO criteria_embeddings (
                    source, trial_id, criteria_id, embedding_model, eligibility_type, criterion_text, embedding_json, built_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (criteria_id, embedding_model)
                DO UPDATE SET
                    source = EXCLUDED.source,
                    trial_id = EXCLUDED.trial_id,
                    eligibility_type = EXCLUDED.eligibility_type,
                    criterion_text = EXCLUDED.criterion_text,
                    embedding_json = EXCLUDED.embedding_json,
                    built_at = EXCLUDED.built_at
                """,
                rows,
                page_size=500,
            )
            conn.commit()
            built += len(rows)

    manifest = json.loads(RETRIEVAL_MANIFEST.read_text()) if RETRIEVAL_MANIFEST.exists() else {}
    manifest["db_backend"] = "postgresql"
    manifest["db"] = cfg.redacted()
    manifest["criteria_embedding_status"] = {
        "model_name": repo_rel(Path(args.model_name)) if str(args.model_name).startswith(str(REPO_ROOT)) else args.model_name,
        "source_filter": args.source,
        "built_criteria": built,
        "skipped_criteria": skipped,
        "built_at": utc_now(),
    }
    RETRIEVAL_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "manifest_path": repo_rel(RETRIEVAL_MANIFEST),
                "db_backend": "postgresql",
                "db": cfg.redacted(),
                "model_name": repo_rel(Path(args.model_name)) if str(args.model_name).startswith(str(REPO_ROOT)) else args.model_name,
                "source_filter": args.source,
                "built_criteria": built,
                "skipped_criteria": skipped,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
