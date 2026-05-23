#!/usr/bin/env python3
"""
Upload prepared embedding parquet datasets into the PostgreSQL retrieval database.

Inputs:
- data/unified/embedding_parquet/trial_field_embeddings/*.parquet
- data/unified/embedding_parquet/criteria_embeddings/*.parquet

Outputs:
- PostgreSQL tables:
  - trial_field_embeddings
  - criteria_embeddings
- data/unified/manifest_retrieval.json updated with upload status
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.dataset as ds
from psycopg2.extras import execute_batch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.Database.db_runtime import ensure_database_exists, load_postgres_config, connect_postgres

PARQUET_ROOT = REPO_ROOT / "data/unified/embedding_parquet"
TRIAL_PARQUET_DIR = PARQUET_ROOT / "trial_field_embeddings"
CRITERIA_PARQUET_DIR = PARQUET_ROOT / "criteria_embeddings"
RETRIEVAL_MANIFEST = REPO_ROOT / "data/unified/manifest_retrieval.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def create_embedding_tables(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trial_field_embeddings (
            source TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            field_name TEXT NOT NULL,
            field_text TEXT NOT NULL,
            embedding_json JSONB NOT NULL,
            built_at TEXT NOT NULL,
            PRIMARY KEY (source, trial_id, embedding_model, field_name)
        )
        """
    )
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
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trial_field_embeddings_source ON trial_field_embeddings(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trial_field_embeddings_trial ON trial_field_embeddings(source, trial_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_embeddings_source ON criteria_embeddings(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_embeddings_trial ON criteria_embeddings(source, trial_id)")
    conn.commit()


def truncate_tables_if_forced(conn, force: bool) -> None:
    if not force:
        return
    cur = conn.cursor()
    cur.execute("TRUNCATE TABLE trial_field_embeddings")
    cur.execute("TRUNCATE TABLE criteria_embeddings")
    conn.commit()


def row_iter(dataset_dir: Path, columns: list[str]):
    dataset = ds.dataset(dataset_dir, format="parquet")
    table = dataset.to_table(columns=columns)
    data = table.to_pydict()
    for idx in range(len(next(iter(data.values()), []))):
        yield tuple(data[col][idx] for col in columns)


def upload_trial_embeddings(conn, source_filter: str | None, limit: int | None) -> int:
    if not TRIAL_PARQUET_DIR.exists():
        return 0
    columns = ["source", "trial_id", "embedding_model", "field_name", "field_text", "embedding_json", "built_at"]
    rows = []
    for row in row_iter(TRIAL_PARQUET_DIR, columns):
        if source_filter and row[0] != source_filter:
            continue
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    cur = conn.cursor()
    built = 0
    batch_size = 1000
    total_batches = (len(rows) + batch_size - 1) // batch_size if rows else 0
    for start in tqdm(range(0, len(rows), batch_size), total=total_batches, desc="Upload trial field embeddings", unit="batch"):
        batch = rows[start : start + batch_size]
        execute_batch(
            cur,
            """
            INSERT INTO trial_field_embeddings (
                source, trial_id, embedding_model, field_name, field_text, embedding_json, built_at
            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
            ON CONFLICT (source, trial_id, embedding_model, field_name)
            DO UPDATE SET
                field_text = EXCLUDED.field_text,
                embedding_json = EXCLUDED.embedding_json,
                built_at = EXCLUDED.built_at
            """,
            batch,
            page_size=500,
        )
        conn.commit()
        built += len(batch)
    return built


def upload_criteria_embeddings(conn, source_filter: str | None, limit: int | None) -> int:
    if not CRITERIA_PARQUET_DIR.exists():
        return 0
    columns = ["source", "trial_id", "criteria_id", "embedding_model", "eligibility_type", "criterion_text", "embedding_json", "built_at"]
    rows = []
    for row in row_iter(CRITERIA_PARQUET_DIR, columns):
        if source_filter and row[0] != source_filter:
            continue
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    cur = conn.cursor()
    built = 0
    batch_size = 1000
    total_batches = (len(rows) + batch_size - 1) // batch_size if rows else 0
    for start in tqdm(range(0, len(rows), batch_size), total=total_batches, desc="Upload criteria embeddings", unit="batch"):
        batch = rows[start : start + batch_size]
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
            batch,
            page_size=500,
        )
        conn.commit()
        built += len(batch)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload embedding parquet datasets into PostgreSQL")
    parser.add_argument("--source", choices=["local_fuscc", "public", "all"], default="local_fuscc")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_postgres_config()
    ensure_database_exists(cfg)
    source_filter = None if args.source == "all" else args.source
    with connect_postgres(cfg) as conn:
        create_embedding_tables(conn)
        truncate_tables_if_forced(conn, args.force)
        trial_rows = upload_trial_embeddings(conn, source_filter, args.limit)
        criteria_rows = upload_criteria_embeddings(conn, source_filter, args.limit)

    manifest = json.loads(RETRIEVAL_MANIFEST.read_text()) if RETRIEVAL_MANIFEST.exists() else {}
    manifest["db_backend"] = "postgresql"
    manifest["db"] = cfg.redacted()
    manifest["embedding_upload_status"] = {
        "source_filter": args.source,
        "trial_field_uploaded_rows": trial_rows,
        "criteria_uploaded_rows": criteria_rows,
        "trial_field_dataset_dir": repo_rel(TRIAL_PARQUET_DIR),
        "criteria_dataset_dir": repo_rel(CRITERIA_PARQUET_DIR),
        "uploaded_at": utc_now(),
    }
    RETRIEVAL_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    print(
        json.dumps(
            {
                "manifest_path": repo_rel(RETRIEVAL_MANIFEST),
                "db_backend": "postgresql",
                "db": cfg.redacted(),
                "source_filter": args.source,
                "trial_field_uploaded_rows": trial_rows,
                "criteria_uploaded_rows": criteria_rows,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
