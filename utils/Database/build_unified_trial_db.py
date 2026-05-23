#!/usr/bin/env python3
"""
Build a unified PostgreSQL retrieval database from the repository-standard trial exports.

Inputs:
- default: data/fuscc_local/trials_fuscc_local_standard.json
- optional public add-on: data/public/trials_public_standard.json

Outputs:
- PostgreSQL database/table set:
  - trials
  - criteria
  - metadata
- data/unified/manifest_retrieval.json

This is the shared retrieval database layer:
- one `trials` table
- one `criteria` table
- a `source` column distinguishes `public` vs `local_fuscc`

The default source is `local_fuscc`. The public ClinicalTrials.gov path is an
optional reproducibility add-on and must be selected explicitly.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from psycopg2.extras import execute_batch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.Database.db_runtime import (
    ensure_database_exists,
    load_postgres_config,
    connect_postgres,
)
PUBLIC_JSON = REPO_ROOT / "data/public/trials_public_standard.json"
LOCAL_JSON = REPO_ROOT / "data/fuscc_local/trials_fuscc_local_standard.json"
OUTPUT_DIR = REPO_ROOT / "data/unified"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest_retrieval.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def load_studies(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and "studies" in payload:
        return payload["studies"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported study payload at {path}")


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def first_source_id(study: dict[str, Any]) -> str | None:
    extras = study.get("extras", {}) or {}
    source_ids = extras.get("source_trial_ids", []) or []
    if isinstance(source_ids, list) and source_ids:
        return str(source_ids[0])
    if isinstance(source_ids, dict):
        for key in ("institution_ids", "internal_ids"):
            values = source_ids.get(key) or []
            if values:
                return str(values[0])
    return study.get("nct_id")


def iter_trial_rows(source: str, studies: Iterable[dict[str, Any]]):
    studies = list(studies)
    for study in tqdm(studies, desc=f"Trials:{source}", unit="trial"):
        extras = study.get("extras", {}) or {}
        yield (
            source,
            study.get("nct_id"),
            first_source_id(study),
            study.get("brief_title"),
            study.get("official_title"),
            study.get("brief_summary"),
            study.get("detailed_description"),
            study.get("overall_status"),
            study.get("start_date"),
            study.get("completion_date"),
            study.get("phase"),
            study.get("study_type"),
            study.get("gender"),
            study.get("minimum_age"),
            study.get("maximum_age"),
            study.get("eligibility_criteria"),
            json_text(study.get("condition", [])),
            json_text(study.get("intervention", [])),
            json_text(study.get("location", [])),
            json_text(study.get("reference", [])),
            json_text(extras),
        )


def iter_criteria_rows(source: str, studies: Iterable[dict[str, Any]]):
    studies = list(studies)
    for study in tqdm(studies, desc=f"Criteria:{source}", unit="trial"):
        for idx, item in enumerate(study.get("criteria", []), start=1):
            yield (
                source,
                study.get("nct_id"),
                f"{source}:{study.get('nct_id')}:{idx}",
                item.get("type"),
                item.get("criterion"),
                item.get("sentence"),
                json_text(item.get("entities", [])),
            )


def reset_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
    cur.execute("DROP TABLE IF EXISTS trial_field_embeddings CASCADE;")
    cur.execute("DROP TABLE IF EXISTS criteria_embeddings CASCADE;")
    cur.execute("DROP TABLE IF EXISTS criteria CASCADE;")
    cur.execute("DROP TABLE IF EXISTS trials CASCADE;")
    cur.execute("DROP TABLE IF EXISTS metadata CASCADE;")
    conn.commit()


def ensure_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trials (
            source TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            source_trial_id TEXT,
            brief_title TEXT,
            official_title TEXT,
            brief_summary TEXT,
            detailed_description TEXT,
            overall_status TEXT,
            start_date TEXT,
            completion_date TEXT,
            phase TEXT,
            study_type TEXT,
            gender TEXT,
            minimum_age TEXT,
            maximum_age TEXT,
            eligibility_criteria TEXT,
            condition_json JSONB NOT NULL,
            intervention_json JSONB NOT NULL,
            location_json JSONB NOT NULL,
            reference_json JSONB NOT NULL,
            extras_json JSONB NOT NULL,
            PRIMARY KEY (source, trial_id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS criteria (
            source TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            criteria_id TEXT PRIMARY KEY,
            eligibility_type TEXT,
            criterion TEXT,
            sentence TEXT,
            entities_json JSONB NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trials_source ON trials(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_trials_title ON trials USING GIN (brief_title gin_trgm_ops)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_source ON criteria(source)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_trial ON criteria(source, trial_id)")
    conn.commit()


def delete_source_rows(conn, source: str) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        DO $$
        BEGIN
            IF to_regclass('public.trial_field_embeddings') IS NOT NULL THEN
                DELETE FROM trial_field_embeddings WHERE source = %s;
            END IF;
            IF to_regclass('public.criteria_embeddings') IS NOT NULL THEN
                DELETE FROM criteria_embeddings WHERE source = %s;
            END IF;
        END$$;
        """,
        (source, source),
    )
    cur.execute("DELETE FROM criteria WHERE source = %s", (source,))
    cur.execute("DELETE FROM trials WHERE source = %s", (source,))
    conn.commit()


def upsert_source(conn, source: str, studies: list[dict[str, Any]]) -> int:
    cur = conn.cursor()
    execute_batch(
        cur,
        """
        INSERT INTO trials (
            source, trial_id, source_trial_id, brief_title, official_title,
            brief_summary, detailed_description, overall_status, start_date,
            completion_date, phase, study_type, gender, minimum_age, maximum_age,
            eligibility_criteria, condition_json, intervention_json, location_json,
            reference_json, extras_json
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)
        """,
        list(iter_trial_rows(source, studies)),
        page_size=1000,
    )
    execute_batch(
        cur,
        """
        INSERT INTO criteria (
            source, trial_id, criteria_id, eligibility_type, criterion, sentence, entities_json
        ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
        """,
        list(iter_criteria_rows(source, studies)),
        page_size=1000,
    )
    conn.commit()
    cur.execute("SELECT COUNT(*) FROM criteria WHERE source = %s", (source,))
    return cur.fetchone()[0]


def collect_counts(conn) -> dict[str, int]:
    cur = conn.cursor()
    counts: dict[str, int] = {}
    cur.execute("SELECT COUNT(*) FROM trials WHERE source = 'public'")
    counts["public_trials"] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM trials WHERE source = 'local_fuscc'")
    counts["local_trials"] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM trials")
    counts["total_trials"] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM criteria")
    counts["total_criteria"] = cur.fetchone()[0]
    return counts


def build_database(public_json: Path, local_json: Path, source_filter: str = "local_fuscc") -> dict[str, Any]:
    if source_filter == "all":
        sources = ("local_fuscc", "public")
    else:
        sources = (source_filter,)

    loaded: dict[str, list[dict[str, Any]]] = {}
    if "local_fuscc" in sources:
        loaded["local_fuscc"] = load_studies(local_json)
    if "public" in sources:
        loaded["public"] = load_studies(public_json)

    cfg = load_postgres_config()
    ensure_database_exists(cfg)
    with connect_postgres(cfg) as conn:
        reset_schema(conn)
        ensure_schema(conn)
        for source in sources:
            upsert_source(conn, source, loaded[source])

        cur = conn.cursor()
        public_count = len(loaded.get("public", []))
        local_count = len(loaded.get("local_fuscc", []))
        metadata = {
            "built_at": utc_now(),
            "public_input": repo_rel(public_json) if "public" in sources else "",
            "local_input": repo_rel(local_json) if "local_fuscc" in sources else "",
            "public_trials": str(public_count),
            "local_trials": str(local_count),
            "total_trials": str(public_count + local_count),
            "source_filter": source_filter,
        }
        execute_batch(
            cur,
            """
            INSERT INTO metadata(key, value)
            VALUES (%s, %s)
            ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
            """,
            list(metadata.items()),
            page_size=100,
        )
        conn.commit()

        counts = collect_counts(conn)
        return {
            **counts,
            "db": cfg.redacted(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified trial PostgreSQL database")
    parser.add_argument("--public-json", default=str(PUBLIC_JSON))
    parser.add_argument("--local-json", default=str(LOCAL_JSON))
    parser.add_argument("--source", choices=["local_fuscc", "public", "all"], default="local_fuscc")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    public_json = Path(args.public_json)
    local_json = Path(args.local_json)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stats = build_database(public_json, local_json, source_filter=args.source)
    manifest = {
        "built_at": utc_now(),
        "db_backend": "postgresql",
        "db": stats.pop("db"),
        "tables": ["trials", "criteria", "metadata"],
        "public_input": repo_rel(public_json) if args.source in {"public", "all"} else None,
        "local_input": repo_rel(local_json) if args.source in {"local_fuscc", "all"} else None,
        "source_filter": args.source,
        **stats,
    }
    OUTPUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"manifest_path": repo_rel(OUTPUT_MANIFEST), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
