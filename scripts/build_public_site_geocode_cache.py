from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, parse, request


ROOT_DIR = Path(__file__).resolve().parents[1]
PUBLIC_TRIAL_DB = ROOT_DIR / "data" / "public" / "trials_public_standard.sqlite"
GEOCODE_CACHE_DB = ROOT_DIR / "data" / "public" / "site_geocode_cache.sqlite"
MANUAL_OVERRIDES_CSV = ROOT_DIR / "data" / "public" / "site_geocode_manual_overrides.csv"
FAILURES_CSV = ROOT_DIR / "tmp" / "public_site_geocode_failures.csv"
PROVIDER = "nominatim"
USER_AGENT = "omgs-trial-public-site-cache/1.0 (+https://clinicaltrials.gov/)"


def _normalize_space(value: Any) -> str:
    return " ".join(str(value or "").split())


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except Exception:
        return None
    if parsed != parsed:
        return None
    return parsed


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_sites(db_path: Path) -> list[dict[str, str]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT nct_id, location_json FROM trials").fetchall()
    finally:
        conn.close()

    dedup: dict[str, dict[str, str]] = {}
    for row in rows:
        try:
            locations = json.loads(row["location_json"] or "[]")
        except Exception:
            continue
        if not isinstance(locations, list):
            continue
        for item in locations:
            if not isinstance(item, dict):
                continue
            name = _normalize_space(item.get("location_name") or item.get("facility") or "")
            address = _normalize_space(item.get("location_address") or item.get("city_state") or "")
            if not address:
                continue
            key = address.lower()
            existing = dedup.get(key)
            if existing is None:
                dedup[key] = {
                    "query_address": address,
                    "normalized_address": address,
                    "query_name": name,
                }
                continue
            if not existing.get("query_name") and name:
                existing["query_name"] = name
    return list(dedup.values())


def _ensure_cache_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS site_geocodes (
            query_address TEXT PRIMARY KEY,
            normalized_address TEXT NOT NULL,
            query_name TEXT NOT NULL DEFAULT '',
            lat REAL,
            lon REAL,
            status TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT '',
            confidence TEXT NOT NULL DEFAULT '',
            raw_response_json TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_site_geocodes_status ON site_geocodes(status)")
    conn.commit()


def _load_cache_rows(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM site_geocodes").fetchall()
    return {str(row["query_address"]): dict(row) for row in rows}


def _choose_query(address: str, name: str) -> list[str]:
    queries = []
    address = _normalize_space(address)
    name = _normalize_space(name)
    if address:
        queries.append(address)
    if address and name:
        combined = f"{name}, {address}"
        if combined not in queries:
            queries.append(combined)
    return queries


def _fetch_geocode(query: str) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
    url = "https://nominatim.openstreetmap.org/search?" + parse.urlencode(
        {"format": "jsonv2", "limit": 1, "q": query}
    )
    req = request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    try:
        with request.urlopen(req, timeout=6) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return None, None
    if not isinstance(payload, list) or not payload:
        return None, None
    first = payload[0]
    if not isinstance(first, dict):
        return None, None
    lat = _safe_float(first.get("lat"))
    lon = _safe_float(first.get("lon"))
    if lat is None or lon is None:
        return None, first
    return {"lat": lat, "lon": lon}, first


def _upsert_row(
    conn: sqlite3.Connection,
    *,
    query_address: str,
    normalized_address: str,
    query_name: str,
    lat: float | None,
    lon: float | None,
    status: str,
    provider: str,
    confidence: str,
    raw_response_json: str,
    notes: str,
) -> None:
    conn.execute(
        """
        INSERT INTO site_geocodes (
            query_address, normalized_address, query_name, lat, lon,
            status, provider, confidence, raw_response_json, notes, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(query_address) DO UPDATE SET
            normalized_address=excluded.normalized_address,
            query_name=excluded.query_name,
            lat=excluded.lat,
            lon=excluded.lon,
            status=excluded.status,
            provider=excluded.provider,
            confidence=excluded.confidence,
            raw_response_json=excluded.raw_response_json,
            notes=excluded.notes,
            updated_at=excluded.updated_at
        """
        ,
        (
            query_address,
            normalized_address,
            query_name,
            lat,
            lon,
            status,
            provider,
            confidence,
            raw_response_json,
            notes,
            _utc_now(),
        ),
    )


def _apply_manual_overrides(conn: sqlite3.Connection, csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    applied = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            query_address = _normalize_space(row.get("query_address"))
            if not query_address:
                continue
            lat = _safe_float(row.get("lat"))
            lon = _safe_float(row.get("lon"))
            if lat is None or lon is None:
                continue
            _upsert_row(
                conn,
                query_address=query_address,
                normalized_address=_normalize_space(row.get("normalized_address") or query_address),
                query_name=_normalize_space(row.get("query_name") or ""),
                lat=lat,
                lon=lon,
                status="manual",
                provider="manual",
                confidence=_normalize_space(row.get("confidence") or "manual"),
                raw_response_json="",
                notes=_normalize_space(row.get("notes") or ""),
            )
            applied += 1
    conn.commit()
    return applied


def _write_failures_csv(conn: sqlite3.Connection, out_path: Path) -> int:
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT query_address, normalized_address, query_name, status, provider, confidence, notes, updated_at
        FROM site_geocodes
        WHERE status = 'failed'
        ORDER BY query_address
        """
    ).fetchall()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "query_address",
                "normalized_address",
                "query_name",
                "status",
                "provider",
                "confidence",
                "notes",
                "updated_at",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
    return len(rows)


def build_cache(
    *,
    public_db: Path,
    cache_db: Path,
    overrides_csv: Path,
    failures_csv: Path,
    limit: int | None,
    refresh_failed: bool,
) -> dict[str, Any]:
    sites = _extract_sites(public_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(cache_db))
    try:
        _ensure_cache_schema(conn)
        manual_applied = _apply_manual_overrides(conn, overrides_csv)
        cache = _load_cache_rows(conn)
        stats = Counter()
        for site in sites:
            query_address = site["query_address"]
            existing = cache.get(query_address)
            if existing:
                status = str(existing.get("status") or "")
                if status == "manual":
                    stats["manual_preserved"] += 1
                    continue
                if status == "ok":
                    stats["already_ok"] += 1
                    continue
                if status == "failed" and not refresh_failed:
                    stats["already_failed"] += 1
                    continue

            if limit is not None and stats["queried"] >= limit:
                stats["skipped_by_limit"] += 1
                continue

            coords = None
            raw = None
            used_query = ""
            for query in _choose_query(site["query_address"], site["query_name"]):
                coords, raw = _fetch_geocode(query)
                used_query = query
                if coords:
                    break

            stats["queried"] += 1
            if coords:
                _upsert_row(
                    conn,
                    query_address=query_address,
                    normalized_address=site["normalized_address"],
                    query_name=site["query_name"],
                    lat=coords["lat"],
                    lon=coords["lon"],
                    status="ok",
                    provider=PROVIDER,
                    confidence="address" if used_query == site["query_address"] else "name_plus_address",
                    raw_response_json=json.dumps(raw, ensure_ascii=False) if raw else "",
                    notes="",
                )
                stats["ok"] += 1
            else:
                _upsert_row(
                    conn,
                    query_address=query_address,
                    normalized_address=site["normalized_address"],
                    query_name=site["query_name"],
                    lat=None,
                    lon=None,
                    status="failed",
                    provider=PROVIDER,
                    confidence="",
                    raw_response_json=json.dumps(raw, ensure_ascii=False) if raw else "",
                    notes="",
                )
                stats["failed"] += 1
            conn.commit()

        failure_count = _write_failures_csv(conn, failures_csv)
        total_rows = conn.execute("SELECT COUNT(*) FROM site_geocodes").fetchone()[0]
    finally:
        conn.close()

    return {
        "sites_scanned": len(sites),
        "cache_rows": total_rows,
        "manual_applied": manual_applied,
        "failures_csv": str(failures_csv),
        **dict(stats),
        "failed_rows": failure_count,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build persistent geocode cache for public trial sites.")
    parser.add_argument("--public-db", default=str(PUBLIC_TRIAL_DB))
    parser.add_argument("--cache-db", default=str(GEOCODE_CACHE_DB))
    parser.add_argument("--overrides-csv", default=str(MANUAL_OVERRIDES_CSV))
    parser.add_argument("--failures-csv", default=str(FAILURES_CSV))
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on new geocode lookups for one run.")
    parser.add_argument(
        "--refresh-failed",
        action="store_true",
        help="Retry addresses previously marked as failed.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary = build_cache(
        public_db=Path(args.public_db),
        cache_db=Path(args.cache_db),
        overrides_csv=Path(args.overrides_csv),
        failures_csv=Path(args.failures_csv),
        limit=args.limit,
        refresh_failed=args.refresh_failed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
