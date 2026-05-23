#!/usr/bin/env python3
from __future__ import annotations

"""Build standard public trial exports under `data/public/`.

This is step 3 of the `public` preprocessing chain.

Input:
- raw ClinicalTrials.gov API v2 page dumps

Outputs:
- `trials_public_standard.json`: canonical nested trial records
- `trials_public_standard.csv`: flattened human-readable export
- `trials_public_standard.parquet`: flattened analytics export
- `trials_public_standard.sqlite`: queryable SQLite database
- `manifest.json`: generation metadata

Behavior:
- skips if all standard outputs already exist unless `--force` is used
"""

import argparse
import csv
import json
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DATE = date(2025, 10, 29)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\r", "\n")
    lines = [line.strip() for line in value.split("\n")]
    if len(lines) > 1:
        joined = "\n".join(line for line in lines if line)
        return joined or None
    compact = " ".join(value.split())
    return compact or None


def clean_list(values: Any) -> list[str]:
    if not values:
        return []
    if not isinstance(values, list):
        values = [values]
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = clean_text(value)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def get_path(obj: dict[str, Any], *path: str) -> Any:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
        if cur is None:
            return None
    return cur


def dedupe_keep_order(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def split_criteria_lines(text: str | None) -> tuple[list[dict[str, Any]], list[str]]:
    if not text:
        return [], []

    items: list[dict[str, Any]] = []
    audit: list[str] = []
    current_type = "inclusion"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        lower = line.lower().rstrip(":")
        if "inclusion criteria" in lower or "纳入标准" in line or "入选标准" in line:
            current_type = "inclusion"
            continue
        if "exclusion criteria" in lower or "排除标准" in line:
            current_type = "exclusion"
            continue

        stripped = re.sub(r"^[*\-\u2022]+\s*", "", line)
        stripped = re.sub(r"^[（(]?\d+[)）、.]\s*", "", stripped)
        stripped = clean_text(stripped)
        if not stripped:
            continue

        inferred_type = current_type
        if stripped.startswith("排除") or stripped.startswith("不接受") or stripped.startswith("不得"):
            inferred_type = "exclusion"
            audit.append(f"inferred_exclusion_from_text: {stripped}")

        items.append(
            {
                "criterion": stripped,
                "sentence": stripped,
                "type": inferred_type,
                "entities": [],
            }
        )

    return items, audit


def parse_partial_date(text: str | None) -> date | None:
    if not text:
        return None
    text = clean_text(text)
    if not text:
        return None
    parts = text.split("-")
    try:
        if len(parts) == 3:
            return date(int(parts[0]), int(parts[1]), int(parts[2]))
        if len(parts) == 2:
            return date(int(parts[0]), int(parts[1]), 1)
        if len(parts) == 1:
            return date(int(parts[0]), 1, 1)
    except Exception:
        return None
    return None


def compute_archival_status(
    overall_status: str | None,
    start_date_text: str | None,
    completion_date_text: str | None,
    archive_date: date,
) -> str:
    start_dt = parse_partial_date(start_date_text)
    completion_dt = parse_partial_date(completion_date_text)
    status = (overall_status or "").strip().upper()

    if start_dt and start_dt > archive_date:
        return "NOT_YET_OPEN_AS_OF_ARCHIVE"

    recruiting_statuses = {
        "RECRUITING",
        "ENROLLING_BY_INVITATION",
    }
    if status in recruiting_statuses:
        if completion_dt and completion_dt < archive_date:
            return "NOT_RECRUITING_AS_OF_ARCHIVE"
        return "RECRUITING_AS_OF_ARCHIVE"

    non_recruiting_statuses = {
        "NOT_YET_RECRUITING",
        "COMPLETED",
        "TERMINATED",
        "WITHDRAWN",
        "SUSPENDED",
        "NO_LONGER_AVAILABLE",
        "TEMPORARILY_NOT_AVAILABLE",
        "APPROVED_FOR_MARKETING",
        "ACTIVE_NOT_RECRUITING",
        "AVAILABLE",
        "WITHHELD",
        "UNKNOWN",
    }
    if status in non_recruiting_statuses:
        return "NOT_RECRUITING_AS_OF_ARCHIVE"

    if completion_dt and completion_dt < archive_date:
        return "NOT_RECRUITING_AS_OF_ARCHIVE"

    return "UNKNOWN_AS_OF_ARCHIVE"


def map_public_study(study: dict[str, Any]) -> dict[str, Any]:
    protocol = study.get("protocolSection", {})
    derived = study.get("derivedSection", {})

    ident = protocol.get("identificationModule", {})
    status = protocol.get("statusModule", {})
    desc = protocol.get("descriptionModule", {})
    cond = protocol.get("conditionsModule", {})
    design = protocol.get("designModule", {})
    arms = protocol.get("armsInterventionsModule", {})
    eligibility = protocol.get("eligibilityModule", {})
    contacts = protocol.get("contactsLocationsModule", {})
    refs = protocol.get("referencesModule", {})
    sponsor = protocol.get("sponsorCollaboratorsModule", {})
    outcomes = protocol.get("outcomesModule", {})

    direct_conditions = clean_list(cond.get("conditions"))
    mesh_terms = clean_list(
        [item.get("term") for item in get_path(derived, "conditionBrowseModule", "meshes") or []]
    )
    expanded_conditions = dedupe_keep_order(direct_conditions + mesh_terms)

    interventions = []
    for item in arms.get("interventions", []) or []:
        name = clean_text(item.get("name"))
        if not name:
            continue
        interventions.append(
            {
                "intervention_type": clean_text(item.get("type")),
                "intervention_name": name,
            }
        )

    locations = []
    location_statuses = []
    for item in contacts.get("locations", []) or []:
        city = clean_text(item.get("city"))
        state = clean_text(item.get("state"))
        country = clean_text(item.get("country"))
        address = ", ".join(part for part in [city, state, country] if part) or None
        locations.append(
            {
                "location_name": clean_text(item.get("facility")),
                "location_address": address,
            }
        )
        if item.get("status"):
            location_statuses.append(
                {
                    "location_name": clean_text(item.get("facility")),
                    "status": clean_text(item.get("status")),
                }
            )

    references = []
    for item in refs.get("references", []) or []:
        references.append(
            {
                "citation": clean_text(item.get("citation")),
                "PMID": clean_text(item.get("pmid")),
            }
        )

    eligibility_text = clean_text(eligibility.get("eligibilityCriteria"))
    criteria, criteria_audit = split_criteria_lines(eligibility_text)

    overall_status = clean_text(status.get("overallStatus"))
    start_date_text = clean_text(get_path(status, "startDateStruct", "date"))
    completion_date_text = clean_text(get_path(status, "completionDateStruct", "date"))
    archival_status = compute_archival_status(
        overall_status=overall_status,
        start_date_text=start_date_text,
        completion_date_text=completion_date_text,
        archive_date=ARCHIVE_DATE,
    )

    return {
        "nct_id": clean_text(ident.get("nctId")),
        "brief_title": clean_text(ident.get("briefTitle")),
        "official_title": clean_text(ident.get("officialTitle")),
        "brief_summary": clean_text(desc.get("briefSummary")),
        "detailed_description": clean_text(desc.get("detailedDescription")),
        "overall_status": overall_status,
        "start_date": start_date_text,
        "completion_date": completion_date_text,
        "phase": "; ".join(clean_list(design.get("phases"))) or None,
        "study_type": clean_text(design.get("studyType")),
        "condition": expanded_conditions,
        "intervention": interventions,
        "gender": clean_text(eligibility.get("sex")),
        "minimum_age": clean_text(eligibility.get("minimumAge")),
        "maximum_age": clean_text(eligibility.get("maximumAge")),
        "eligibility_criteria": eligibility_text,
        "location": locations,
        "reference": references,
        "criteria": criteria,
        "extras": {
            "source": "public",
            "org_study_id": clean_text(get_path(ident, "orgStudyIdInfo", "id")),
            "acronym": clean_text(ident.get("acronym")),
            "keywords": clean_list(cond.get("keywords")),
            "mesh_terms": mesh_terms,
            "direct_conditions": direct_conditions,
            "expanded_conditions": expanded_conditions,
            "design_info": {
                "phases_raw": clean_list(design.get("phases")),
                "primary_purpose": clean_text(get_path(design, "designInfo", "primaryPurpose")),
                "allocation": clean_text(get_path(design, "designInfo", "allocation")),
                "intervention_model": clean_text(get_path(design, "designInfo", "interventionModel")),
                "masking": clean_text(get_path(design, "designInfo", "maskingInfo", "masking")),
            },
            "enrollment": {
                "count": get_path(design, "enrollmentInfo", "count"),
                "type": clean_text(get_path(design, "enrollmentInfo", "type")),
            },
            "lead_sponsor": clean_text(get_path(sponsor, "leadSponsor", "name")),
            "collaborators": clean_list([item.get("name") for item in sponsor.get("collaborators", []) or []]),
            "healthy_volunteers": eligibility.get("healthyVolunteers"),
            "std_ages": clean_list(eligibility.get("stdAges")),
            "location_statuses": location_statuses,
            "primary_outcomes": clean_list([item.get("measure") for item in outcomes.get("primaryOutcomes", []) or []]),
            "secondary_outcomes": clean_list([item.get("measure") for item in outcomes.get("secondaryOutcomes", []) or []]),
            "has_results": study.get("hasResults"),
            "last_update_posted": clean_text(get_path(status, "lastUpdatePostDateStruct", "date")),
            "archive_date": ARCHIVE_DATE.isoformat(),
            "archival_status": archival_status,
            "criteria_audit": criteria_audit,
        },
    }


def flatten_for_tabular(record: dict[str, Any]) -> dict[str, Any]:
    extras = record.get("extras", {})
    return {
        "nct_id": record.get("nct_id"),
        "brief_title": record.get("brief_title"),
        "official_title": record.get("official_title"),
        "brief_summary": record.get("brief_summary"),
        "detailed_description": record.get("detailed_description"),
        "overall_status": record.get("overall_status"),
        "start_date": record.get("start_date"),
        "completion_date": record.get("completion_date"),
        "phase": record.get("phase"),
        "study_type": record.get("study_type"),
        "gender": record.get("gender"),
        "minimum_age": record.get("minimum_age"),
        "maximum_age": record.get("maximum_age"),
        "eligibility_criteria": record.get("eligibility_criteria"),
        "condition_json": json.dumps(record.get("condition", []), ensure_ascii=False),
        "intervention_json": json.dumps(record.get("intervention", []), ensure_ascii=False),
        "location_json": json.dumps(record.get("location", []), ensure_ascii=False),
        "reference_json": json.dumps(record.get("reference", []), ensure_ascii=False),
        "criteria_json": json.dumps(record.get("criteria", []), ensure_ascii=False),
        "criteria_count": len(record.get("criteria", [])),
        "source": extras.get("source"),
        "archive_date": extras.get("archive_date"),
        "archival_status": extras.get("archival_status"),
        "org_study_id": extras.get("org_study_id"),
        "acronym": extras.get("acronym"),
        "keywords_json": json.dumps(extras.get("keywords", []), ensure_ascii=False),
        "mesh_terms_json": json.dumps(extras.get("mesh_terms", []), ensure_ascii=False),
        "direct_conditions_json": json.dumps(extras.get("direct_conditions", []), ensure_ascii=False),
        "expanded_conditions_json": json.dumps(extras.get("expanded_conditions", []), ensure_ascii=False),
        "design_info_json": json.dumps(extras.get("design_info", {}), ensure_ascii=False),
        "enrollment_json": json.dumps(extras.get("enrollment", {}), ensure_ascii=False),
        "lead_sponsor": extras.get("lead_sponsor"),
        "collaborators_json": json.dumps(extras.get("collaborators", []), ensure_ascii=False),
        "healthy_volunteers": extras.get("healthy_volunteers"),
        "std_ages_json": json.dumps(extras.get("std_ages", []), ensure_ascii=False),
        "location_statuses_json": json.dumps(extras.get("location_statuses", []), ensure_ascii=False),
        "primary_outcomes_json": json.dumps(extras.get("primary_outcomes", []), ensure_ascii=False),
        "secondary_outcomes_json": json.dumps(extras.get("secondary_outcomes", []), ensure_ascii=False),
        "has_results": extras.get("has_results"),
        "last_update_posted": extras.get("last_update_posted"),
        "criteria_audit_json": json.dumps(extras.get("criteria_audit", []), ensure_ascii=False),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd")


def compute_quality_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "recruiting_like": 0,
        "with_criteria": 0,
        "with_intervention": 0,
        "with_location": 0,
        "interventional": 0,
        "broad_best": 0,
        "strict_best": 0,
        "strict_plus_refs": 0,
    }
    for record in records:
        status = (record.get("overall_status") or "").strip().upper()
        recruiting_like = status in {"RECRUITING", "ENROLLING_BY_INVITATION"}
        has_criteria = len(record.get("criteria", [])) > 0
        has_intervention = bool(record.get("intervention"))
        has_location = bool(record.get("location"))
        has_reference = bool(record.get("reference"))
        interventional = (record.get("study_type") or "").strip().upper() == "INTERVENTIONAL"

        if recruiting_like:
            counts["recruiting_like"] += 1
        if has_criteria:
            counts["with_criteria"] += 1
        if has_intervention:
            counts["with_intervention"] += 1
        if has_location:
            counts["with_location"] += 1
        if interventional:
            counts["interventional"] += 1
        if recruiting_like and has_criteria and has_intervention:
            counts["broad_best"] += 1
        if recruiting_like and interventional and has_criteria and has_intervention and has_location:
            counts["strict_best"] += 1
        if (
            recruiting_like
            and interventional
            and has_criteria
            and has_intervention
            and has_location
            and has_reference
        ):
            counts["strict_plus_refs"] += 1
    return counts


def write_sqlite(path: Path, records: list[dict[str, Any]], flat_rows: list[dict[str, Any]]) -> None:
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE trials (
                nct_id TEXT PRIMARY KEY,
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
                condition_json TEXT,
                intervention_json TEXT,
                location_json TEXT,
                reference_json TEXT,
                criteria_json TEXT,
                criteria_count INTEGER,
                source TEXT,
                archive_date TEXT,
                archival_status TEXT,
                org_study_id TEXT,
                acronym TEXT,
                keywords_json TEXT,
                mesh_terms_json TEXT,
                direct_conditions_json TEXT,
                expanded_conditions_json TEXT,
                design_info_json TEXT,
                enrollment_json TEXT,
                lead_sponsor TEXT,
                collaborators_json TEXT,
                healthy_volunteers TEXT,
                std_ages_json TEXT,
                location_statuses_json TEXT,
                primary_outcomes_json TEXT,
                secondary_outcomes_json TEXT,
                has_results TEXT,
                last_update_posted TEXT,
                criteria_audit_json TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE criteria (
                criteria_id TEXT PRIMARY KEY,
                nct_id TEXT,
                criterion_index INTEGER,
                criterion TEXT,
                sentence TEXT,
                type TEXT,
                entities_json TEXT
            )
            """
        )

        trial_cols = list(flat_rows[0].keys()) if flat_rows else []
        if trial_cols:
            placeholders = ",".join("?" for _ in trial_cols)
            cur.executemany(
                f"INSERT INTO trials ({','.join(trial_cols)}) VALUES ({placeholders})",
                [tuple(row.get(col) for col in trial_cols) for row in flat_rows],
            )

        criteria_rows = []
        for record in records:
            nct_id = record.get("nct_id")
            for idx, item in enumerate(record.get("criteria", [])):
                criteria_id = f"{nct_id}:{idx:05d}"
                criteria_rows.append(
                    (
                        criteria_id,
                        nct_id,
                        idx,
                        item.get("criterion"),
                        item.get("sentence"),
                        item.get("type"),
                        json.dumps(item.get("entities", []), ensure_ascii=False),
                    )
                )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_criteria_nct_id ON criteria (nct_id)")

        if criteria_rows:
            cur.executemany(
                """
                INSERT INTO criteria (
                    criteria_id, nct_id, criterion_index, criterion, sentence, type, entities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                criteria_rows,
            )

        conn.commit()
    finally:
        conn.close()


def build_exports(
    input_dir: Path,
    output_dir: Path,
    max_pages: int | None = None,
    skip_if_exists: bool = True,
) -> None:
    pages_dir = input_dir / "pages"
    page_files = sorted(pages_dir.glob("page_*.json"))
    if max_pages is not None:
        page_files = page_files[:max_pages]

    source_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    source_state = json.loads((input_dir / "state.json").read_text(encoding="utf-8"))

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "trials_public_standard.json"
    csv_path = output_dir / "trials_public_standard.csv"
    parquet_path = output_dir / "trials_public_standard.parquet"
    sqlite_path = output_dir / "trials_public_standard.sqlite"
    manifest_path = output_dir / "manifest.json"

    if (
        skip_if_exists
        and json_path.exists()
        and csv_path.exists()
        and parquet_path.exists()
        and sqlite_path.exists()
        and manifest_path.exists()
    ):
        print(
            json.dumps(
                {
                    "json_path": repo_rel(json_path),
                    "csv_path": repo_rel(csv_path),
                    "parquet_path": repo_rel(parquet_path),
                    "sqlite_path": repo_rel(sqlite_path),
                    "skipped": True,
                    "reason": "outputs_exist",
                },
                ensure_ascii=False,
            )
        )
        return

    records: list[dict[str, Any]] = []
    for page_path in tqdm(page_files, desc="Building public standard exports", unit="page"):
        page_payload = json.loads(page_path.read_text(encoding="utf-8"))
        for study in page_payload.get("studies", []):
            record = map_public_study(study)
            if record.get("nct_id") and record.get("extras", {}).get("archival_status") == "RECRUITING_AS_OF_ARCHIVE":
                records.append(record)

    quality_counts = compute_quality_counts(records)

    metadata = {
        "generated_at": utc_now(),
        "schema": "trialmatchai_core_plus_extras_v1",
        "archive_date": ARCHIVE_DATE.isoformat(),
        "filter_rule": (
            "public exports keep only trials with archival_status=RECRUITING_AS_OF_ARCHIVE; "
            "this currently requires overall_status in {RECRUITING, ENROLLING_BY_INVITATION} "
            "and excludes NOT_YET_RECRUITING, UNKNOWN, WITHHELD, AVAILABLE, ACTIVE_NOT_RECRUITING"
        ),
        "source": source_manifest.get("source"),
        "endpoint": source_manifest.get("endpoint"),
        "api_version": get_path(source_manifest, "version", "apiVersion"),
        "data_timestamp": get_path(source_manifest, "version", "dataTimestamp"),
        "source_total_count": source_state.get("total_count"),
        "source_pages": len(page_files),
        "completed_download": source_state.get("completed"),
        "study_count": len(records),
        "quality_counts": quality_counts,
        "paths": {
            "json": repo_rel(json_path),
            "csv": repo_rel(csv_path),
            "parquet": repo_rel(parquet_path),
            "sqlite": repo_rel(sqlite_path),
        },
    }

    json_path.write_text(
        json.dumps({"metadata": metadata, "studies": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    flat_rows = [flatten_for_tabular(record) for record in records]
    write_csv(csv_path, flat_rows)
    write_parquet(parquet_path, flat_rows)
    write_sqlite(sqlite_path, records, flat_rows)
    manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "json_path": str(json_path),
                "json_path": repo_rel(json_path),
                "csv_path": repo_rel(csv_path),
                "parquet_path": repo_rel(parquet_path),
                "sqlite_path": repo_rel(sqlite_path),
                "study_count": len(records),
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build standard public trial exports from ClinicalTrials.gov API v2 page dumps."
    )
    parser.add_argument(
        "--input-dir",
        default=str(REPO_ROOT / "data/clinicaltrials_gov_api_v2_full"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data/public"),
    )
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    build_exports(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        max_pages=args.max_pages,
        skip_if_exists=not args.force,
    )


if __name__ == "__main__":
    main()
