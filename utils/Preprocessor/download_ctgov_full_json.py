#!/usr/bin/env python3
from __future__ import annotations

"""Download ClinicalTrials.gov API v2 studies as resumable page dumps.

This is step 1 of the `public` preprocessing chain.

Outputs:
- `pages/page_*.json`: raw paginated API responses
- `state.json`: resumable download state
- `manifest.json`: dataset metadata
- `run.log`: append-only run log

Behavior:
- if a previous full download is already complete, this step skips by default
- if a previous run is partial, this step resumes from `state.json`
- `--max-pages` allows a small smoke run
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tqdm.auto import tqdm


API_BASE = "https://clinicaltrials.gov/api/v2"
REPO_ROOT = Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_json(session: requests.Session, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = session.get(url, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def fetch_version_info(session: requests.Session) -> dict[str, Any]:
    try:
        return get_json(session, f"{API_BASE}/version")
    except Exception as exc:  # pragma: no cover - best effort only
        return {"error": str(exc)}


def append_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{utc_now()}] {message}\n")


def download_all(
    output_dir: Path,
    page_size: int,
    max_pages: int | None,
    sleep_seconds: float,
    max_retries: int,
    retry_sleep_seconds: float,
) -> None:
    pages_dir = output_dir / "pages"
    state_path = output_dir / "state.json"
    manifest_path = output_dir / "manifest.json"
    run_log_path = output_dir / "run.log"

    session = requests.Session()
    version_info = fetch_version_info(session)

    if state_path.exists():
        state = load_json(state_path)
    else:
        state = {
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "page_size": page_size,
            "page_index": 0,
            "downloaded_pages": 0,
            "downloaded_studies": 0,
            "next_page_token": None,
            "total_count": None,
            "completed": False,
        }
        write_json(state_path, state)

    if state.get("completed"):
        manifest = {
            "source": "ClinicalTrials.gov API v2",
            "endpoint": f"{API_BASE}/studies",
            "version": version_info,
            "page_size": page_size,
            "output_dir": repo_rel(output_dir),
            "pages_dir": repo_rel(pages_dir),
            "created_at": state["started_at"],
            "updated_at": utc_now(),
            "completed": True,
            "downloaded_pages": state.get("downloaded_pages"),
            "downloaded_studies": state.get("downloaded_studies"),
            "total_count": state.get("total_count"),
        }
        write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "output_dir": repo_rel(output_dir),
                    "skipped": True,
                    "reason": "download_completed",
                    "downloaded_pages": state.get("downloaded_pages"),
                    "downloaded_studies": state.get("downloaded_studies"),
                },
                ensure_ascii=False,
            )
        )
        return

    manifest = {
        "source": "ClinicalTrials.gov API v2",
        "endpoint": f"{API_BASE}/studies",
        "version": version_info,
        "page_size": page_size,
        "output_dir": repo_rel(output_dir),
        "pages_dir": repo_rel(pages_dir),
        "created_at": state["started_at"],
        "updated_at": utc_now(),
        "completed": state.get("completed", False),
    }
    write_json(manifest_path, manifest)
    append_log(run_log_path, f"resume page_index={state['page_index']} downloaded_studies={state['downloaded_studies']}")

    pages_downloaded_this_run = 0
    total_count_hint = state.get("total_count")
    total_pages_hint = None
    if isinstance(total_count_hint, int) and page_size > 0:
        total_pages_hint = (total_count_hint + page_size - 1) // page_size
    progress_total = max_pages if max_pages is not None else total_pages_hint
    progress = tqdm(
        total=progress_total,
        initial=int(state.get("downloaded_pages", 0)) if max_pages is None and progress_total else 0,
        desc="Downloading ctgov pages",
        unit="page",
    )
    while True:
        if max_pages is not None and pages_downloaded_this_run >= max_pages:
            break

        params: dict[str, Any] = {
            "pageSize": page_size,
            "countTotal": "true",
        }
        next_page_token = state.get("next_page_token")
        if next_page_token:
            params["pageToken"] = next_page_token

        last_error: str | None = None
        payload: dict[str, Any] | None = None
        for attempt in range(1, max_retries + 1):
            try:
                payload = get_json(session, f"{API_BASE}/studies", params=params)
                break
            except Exception as exc:
                last_error = str(exc)
                append_log(
                    run_log_path,
                    f"request failed attempt={attempt}/{max_retries} page_index={int(state['page_index']) + 1} error={last_error}",
                )
                if attempt < max_retries:
                    time.sleep(retry_sleep_seconds)
        if payload is None:
            raise RuntimeError(
                f"Failed to fetch page after {max_retries} attempts: {last_error}"
            )

        page_index = int(state["page_index"]) + 1
        studies = payload.get("studies", [])
        next_page_token = payload.get("nextPageToken")
        total_count = payload.get("totalCount", state.get("total_count"))

        page_payload = {
            "page_index": page_index,
            "downloaded_at": utc_now(),
            "page_size_requested": page_size,
            "study_count": len(studies),
            "total_count": total_count,
            "next_page_token": next_page_token,
            "studies": studies,
        }
        write_json(pages_dir / f"page_{page_index:06d}.json", page_payload)

        state.update(
            {
                "updated_at": utc_now(),
                "page_index": page_index,
                "downloaded_pages": page_index,
                "downloaded_studies": int(state.get("downloaded_studies", 0)) + len(studies),
                "next_page_token": next_page_token,
                "total_count": total_count,
                "completed": next_page_token is None,
            }
        )
        write_json(state_path, state)

        manifest.update(
            {
                "updated_at": utc_now(),
                "completed": state["completed"],
                "last_page_index": page_index,
                "downloaded_pages": state["downloaded_pages"],
                "downloaded_studies": state["downloaded_studies"],
                "total_count": total_count,
            }
        )
        write_json(manifest_path, manifest)
        append_log(
            run_log_path,
            f"saved page_index={page_index} studies={len(studies)} downloaded_studies={state['downloaded_studies']} completed={state['completed']}",
        )

        pages_downloaded_this_run += 1
        progress.update(1)
        progress.set_postfix(
            page=page_index,
            studies=state["downloaded_studies"],
            completed=state["completed"],
        )

        if next_page_token is None:
            break
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    progress.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the full ClinicalTrials.gov API v2 studies dataset as paginated JSON files."
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data/clinicaltrials_gov_api_v2_full"),
        help="Directory to store manifest, state, and page JSON files.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="API page size. Start with 1000 unless the API rejects it.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional limit for a smoke run. Omit to download all pages.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional delay between page requests.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=10,
        help="Maximum retries per page request before aborting.",
    )
    parser.add_argument(
        "--retry-sleep-seconds",
        type=float,
        default=15.0,
        help="Delay between page request retries.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    download_all(
        output_dir=output_dir,
        page_size=args.page_size,
        max_pages=args.max_pages,
        sleep_seconds=args.sleep_seconds,
        max_retries=args.max_retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
    )
    print(repo_rel(output_dir))


if __name__ == "__main__":
    main()
