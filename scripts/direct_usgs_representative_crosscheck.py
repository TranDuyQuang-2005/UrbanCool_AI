"""Attempt one bounded public USGS COG window preflight and record the result.

This does not download a scene and never supplies credentials.  A redirect to the
USGS authentication service is treated as unavailable public-window access.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual" / "direct_usgs_crosscheck_report.json"
PRODUCT = "LC08_L2SP_124053_20250707_20250715_02_T1"
URL = (
    "https://landsatlook.usgs.gov/data/collection02/level-2/standard/"
    f"oli-tirs/2025/124/053/{PRODUCT}/{PRODUCT}_ST_QA.TIF"
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    generated = datetime.now(timezone.utc).isoformat()
    try:
        response = requests.get(
            URL,
            headers={"Range": "bytes=0-1023", "User-Agent": "UrbanCool-QA-audit/1.0"},
            timeout=30,
            allow_redirects=True,
        )
        content_type = response.headers.get("Content-Type", "")
        auth_redirect = "ers.cr.usgs.gov/login" in response.url or "text/html" in content_type.lower()
        partial_tiff = response.status_code == 206 and "tiff" in content_type.lower()
        if partial_tiff:
            status = "PUBLIC_COG_RANGE_AVAILABLE_WINDOW_READ_NOT_REQUIRED"
            blocker = None
        else:
            status = "DEFERRED_PUBLIC_COG_AUTHENTICATION_REQUIRED" if auth_redirect else "DEFERRED_PUBLIC_COG_UNAVAILABLE"
            blocker = (
                "The official LandsatLook COG endpoint redirected the unauthenticated bounded range request "
                "to the USGS ERS login page; no direct source pixel was read. Candidate policies therefore "
                "remain diagnostic and must not be promoted to production QA on this pilot alone."
            )
        payload = {
            "status": status,
            "generated_at_utc": generated,
            "scope": "ONE_PUBLIC_RANGE_PREFLIGHT_NO_SCENE_DOWNLOAD",
            "attempt_count": 1,
            "retry_count": 0,
            "product_id": PRODUCT,
            "band": "ST_QA",
            "requested_range": "bytes=0-1023",
            "initial_url": URL,
            "final_host": requests.utils.urlparse(response.url).hostname,
            "http_status": response.status_code,
            "response_bytes": len(response.content),
            "content_type": content_type,
            "content_range": response.headers.get("Content-Range"),
            "authentication_redirect_detected": auth_redirect,
            "direct_pixels_compared": 0,
            "full_scene_downloaded": False,
            "credentials_supplied": False,
            "production_qa_approval_blocker": blocker,
        }
    except requests.RequestException as exc:
        payload = {
            "status": "DEFERRED_PUBLIC_COG_NETWORK_ERROR",
            "generated_at_utc": generated,
            "scope": "ONE_PUBLIC_RANGE_PREFLIGHT_NO_SCENE_DOWNLOAD",
            "attempt_count": 1,
            "retry_count": 0,
            "product_id": PRODUCT,
            "band": "ST_QA",
            "initial_url": URL,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "direct_pixels_compared": 0,
            "full_scene_downloaded": False,
            "credentials_supplied": False,
            "production_qa_approval_blocker": "Direct USGS source-window evidence remains unavailable.",
        }
    write_json(OUT, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
