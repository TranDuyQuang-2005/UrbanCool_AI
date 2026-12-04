"""Production-like smoke test; always removes its marked test review/history."""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import psycopg


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "vercel_review"
BASE_URL = os.getenv(
    "URBANCOOL_REVIEW_BASE_URL",
    "https://urbancool-landcover-review.vercel.app",
)
MARKER = "URBANCOOL_VERCEL_SMOKE_TEST_DELETE_ME"


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"').replace("\\n", "\n")
    return values


def main() -> None:
    key = (WEB / ".review-access-key.local").read_text(encoding="utf-8").strip()
    env = read_env(WEB / ".env.local")
    database_url = env.get("POSTGRES_URL") or env.get("DATABASE_URL")
    if not key or not database_url:
        raise RuntimeError("Missing local access key or Postgres connection")
    manifest = json.loads((WEB / "private/data/review_manifest.json").read_text(encoding="utf-8"))
    sample = next(item for item in manifest["samples"] if item["scenes"])
    identifier = sample["sample_id"]
    payload = {
        "sample_id": identifier,
        "review_type": "DOMINANT_CELL",
        "reviewer_id": "VERCEL_SMOKE_TEST",
        "confidence": "LOW",
        "scene_id": sample["scenes"][0]["reference_scene_id"],
        "primary_label": "BARE",
        "class_fractions": {},
        "quality_confirmed": True,
        "uncertain": True,
        "mixed_cover": False,
        "notes": MARKER,
    }
    headers = {"Authorization": f"Bearer {key}"}
    created = False
    try:
        with httpx.Client(base_url=BASE_URL, timeout=30) as client:
            assert client.get("/api/reviews").status_code == 401
            assert client.get("/api/reviews", headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert client.get("/api/export.csv").status_code == 401
            assert client.post("/api/reviews", json=payload).status_code == 401
            assert client.post(
                "/api/reviews", headers={"Authorization": "Bearer wrong"}, json=payload
            ).status_code == 401
            print("missing_key=BLOCKED wrong_key=BLOCKED")
            before = client.get("/api/reviews", headers=headers)
            before.raise_for_status()
            if any(item["sample_id"] == identifier for item in before.json()["reviews"]):
                raise RuntimeError(f"Refusing to overwrite existing review: {identifier}")
            response = client.post("/api/reviews", headers=headers, json=payload)
            response.raise_for_status()
            created = True
            reloaded = client.get("/api/reviews", headers=headers)
            reloaded.raise_for_status()
            stored = next(item for item in reloaded.json()["reviews"] if item["sample_id"] == identifier)
            assert stored["notes"] == MARKER and stored["primary_label"] == "BARE"
            export = client.get("/api/export.csv", headers=headers)
            export.raise_for_status()
            assert MARKER in export.text and identifier in export.text
            print("authorized_read=PASS save=PASS reload=PASS export=PASS")
    finally:
        if created:
            with psycopg.connect(database_url) as connection:
                row = connection.execute(
                    "SELECT notes FROM reviews WHERE sample_id=%s FOR UPDATE", (identifier,)
                ).fetchone()
                if row and row[0] != MARKER:
                    raise RuntimeError("Smoke-test row changed; refusing cleanup")
                connection.execute(
                    "DELETE FROM review_history WHERE sample_id=%s AND payload_json LIKE %s",
                    (identifier, f"%{MARKER}%"),
                )
                connection.execute(
                    "DELETE FROM reviews WHERE sample_id=%s AND notes=%s", (identifier, MARKER)
                )
                remaining = connection.execute(
                    "SELECT COUNT(*) FROM reviews WHERE sample_id=%s", (identifier,)
                ).fetchone()[0]
                history = connection.execute(
                    "SELECT COUNT(*) FROM review_history WHERE sample_id=%s AND payload_json LIKE %s",
                    (identifier, f"%{MARKER}%"),
                ).fetchone()[0]
                assert remaining == 0 and history == 0
            print("test_cleanup=PASS")


if __name__ == "__main__":
    main()
