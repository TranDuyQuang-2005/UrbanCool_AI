"""Authenticated read-only smoke test for a deployed Preview URL."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import httpx


def credentials(path: Path) -> dict[str, str]:
    return dict(line.strip().split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--credentials", type=Path, default=Path(__file__).resolve().parents[1] / ".admin-bootstrap.local")
    args = parser.parse_args()
    login = credentials(args.credentials)
    with httpx.Client(base_url=args.url, timeout=30, follow_redirects=True) as client:
        home = client.get("/")
        home.raise_for_status()
        assert "Kiểm chứng lớp phủ bề mặt" in home.text
        health = client.get("/api/health").json()
        assert health["ok"] and health["samples"] == 400 and health["samples_ready"] == 397
        assert health["confirmed_reviews"] == 6 and health["reference_drafts"] == 397
        assert health["shared_account_ready"] is True
        response = client.post("/api/auth/login", json=login)
        response.raise_for_status()
        session = response.json()
        assert session["account"]["display_name"] == "Tài khoản dùng chung"
        assert client.get("/api/users").status_code == 404
        assert client.get("/api/assignments").status_code == 404
        samples = client.get("/api/samples")
        samples.raise_for_status()
        items = samples.json()["samples"]
        assert len(items) == 400
        assert all("secondary_labels" in item["review"] for item in items if item["review"])
        exported = client.get("/api/exports/reviews.csv")
        exported.raise_for_status()
        assert "secondary_labels" in exported.text.splitlines()[0]
        reviews = {item["sample_id"]: item["review"] for item in items if item["review"]}
        rows = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
        assert len(rows) == len(reviews) == 6
        assert all(json.loads(row["secondary_labels"]) == reviews[row["sample_id"]]["secondary_labels"] for row in rows)
        ready = next(item for item in items if item["scenes"])
        image = client.get(ready["scenes"][0]["context_image_url"])
        image.raise_for_status()
        assert image.headers["content-type"].startswith("image/png") and image.content.startswith(b"\x89PNG")
    print("Preview smoke test passed: shared login, 400 samples, secondary labels, CSV export, references, protected PNG, no management APIs.")


if __name__ == "__main__":
    main()
