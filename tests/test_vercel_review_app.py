"""Regression tests for the simplified shared-account Vercel review app."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sqlite3
import struct
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "vercel_review"
MANIFEST_PATH = WEB_ROOT / "private/data/review_manifest.json"
PASSWORD = "Shared-password-2026"


def load_api():
    spec = importlib.util.spec_from_file_location("urbancool_shared_api", WEB_ROOT / "api/index.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def login(client: TestClient) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": "shared", "password": PASSWORD})
    assert response.status_code == 200, response.text
    assert response.json()["account"] == {"username": "shared", "display_name": "Tài khoản dùng chung"}
    return {"X-CSRF-Token": response.json()["csrf_token"]}


def setup_app(tmp_path, monkeypatch):
    database = tmp_path / "shared.sqlite3"
    monkeypatch.setenv("REVIEW_SQLITE_PATH", str(database))
    monkeypatch.setenv("REVIEW_ACCESS_KEY", "bootstrap-key")
    monkeypatch.delenv("VERCEL", raising=False)
    api = load_api()
    client = TestClient(api.app)
    created = client.post(
        "/api/auth/bootstrap", headers={"Authorization": "Bearer bootstrap-key"},
        json={"username": "shared", "display_name": "ignored", "password": PASSWORD},
    )
    assert created.status_code == 201, created.text
    headers = login(client)
    return api, database, client, headers


def seed_reference_drafts(database: Path, api) -> None:
    timestamp = "2026-01-01T00:00:00+00:00"
    with sqlite3.connect(database) as connection:
        for sample in api.MANIFEST["samples"]:
            if not sample["scenes"]:
                continue
            connection.execute(
                """INSERT INTO ai_drafts(sample_id,proposed_primary_label,secondary_labels_json,
                   confidence,mixed_cover,needs_review,draft_status,notes,scene_ids_json,
                   proposal_source,proposed_at_utc,updated_at_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sample["sample_id"], "BUILT", "[]", "MEDIUM", 0, 0, "AI_PROPOSED",
                 "Ghi chú tham khảo", json.dumps([s["reference_scene_id"] for s in sample["scenes"]]),
                 "Model A · fixture-v1", timestamp, timestamp),
            )
            connection.execute(
                "INSERT INTO ai_draft_history(sample_id,saved_at_utc,payload_json) VALUES(?,?,?)",
                (sample["sample_id"], timestamp, "{}"),
            )


def seed_confirmed(database: Path, api, count: int = 6) -> list[str]:
    ready = [sample for sample in api.MANIFEST["samples"] if sample["scenes"]][:count]
    timestamp = "2026-01-02T00:00:00+00:00"
    with sqlite3.connect(database) as connection:
        for sample in ready:
            scene = sample["scenes"][0]
            values = (
                sample["sample_id"], str(sample["cell_id"]), "DOMINANT_CELL", "REVIEWED",
                "historical-reviewer", "HIGH", "VALID",
                f"{scene['reference_product']} | {scene['reference_scene_id']} | {scene['source_item_url']}",
                scene["context_image_url"], scene["acquisition_timestamp"][:10], scene["license"],
                "GOOD", 100.0, "TREES", "{}", "[]", 0, 0, 0, "historical", timestamp, timestamp,
            )
            connection.execute(
                """INSERT INTO reviews(sample_id,cell_id,review_type,review_status,reviewer_id,
                   confidence,reference_status,reference_source,reference_image_uri,
                   reference_acquisition_date,reference_license,image_quality,image_coverage_percent,
                   primary_label,class_fractions_json,secondary_labels_json,uncertain,cloudy,mixed_cover,
                   notes,reviewed_at_utc,updated_at_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", values,
            )
            connection.execute(
                "INSERT INTO review_history(sample_id,saved_at_utc,payload_json) VALUES(?,?,?)",
                (sample["sample_id"], timestamp, "{}"),
            )
    return [sample["sample_id"] for sample in ready]


def review_payload(sample: dict, **updates) -> dict:
    payload = {
        "sample_id": sample["sample_id"],
        "scene_id": sample["scenes"][0]["reference_scene_id"],
        "primary_label": "TREES",
        "secondary_labels": [],
        "confidence": "HIGH",
        "mixed_cover": False,
        "uncertain": False,
        "notes": "Nhận định kiểm chứng độc lập",
        "expected_updated_at": None,
    }
    payload.update(updates)
    return payload


def test_bundle_keeps_400_ids_397_images_and_private_assets():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["samples_total"] == 400
    assert manifest["samples_ready"] == 397
    assert manifest["samples_pending_reference"] == 3
    assert len({sample["sample_id"] for sample in manifest["samples"]}) == 400
    scenes = [scene for sample in manifest["samples"] for scene in sample["scenes"]]
    assert len(scenes) == 777
    first = scenes[0]
    for url_key, checksum_key in (("context_image_url", "context_sha256"), ("cell_image_url", "cell_sha256")):
        path = WEB_ROOT / "private" / first[url_key].lstrip("/")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == first[checksum_key]
        raw = path.read_bytes()[:24]
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert all(value > 0 for value in struct.unpack(">II", raw[16:24]))
    assert not (WEB_ROOT / "public/reference").exists()
    assert not (WEB_ROOT / "public/data/review_manifest.json").exists()


def test_ui_has_only_shared_login_direct_save_and_required_filters():
    html = (WEB_ROOT / "public/index.html").read_text(encoding="utf-8")
    javascript = (WEB_ROOT / "public/app.js").read_text(encoding="utf-8")
    combined = html + javascript
    for text in ("Tài khoản dùng chung", "Lưu và tiếp theo", "Chưa xử lý", "Đã hoàn thành", "Chưa xác định", "Thiếu ảnh", "Nhãn tham khảo"):
        assert text in combined
    for forbidden in ("Reviewer ID", "Người thực hiện", "Phân công mẫu", "Thành viên", "Gửi đánh giá", "Chờ phê duyệt", "Phê duyệt chính thức", "Yêu cầu kiểm tra lại"):
        assert forbidden not in combined
    assert "/api/reviews/" in javascript
    assert "Lớp phủ phụ" in html
    assert 'id="secondary-labels"' in html
    assert 'name="secondary"' in javascript
    assert "/api/exports/reviews.csv" in javascript
    assert "/api/assignments" not in javascript and "/api/users" not in javascript and "/submit" not in javascript


def test_only_first_active_account_can_log_in_and_management_endpoints_are_gone(tmp_path, monkeypatch):
    api, database, client, _headers = setup_app(tmp_path, monkeypatch)
    with sqlite3.connect(database) as connection:
        stored = connection.execute("SELECT password_hash FROM review_users WHERE username='shared'").fetchone()[0]
        assert stored.startswith("scrypt$") and PASSWORD not in stored
        connection.execute(
            """INSERT INTO review_users(user_id,username,display_name,password_hash,role,is_active,
               created_at_utc,updated_at_utc) VALUES('second','second','Second',?,'REVIEWER',1,
               '2027-01-01T00:00:00+00:00','2027-01-01T00:00:00+00:00')""",
            (api.hash_password("Second-password-2026"),),
        )
    rejected = TestClient(api.app).post("/api/auth/login", json={"username": "second", "password": "Second-password-2026"})
    assert rejected.status_code == 401
    assert client.get("/api/users").status_code == 404
    assert client.get("/api/assignments").status_code == 404


def test_all_samples_and_reference_information_are_available_after_shared_login(tmp_path, monkeypatch):
    api, database, client, _headers = setup_app(tmp_path, monkeypatch)
    seed_reference_drafts(database, api)
    seed_confirmed(database, api)
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()["samples"]
    assert len(samples) == 400
    assert sum(sample["status"] == "COMPLETED" for sample in samples) == 6
    assert sum(sample["status"] == "UNPROCESSED" for sample in samples) == 391
    assert sum(sample["status"] == "PENDING_REFERENCE" for sample in samples) == 3
    reference = next(sample["reference"] for sample in samples if sample["reference"])
    assert reference["proposed_primary_label"] == "BUILT"
    assert reference["notes"] == "Ghi chú tham khảo"
    assert "reviewer_id" not in json.dumps(samples)


def test_direct_save_does_not_copy_reference_and_appends_history(tmp_path, monkeypatch):
    api, database, client, headers = setup_app(tmp_path, monkeypatch)
    seed_reference_drafts(database, api)
    sample = next(item for item in api.MANIFEST["samples"] if item["scenes"])
    response = client.put(f"/api/reviews/{sample['sample_id']}", headers=headers, json=review_payload(sample, primary_label="TREES"))
    assert response.status_code == 200, response.text
    assert response.json()["review"]["primary_label"] == "TREES"
    assert "reviewer_id" not in response.text
    with sqlite3.connect(database) as connection:
        stored = connection.execute(
            "SELECT primary_label,reviewer_id,ai_draft_source FROM reviews WHERE sample_id=?", (sample["sample_id"],)
        ).fetchone()
        assert stored == ("TREES", "shared-account", "Model A · fixture-v1")
        assert connection.execute("SELECT COUNT(*) FROM review_history").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM ai_drafts").fetchone()[0] == 397
        assert connection.execute("SELECT COUNT(*) FROM ai_draft_history").fetchone()[0] == 397


def test_secondary_labels_save_reload_and_csv_stay_distinct_from_reference(tmp_path, monkeypatch):
    api, database, client, headers = setup_app(tmp_path, monkeypatch)
    seed_reference_drafts(database, api)
    sample = next(item for item in api.MANIFEST["samples"] if item["scenes"])
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE ai_drafts SET secondary_labels_json=? WHERE sample_id=?",
            ('["BARE"]', sample["sample_id"]),
        )
    saved = client.put(
        f"/api/reviews/{sample['sample_id']}", headers=headers,
        json=review_payload(sample, primary_label="TREES", secondary_labels=["GRASS", "CROPS"], mixed_cover=True),
    )
    assert saved.status_code == 200, saved.text
    review = saved.json()["review"]
    assert review["secondary_labels"] == ["GRASS", "CROPS"]
    assert review["mixed_cover"] is True

    reloaded = next(
        item for item in client.get("/api/samples").json()["samples"]
        if item["sample_id"] == sample["sample_id"]
    )
    assert reloaded["review"]["secondary_labels"] == ["GRASS", "CROPS"]
    assert "secondary_labels" not in reloaded["reference"]
    with sqlite3.connect(database) as connection:
        official, reference = connection.execute(
            """SELECT r.secondary_labels_json,a.secondary_labels_json
               FROM reviews r JOIN ai_drafts a ON a.sample_id=r.sample_id
               WHERE r.sample_id=?""", (sample["sample_id"],),
        ).fetchone()
    assert json.loads(official) == ["GRASS", "CROPS"]
    assert json.loads(reference) == ["BARE"]

    exported = client.get("/api/exports/reviews.csv")
    assert exported.status_code == 200
    rows = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
    assert len(rows) == 1
    assert json.loads(rows[0]["secondary_labels"]) == ["GRASS", "CROPS"]
    assert rows[0]["mixed_cover"] == "True"
    assert "BARE" not in rows[0]["secondary_labels"]


def test_secondary_labels_are_optional_validated_and_cannot_equal_primary(tmp_path, monkeypatch):
    api, _database, client, headers = setup_app(tmp_path, monkeypatch)
    ready = [sample for sample in api.MANIFEST["samples"] if sample["scenes"]]
    empty = client.put(
        f"/api/reviews/{ready[0]['sample_id']}", headers=headers,
        json=review_payload(ready[0], secondary_labels=[]),
    )
    assert empty.status_code == 200
    assert empty.json()["review"]["secondary_labels"] == []
    duplicate_primary = client.put(
        f"/api/reviews/{ready[1]['sample_id']}", headers=headers,
        json=review_payload(ready[1], primary_label="TREES", secondary_labels=["TREES"]),
    )
    assert duplicate_primary.status_code == 422
    invalid = client.put(
        f"/api/reviews/{ready[2]['sample_id']}", headers=headers,
        json=review_payload(ready[2], secondary_labels=["NOT_A_DYNAMIC_WORLD_CLASS"]),
    )
    assert invalid.status_code == 422


def test_two_browsers_on_same_account_get_conflict_instead_of_overwrite(tmp_path, monkeypatch):
    api, _database, first, headers_first = setup_app(tmp_path, monkeypatch)
    second = TestClient(api.app)
    headers_second = login(second)
    sample = next(item for item in api.MANIFEST["samples"] if item["scenes"])
    stale_payload = review_payload(sample, primary_label="TREES")
    saved = first.put(f"/api/reviews/{sample['sample_id']}", headers=headers_first, json=stale_payload)
    assert saved.status_code == 200
    conflict = second.put(
        f"/api/reviews/{sample['sample_id']}", headers=headers_second,
        json={**stale_payload, "primary_label": "GRASS"},
    )
    assert conflict.status_code == 409
    assert "tải lại" in conflict.json()["detail"].lower()
    latest = second.get("/api/samples").json()["samples"]
    current = next(item for item in latest if item["sample_id"] == sample["sample_id"])
    assert current["review"]["primary_label"] == "TREES"


def test_updating_one_of_six_reviews_preserves_count_identity_and_history(tmp_path, monkeypatch):
    api, database, client, headers = setup_app(tmp_path, monkeypatch)
    seed_reference_drafts(database, api)
    confirmed = seed_confirmed(database, api)
    sample = api.SAMPLES[confirmed[0]]
    current = next(item for item in client.get("/api/samples").json()["samples"] if item["sample_id"] == confirmed[0])
    response = client.put(
        f"/api/reviews/{confirmed[0]}", headers=headers,
        json=review_payload(sample, primary_label="GRASS", expected_updated_at=current["review"]["updated_at_utc"]),
    )
    assert response.status_code == 200, response.text
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 6
        assert connection.execute("SELECT COUNT(*) FROM review_history").fetchone()[0] == 7
        updated = connection.execute("SELECT primary_label,reviewer_id FROM reviews WHERE sample_id=?", (confirmed[0],)).fetchone()
        assert updated == ("GRASS", "historical-reviewer")


def test_same_shared_account_can_save_different_samples_concurrently(tmp_path, monkeypatch):
    api, _database, first, headers_first = setup_app(tmp_path, monkeypatch)
    second = TestClient(api.app)
    headers_second = login(second)
    ready = [sample for sample in api.MANIFEST["samples"] if sample["scenes"]][:2]

    def save(item):
        client, headers, sample = item
        return client.put(f"/api/reviews/{sample['sample_id']}", headers=headers, json=review_payload(sample)).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(save, ((first, headers_first, ready[0]), (second, headers_second, ready[1]))))
    assert statuses == [200, 200]
