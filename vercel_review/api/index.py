"""UrbanCool shared-account land-cover review API."""
from __future__ import annotations

import csv
import hmac
import io
import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import Cookie, Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

try:
    from api.database import connect, team_schema_ready
    from api.security import hash_password, new_token, token_hash, verify_password
except ModuleNotFoundError:  # repository test import path
    from vercel_review.api.database import connect, team_schema_ready
    from vercel_review.api.security import hash_password, new_token, token_hash, verify_password


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "private/data/review_manifest.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
SAMPLES = {sample["sample_id"]: sample for sample in MANIFEST["samples"]}
SESSION_COOKIE = "urbancool_session"
SESSION_HOURS = 12
LABELS = (
    "WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS",
    "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE",
)
CONFIDENCE_LEVELS = ("LOW", "MEDIUM", "HIGH")


class LoginInput(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    password: str = Field(min_length=1, max_length=500)


class BootstrapInput(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    display_name: str = Field(min_length=1, max_length=160)
    password: str = Field(min_length=12, max_length=500)


class ReviewInput(BaseModel):
    sample_id: str
    scene_id: str
    primary_label: str | None = None
    secondary_labels: list[str] = Field(default_factory=list)
    confidence: str
    mixed_cover: bool = False
    uncertain: bool = False
    notes: str = Field(default="", max_length=5000)
    expected_updated_at: str | None = None


app = FastAPI(title="UrbanCool Land-cover Review API", docs_url=None, redoc_url=None)


def now() -> datetime:
    return datetime.now(timezone.utc)


def now_utc() -> str:
    return now().isoformat()


def clean_username(value: str) -> str:
    username = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,79}", username):
        raise HTTPException(422, "Tên đăng nhập không hợp lệ.")
    return username


def require_schema(connection) -> None:
    if not team_schema_ready(connection):
        raise HTTPException(503, "Schema xác thực chưa sẵn sàng.")


def shared_account(connection) -> Any:
    row = connection.execute(
        "SELECT * FROM review_users WHERE is_active=%s ORDER BY created_at_utc,user_id LIMIT 1",
        (True,),
    ).fetchone()
    if not row:
        raise HTTPException(503, "Chưa cấu hình tài khoản đăng nhập chung.")
    return row


def public_account(row: Any) -> dict[str, Any]:
    return {
        "username": row["username"],
        "display_name": "Tài khoản dùng chung",
    }


def audit(connection, actor: str | None, event_type: str, sample_id: str | None = None, payload: dict[str, Any] | None = None) -> None:
    connection.execute(
        "INSERT INTO audit_events(actor_user_id,event_type,sample_id,occurred_at_utc,payload_json) VALUES(%s,%s,%s,%s,%s)",
        (actor, event_type, sample_id, now_utc(), json.dumps(payload or {}, ensure_ascii=False, sort_keys=True)),
    )


def current_user(session_token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None) -> dict[str, Any]:
    if not session_token:
        raise HTTPException(401, "Bạn chưa đăng nhập.")
    with connect() as connection:
        require_schema(connection)
        row = connection.execute(
            """SELECT u.*,s.session_hash,s.csrf_hash,s.expires_at_utc,s.revoked_at_utc
               FROM review_sessions s JOIN review_users u ON u.user_id=s.user_id
               WHERE s.session_hash=%s""",
            (token_hash(session_token),),
        ).fetchone()
        canonical = shared_account(connection)
        if not row or row["user_id"] != canonical["user_id"]:
            raise HTTPException(401, "Phiên đăng nhập không hợp lệ.")
        user = dict(row)
        if user["revoked_at_utc"] or not user["is_active"] or datetime.fromisoformat(user["expires_at_utc"]) <= now():
            raise HTTPException(401, "Phiên đăng nhập đã hết hạn.")
        return user


def mutation_user(
    user: Annotated[dict[str, Any], Depends(current_user)],
    csrf_token: Annotated[str | None, Header(alias="X-CSRF-Token")] = None,
) -> dict[str, Any]:
    if not csrf_token or not hmac.compare_digest(token_hash(csrf_token), user["csrf_hash"]):
        raise HTTPException(403, "CSRF token không hợp lệ.")
    return user


def decode_reference(row: Any | None) -> dict[str, Any] | None:
    if not row:
        return None
    item = dict(row)
    return {
        "proposed_primary_label": item["proposed_primary_label"],
        "confidence": item["confidence"],
        "mixed_cover": bool(item["mixed_cover"]),
        "needs_review": bool(item["needs_review"]),
        "notes": item["notes"],
        "proposal_source": item["proposal_source"],
        "proposed_at_utc": item["proposed_at_utc"],
        "updated_at_utc": item["updated_at_utc"],
    }


def decode_review(row: Any | None) -> dict[str, Any] | None:
    if not row:
        return None
    item = dict(row)
    return {
        "sample_id": item["sample_id"],
        "scene_id": reference_scene_id(item["reference_source"]),
        "primary_label": item["primary_label"],
        "secondary_labels": json.loads(item.get("secondary_labels_json") or "[]"),
        "confidence": item["confidence"],
        "mixed_cover": bool(item["mixed_cover"]),
        "uncertain": bool(item["uncertain"]),
        "notes": item["notes"],
        "reviewed_at_utc": item["reviewed_at_utc"],
        "updated_at_utc": item["updated_at_utc"],
    }


def reference_scene_id(reference_source: str) -> str | None:
    parts = [part.strip() for part in (reference_source or "").split("|")]
    return parts[1] if len(parts) >= 2 else None


def sample_payload(sample: dict[str, Any], review: Any | None, reference: Any | None) -> dict[str, Any]:
    scenes = []
    for scene in sample["scenes"]:
        item = {key: value for key, value in scene.items() if key not in ("context_image_url", "cell_image_url")}
        base = f"/api/reference/{sample['sample_id']}/{scene['reference_scene_id']}"
        item["context_image_url"] = f"{base}/context.png"
        item["cell_image_url"] = f"{base}/cell_500m.png"
        scenes.append(item)
    decoded = decode_review(review)
    if not scenes:
        status = "PENDING_REFERENCE"
    elif decoded and decoded["uncertain"]:
        status = "UNDETERMINED"
    elif decoded:
        status = "COMPLETED"
    else:
        status = "UNPROCESSED"
    return {
        "sample_id": sample["sample_id"],
        "cell_id": sample["cell_id"],
        "sample_latitude": sample["sample_latitude"],
        "sample_longitude": sample["sample_longitude"],
        "former_region": sample.get("former_region"),
        "spatial_block_id": sample.get("spatial_block_id"),
        "google_satellite_url": sample.get("google_satellite_url"),
        "bing_aerial_url": sample.get("bing_aerial_url"),
        "reference_status": sample["reference_status"],
        "scenes": scenes,
        "status": status,
        "reference": decode_reference(reference),
        "review": decoded,
    }


def validate_review(payload: ReviewInput) -> tuple[dict[str, Any], dict[str, Any]]:
    sample = SAMPLES.get(payload.sample_id)
    if not sample:
        raise HTTPException(404, "Sample ID không thuộc bộ 400 mẫu.")
    if not sample["scenes"]:
        raise HTTPException(422, "Mẫu đang thiếu ảnh tham chiếu.")
    scene = next((item for item in sample["scenes"] if item["reference_scene_id"] == payload.scene_id), None)
    if not scene:
        raise HTTPException(422, "Scene ID không thuộc mẫu này.")
    if payload.primary_label is not None and payload.primary_label not in LABELS:
        raise HTTPException(422, "Nhãn lớp phủ không hợp lệ.")
    payload.secondary_labels = list(dict.fromkeys(payload.secondary_labels))
    if any(label not in LABELS for label in payload.secondary_labels):
        raise HTTPException(422, "Lớp phủ phụ không hợp lệ.")
    if payload.primary_label in payload.secondary_labels:
        raise HTTPException(422, "Lớp phủ phụ không được trùng với lớp phủ chính.")
    if payload.confidence not in CONFIDENCE_LEVELS:
        raise HTTPException(422, "Hãy chọn độ tin cậy.")
    if payload.primary_label is None and not payload.uncertain:
        raise HTTPException(422, "Hãy chọn nhãn hoặc đánh dấu Chưa xác định.")
    if payload.uncertain and not payload.notes.strip():
        raise HTTPException(422, "Mẫu Chưa xác định cần có ghi chú.")
    return sample, scene


def build_record(payload: ReviewInput, sample: dict[str, Any], scene: dict[str, Any], current: Any | None, reference: Any | None) -> dict[str, Any]:
    timestamp = now_utc()
    current_item = dict(current) if current else {}
    reference_item = decode_reference(reference)
    return {
        "sample_id": payload.sample_id,
        "cell_id": current_item.get("cell_id", str(sample["cell_id"])),
        "review_type": current_item.get("review_type", "DOMINANT_CELL"),
        "review_status": "REVIEWED",
        # This database column is retained for compatibility/provenance but is never shown in the form.
        "reviewer_id": current_item.get("reviewer_id", "shared-account"),
        "confidence": payload.confidence,
        "reference_status": "VALID",
        "reference_source": f"{scene['reference_product']} | {scene['reference_scene_id']} | {scene['source_item_url']}",
        "reference_image_uri": f"/api/reference/{payload.sample_id}/{scene['reference_scene_id']}/context.png",
        "reference_acquisition_date": scene["acquisition_timestamp"][:10],
        "reference_license": f"{scene['license']} | {scene['license_url']}",
        "image_quality": current_item.get("image_quality", "GOOD"),
        "image_coverage_percent": float(scene["valid_coverage_percent"]),
        "primary_label": payload.primary_label,
        "class_fractions_json": current_item.get("class_fractions_json", "{}"),
        "secondary_labels_json": json.dumps(payload.secondary_labels, ensure_ascii=False),
        "uncertain": payload.uncertain,
        "cloudy": float(scene["cloud_percent"]) > 0,
        "mixed_cover": payload.mixed_cover,
        "notes": payload.notes.strip(),
        "reviewed_at_utc": current_item.get("reviewed_at_utc", timestamp),
        "updated_at_utc": timestamp,
        "ai_draft_source": current_item.get("ai_draft_source") or (reference_item["proposal_source"] if reference_item else None),
        "ai_draft_updated_at": current_item.get("ai_draft_updated_at") or (reference_item["updated_at_utc"] if reference_item else None),
        "ai_draft_snapshot_json": current_item.get("ai_draft_snapshot_json") or (json.dumps(reference_item, ensure_ascii=False, sort_keys=True) if reference_item else None),
    }


def insert_review(connection, record: dict[str, Any]) -> None:
    columns = tuple(record)
    connection.execute(
        f"INSERT INTO reviews ({','.join(columns)}) VALUES ({','.join(['%s'] * len(columns))})",
        tuple(record.values()),
    )


def update_review(connection, record: dict[str, Any]) -> None:
    assignments = ",".join(f"{column}=%s" for column in record if column != "sample_id")
    values = [value for column, value in record.items() if column != "sample_id"] + [record["sample_id"]]
    connection.execute(f"UPDATE reviews SET {assignments} WHERE sample_id=%s", values)


@app.get("/api/health")
def health() -> dict[str, Any]:
    configured = bool(os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL") or os.getenv("REVIEW_SQLITE_PATH"))
    result: dict[str, Any] = {
        "ok": True,
        "samples": len(SAMPLES),
        "samples_ready": MANIFEST["samples_ready"],
        "storage_configured": configured,
        "shared_account_ready": False,
    }
    if not configured:
        return result
    try:
        with connect() as connection:
            result["shared_account_ready"] = bool(team_schema_ready(connection) and shared_account(connection))
            result["confirmed_reviews"] = connection.execute("SELECT COUNT(*) AS count FROM reviews").fetchone()["count"]
            result["reference_drafts"] = connection.execute("SELECT COUNT(*) AS count FROM ai_drafts").fetchone()["count"]
    except Exception as exc:
        result["ok"] = False
        result["storage_error"] = type(exc).__name__
    return result


@app.post("/api/auth/bootstrap", status_code=201)
def bootstrap(payload: BootstrapInput, authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    expected = os.getenv("REVIEW_ACCESS_KEY")
    supplied = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise HTTPException(401, "Khóa bootstrap không hợp lệ.")
    with connect() as connection:
        require_schema(connection)
        if connection.execute("SELECT 1 FROM review_users LIMIT 1").fetchone():
            raise HTTPException(409, "Tài khoản chung đã tồn tại.")
        timestamp, user_id = now_utc(), str(uuid.uuid4())
        username = clean_username(payload.username)
        connection.execute(
            """INSERT INTO review_users(user_id,username,display_name,password_hash,role,is_active,
               created_at_utc,updated_at_utc,created_by) VALUES(%s,%s,%s,%s,'ADMIN',%s,%s,%s,NULL)""",
            (user_id, username, "Tài khoản dùng chung", hash_password(payload.password), True, timestamp, timestamp),
        )
        audit(connection, user_id, "SHARED_ACCOUNT_BOOTSTRAPPED")
    return {"username": username, "display_name": "Tài khoản dùng chung"}


@app.post("/api/auth/login")
def login(payload: LoginInput) -> JSONResponse:
    with connect() as connection:
        require_schema(connection)
        account = shared_account(connection)
        if clean_username(payload.username) != account["username"] or not verify_password(payload.password, account["password_hash"]):
            raise HTTPException(401, "Tên đăng nhập hoặc mật khẩu không đúng.")
        session, csrf = new_token(), new_token()
        created, expires = now(), now() + timedelta(hours=SESSION_HOURS)
        connection.execute(
            "INSERT INTO review_sessions(session_hash,user_id,csrf_hash,created_at_utc,expires_at_utc,revoked_at_utc) VALUES(%s,%s,%s,%s,%s,NULL)",
            (token_hash(session), account["user_id"], token_hash(csrf), created.isoformat(), expires.isoformat()),
        )
        audit(connection, account["user_id"], "LOGIN")
        body = {"account": public_account(account), "csrf_token": csrf, "expires_at_utc": expires.isoformat()}
    response = JSONResponse(body)
    response.set_cookie(
        SESSION_COOKIE, session, max_age=SESSION_HOURS * 3600, httponly=True,
        secure=bool(os.getenv("VERCEL")), samesite="strict", path="/",
    )
    return response


@app.post("/api/auth/logout")
def logout(user: Annotated[dict[str, Any], Depends(mutation_user)]) -> JSONResponse:
    with connect() as connection:
        connection.execute("UPDATE review_sessions SET revoked_at_utc=%s WHERE session_hash=%s", (now_utc(), user["session_hash"]))
        audit(connection, user["user_id"], "LOGOUT")
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@app.get("/api/auth/me")
def me(user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    return public_account(user)


@app.get("/api/samples")
def list_samples(user: Annotated[dict[str, Any], Depends(current_user)]) -> dict[str, Any]:
    del user
    with connect() as connection:
        reviews = {row["sample_id"]: row for row in connection.execute("SELECT * FROM reviews").fetchall()}
        references = {row["sample_id"]: row for row in connection.execute("SELECT * FROM ai_drafts").fetchall()}
    return {
        "samples": [sample_payload(SAMPLES[sample_id], reviews.get(sample_id), references.get(sample_id)) for sample_id in sorted(SAMPLES)]
    }


@app.get("/api/reference/{sample_id}/{scene_id}/{image_name}")
def reference_image(sample_id: str, scene_id: str, image_name: str, user: Annotated[dict[str, Any], Depends(current_user)]) -> FileResponse:
    del user
    if image_name not in ("context.png", "cell_500m.png"):
        raise HTTPException(404, "Không tìm thấy ảnh.")
    sample = SAMPLES.get(sample_id)
    if not sample or not any(scene["reference_scene_id"] == scene_id for scene in sample["scenes"]):
        raise HTTPException(404, "Không tìm thấy ảnh.")
    path = ROOT / "private/reference" / sample_id / scene_id / image_name
    if not path.is_file():
        raise HTTPException(404, "Không tìm thấy ảnh.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/exports/reviews.csv")
def export_reviews(user: Annotated[dict[str, Any], Depends(current_user)]) -> Response:
    """Export only user-confirmed reviews; reference candidates remain separate."""
    del user
    with connect() as connection:
        reviews = connection.execute("SELECT * FROM reviews ORDER BY sample_id").fetchall()
    output = io.StringIO(newline="")
    fieldnames = (
        "sample_id", "scene_id", "primary_label", "secondary_labels", "confidence",
        "mixed_cover", "uncertain", "notes", "reviewed_at_utc", "updated_at_utc",
    )
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in reviews:
        item = dict(row)
        writer.writerow({
            "sample_id": item["sample_id"],
            "scene_id": reference_scene_id(item["reference_source"]),
            "primary_label": item["primary_label"] or "",
            "secondary_labels": item.get("secondary_labels_json") or "[]",
            "confidence": item["confidence"] or "",
            "mixed_cover": bool(item["mixed_cover"]),
            "uncertain": bool(item["uncertain"]),
            "notes": item["notes"],
            "reviewed_at_utc": item["reviewed_at_utc"],
            "updated_at_utc": item["updated_at_utc"],
        })
    return Response(
        content="\ufeff" + output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="urbancool-reviews.csv"'},
    )


@app.put("/api/reviews/{sample_id}")
def save_review(sample_id: str, payload: ReviewInput, user: Annotated[dict[str, Any], Depends(mutation_user)]) -> dict[str, Any]:
    if sample_id != payload.sample_id:
        raise HTTPException(400, "Sample ID trên URL và payload không khớp.")
    sample, scene = validate_review(payload)
    with connect() as connection:
        current = connection.execute("SELECT * FROM reviews WHERE sample_id=%s FOR UPDATE", (sample_id,)).fetchone()
        if current:
            if not payload.expected_updated_at or current["updated_at_utc"] != payload.expected_updated_at:
                raise HTTPException(409, "Dữ liệu đã thay đổi ở trình duyệt khác. Hãy tải lại dữ liệu trước khi lưu.")
        elif payload.expected_updated_at:
            raise HTTPException(409, "Dữ liệu đã thay đổi. Hãy tải lại trước khi lưu.")
        reference = connection.execute("SELECT * FROM ai_drafts WHERE sample_id=%s", (sample_id,)).fetchone()
        record = build_record(payload, sample, scene, current, reference)
        if current:
            update_review(connection, record)
        else:
            insert_review(connection, record)
        connection.execute(
            "INSERT INTO review_history(sample_id,saved_at_utc,payload_json) VALUES(%s,%s,%s)",
            (sample_id, record["updated_at_utc"], json.dumps(record, ensure_ascii=False, sort_keys=True)),
        )
        audit(connection, user["user_id"], "REVIEW_SAVED", sample_id, {"updated_at_utc": record["updated_at_utc"]})
    return {"review": decode_review(record)}
