"""Database adapters and schema checks for the review API."""
from __future__ import annotations

import os
import sqlite3
from typing import Any

import psycopg
from fastapi import HTTPException
from psycopg.rows import dict_row


TEAM_TABLES = {
    "review_users", "review_sessions", "sample_assignments", "assignment_history",
    "review_submissions", "audit_events",
}


class SQLiteConnection:
    """Test-only adapter; SQLite is rejected whenever VERCEL is present."""

    def __init__(self, path: str):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row

    def execute(self, statement: str, parameters: Any = ()):
        statement = statement.replace("%s", "?").replace(" FOR UPDATE", "")
        return self.connection.execute(statement, parameters)

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        if exception_type:
            self.connection.rollback()
        else:
            self.connection.commit()
        self.connection.close()


def database_url() -> str:
    value = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not value:
        raise HTTPException(503, "Chưa cấu hình PostgreSQL; chức năng lưu bị khóa.")
    return value


def connect():
    sqlite_path = os.getenv("REVIEW_SQLITE_PATH")
    if sqlite_path:
        if os.getenv("VERCEL"):
            raise HTTPException(503, "Không được dùng SQLite làm dữ liệu chính trên Vercel.")
        connection = SQLiteConnection(sqlite_path)
        ensure_sqlite_schema(connection)
        return connection
    return psycopg.connect(database_url(), row_factory=dict_row, connect_timeout=8)


def ensure_sqlite_schema(connection: SQLiteConnection) -> None:
    statements = [
        """CREATE TABLE IF NOT EXISTS reviews (
            sample_id TEXT PRIMARY KEY, cell_id TEXT NOT NULL, review_type TEXT NOT NULL,
            review_status TEXT NOT NULL, reviewer_id TEXT NOT NULL, confidence TEXT,
            reference_status TEXT NOT NULL, reference_source TEXT NOT NULL,
            reference_image_uri TEXT NOT NULL, reference_acquisition_date TEXT NOT NULL,
            reference_license TEXT NOT NULL, image_quality TEXT NOT NULL,
            image_coverage_percent REAL, primary_label TEXT, class_fractions_json TEXT NOT NULL,
            secondary_labels_json TEXT NOT NULL DEFAULT '[]', uncertain INTEGER NOT NULL,
            cloudy INTEGER NOT NULL, mixed_cover INTEGER NOT NULL, notes TEXT NOT NULL,
            reviewed_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL,
            ai_draft_source TEXT, ai_draft_updated_at TEXT, ai_draft_snapshot_json TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS review_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL,
            saved_at_utc TEXT NOT NULL, payload_json TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS ai_drafts (
            sample_id TEXT PRIMARY KEY, proposed_primary_label TEXT,
            secondary_labels_json TEXT NOT NULL, confidence TEXT, mixed_cover INTEGER NOT NULL,
            needs_review INTEGER NOT NULL, draft_status TEXT NOT NULL, notes TEXT NOT NULL,
            scene_ids_json TEXT NOT NULL, proposal_source TEXT NOT NULL,
            proposed_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS ai_draft_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL,
            saved_at_utc TEXT NOT NULL, payload_json TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS review_users (
            user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL, role TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1,
            created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL, created_by TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS review_sessions (
            session_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, csrf_hash TEXT NOT NULL,
            created_at_utc TEXT NOT NULL, expires_at_utc TEXT NOT NULL, revoked_at_utc TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS sample_assignments (
            sample_id TEXT PRIMARY KEY, reviewer_id TEXT NOT NULL, status TEXT NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1, assigned_at_utc TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL, assigned_by TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS assignment_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL,
            reviewer_id TEXT, action TEXT NOT NULL, actor_user_id TEXT NOT NULL,
            saved_at_utc TEXT NOT NULL, payload_json TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS review_submissions (
            submission_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL UNIQUE,
            reviewer_id TEXT NOT NULL, status TEXT NOT NULL, review_type TEXT NOT NULL,
            confidence TEXT, scene_id TEXT NOT NULL, primary_label TEXT,
            secondary_labels_json TEXT NOT NULL DEFAULT '[]',
            class_fractions_json TEXT NOT NULL DEFAULT '{}', uncertain INTEGER NOT NULL DEFAULT 0,
            mixed_cover INTEGER NOT NULL DEFAULT 0, notes TEXT NOT NULL DEFAULT '',
            quality_confirmed INTEGER NOT NULL DEFAULT 0,
            reference_revealed INTEGER NOT NULL DEFAULT 0,
            admin_feedback TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 1,
            created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL,
            submitted_at_utc TEXT, decided_at_utc TEXT, decided_by TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS audit_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT, actor_user_id TEXT,
            event_type TEXT NOT NULL, sample_id TEXT, occurred_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )""",
    ]
    for statement in statements:
        connection.execute(statement)


def team_schema_ready(connection) -> bool:
    if isinstance(connection, SQLiteConnection):
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        names = {row["name"] for row in rows}
    else:
        rows = connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public'"
        ).fetchall()
        names = {row["table_name"] for row in rows}
    return TEAM_TABLES.issubset(names)
