"""Read-only inventory for the configured UrbanCool review database.

The script intentionally never prints credentials or executes DDL/DML.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse

import psycopg


KNOWN_TABLES = {
    "reviews",
    "review_history",
    "ai_drafts",
    "ai_draft_history",
    "review_users",
    "sample_assignments",
    "assignment_history",
    "review_submissions",
    "audit_events",
}


def main() -> None:
    database_url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("POSTGRES_URL/DATABASE_URL is not configured")

    parsed = urlparse(database_url)
    result: dict[str, object] = {
        "host": parsed.hostname,
        "port": parsed.port,
        "database": parsed.path.lstrip("/"),
        "tables": [],
        "counts": {},
        "columns": {},
    }
    with psycopg.connect(database_url, connect_timeout=10) as connection:
        connection.autocommit = False
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
            tables = [row[0] for row in cursor.fetchall()]
            result["tables"] = tables
            for table in tables:
                if table in KNOWN_TABLES:
                    cursor.execute(f'SELECT COUNT(*) FROM "{table}"')
                    result["counts"][table] = cursor.fetchone()[0]
            cursor.execute(
                "SELECT table_name, column_name, data_type, is_nullable "
                "FROM information_schema.columns WHERE table_schema = 'public' "
                "ORDER BY table_name, ordinal_position"
            )
            for table, name, data_type, nullable in cursor.fetchall():
                if table in KNOWN_TABLES:
                    result["columns"].setdefault(table, []).append(
                        {"name": name, "type": data_type, "nullable": nullable}
                    )
        connection.rollback()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
