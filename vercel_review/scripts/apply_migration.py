"""Apply migration 001 transactionally after verifying a local backup exists."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg


LEGACY_TABLES = ("ai_drafts", "ai_draft_history", "reviews", "review_history")


def counts(connection) -> dict[str, int]:
    return {table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] for table in LEGACY_TABLES}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.apply:
        raise SystemExit("Refusing to migrate without --apply")
    checksum = args.backup.with_suffix(args.backup.suffix + ".sha256")
    if not args.backup.is_file() or not checksum.is_file():
        raise SystemExit("Backup and .sha256 sidecar are required")
    database_url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("POSTGRES_URL/DATABASE_URL is not configured")
    sql = (Path(__file__).resolve().parents[1] / "migrations/001_team_review_workflow.sql").read_text(encoding="utf-8")
    with psycopg.connect(database_url, connect_timeout=10) as connection:
        before = counts(connection)
        connection.execute("SELECT pg_advisory_xact_lock(824601001)")
        connection.execute(sql)
        after = counts(connection)
        if before != after:
            raise RuntimeError(f"Legacy counts changed: before={before}, after={after}")
    print(json.dumps({"migration": "001_team_review_workflow", "legacy_counts_before": before, "legacy_counts_after": after}))


if __name__ == "__main__":
    main()
