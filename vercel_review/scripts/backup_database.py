"""Create a credential-free gzip JSON backup of the four legacy review tables."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg.rows import dict_row


TABLES = ("ai_drafts", "ai_draft_history", "reviews", "review_history")


def create_backup(output: Path) -> dict[str, int]:
    database_url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("POSTGRES_URL/DATABASE_URL is not configured")
    payload: dict[str, object] = {
        "format": "urbancool-review-backup-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tables": {},
    }
    counts: dict[str, int] = {}
    with psycopg.connect(database_url, row_factory=dict_row, connect_timeout=10) as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        for table in TABLES:
            rows = [dict(row) for row in connection.execute(f'SELECT * FROM "{table}" ORDER BY 1').fetchall()]
            payload["tables"][table] = rows
            counts[table] = len(rows)
        connection.rollback()
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wb", compresslevel=9) as stream:
        stream.write(body)
    output.with_suffix(output.suffix + ".sha256").write_text(
        hashlib.sha256(output.read_bytes()).hexdigest() + "  " + output.name + "\n", encoding="ascii"
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path(__file__).resolve().parents[1] / "backups" / f"pre_migration_{timestamp}.json.gz"
    counts = create_backup(output)
    print(json.dumps({"backup": str(output), "counts": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
