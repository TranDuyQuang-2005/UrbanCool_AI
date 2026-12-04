"""Create the first ADMIN and store its generated password in an ignored local file."""
from __future__ import annotations

import argparse
import os
import secrets
import string
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psycopg

try:
    from api.security import hash_password
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from api.security import hash_password


def generated_password(length: int = 24) -> str:
    alphabet = string.ascii_letters + string.digits + "-_.!"
    while True:
        value = "".join(secrets.choice(alphabet) for _ in range(length))
        if any(c.islower() for c in value) and any(c.isupper() for c in value) and any(c.isdigit() for c in value):
            return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default="admin")
    parser.add_argument("--display-name", default="Quản trị UrbanCool")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / ".admin-bootstrap.local")
    args = parser.parse_args()
    database_url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("POSTGRES_URL/DATABASE_URL is not configured")
    password = generated_password()
    timestamp = datetime.now(timezone.utc).isoformat()
    with psycopg.connect(database_url, connect_timeout=10) as connection:
        if connection.execute("SELECT 1 FROM review_users LIMIT 1").fetchone():
            raise SystemExit("A review user already exists; use the ADMIN user-management screen")
        user_id = str(uuid.uuid4())
        connection.execute(
            """INSERT INTO review_users(user_id,username,display_name,password_hash,role,is_active,
               created_at_utc,updated_at_utc,created_by) VALUES(%s,%s,%s,%s,'ADMIN',TRUE,%s,%s,NULL)""",
            (user_id, args.username, args.display_name, hash_password(password), timestamp, timestamp),
        )
        connection.execute(
            "INSERT INTO audit_events(actor_user_id,event_type,sample_id,occurred_at_utc,payload_json) VALUES(%s,'ADMIN_BOOTSTRAPPED',NULL,%s,%s)",
            (user_id, timestamp, '{"method":"local-secure-bootstrap"}'),
        )
    args.output.write_text(f"username={args.username}\npassword={password}\n", encoding="utf-8")
    print(f"Created ADMIN '{args.username}'. Credentials were written to ignored local file: {args.output}")


if __name__ == "__main__":
    main()
