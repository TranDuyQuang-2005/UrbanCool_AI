"""Generate and install the review access key without printing the secret."""
from __future__ import annotations

import os
import secrets
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "vercel_review"
LOCAL_KEY = PROJECT / ".review-access-key.local"


def main() -> None:
    key = secrets.token_urlsafe(36)
    LOCAL_KEY.write_text(key + "\n", encoding="utf-8")
    try:
        os.chmod(LOCAL_KEY, 0o600)
    except OSError:
        pass
    subprocess.run(
        [
            "npx.cmd", "--yes", "vercel@latest", "env", "add", "REVIEW_ACCESS_KEY",
            "--cwd", str(PROJECT), "--environment", "production,preview,development",
            "--type", "secret", "--value", key, "--yes", "--force",
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"REVIEW_ACCESS_KEY configured; local copy: {LOCAL_KEY}")


if __name__ == "__main__":
    main()
