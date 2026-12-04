"""Report Earth Engine readiness without storing credentials."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from src.data.earth_engine_client import initialize


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    args = parser.parse_args()
    status = initialize(args.project)
    print(json.dumps(asdict(status), indent=2, ensure_ascii=False))
    return 0 if status.status == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())

