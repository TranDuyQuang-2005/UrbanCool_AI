"""Thin project CLI for repeatable PowerShell workflows."""
from __future__ import annotations

import argparse
import subprocess
import sys


COMMANDS = {
    "check-env": [sys.executable, "scripts/check_environment.py"],
    "check-ee": [sys.executable, "scripts/check_earth_engine.py"],
    "verify-pilot": [sys.executable, "verify_stage06.py"],
    "train-estimation": [sys.executable, "run_stage06.py", "--input", "data/UrbanCool_2022_2025_Integrated_Audited.csv", "--out", "."],
    "train-forecasting": [sys.executable, "scripts/train_forecasting.py"],
    "run-tests": [sys.executable, "-m", "pytest"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="UrbanCool AI command runner")
    parser.add_argument("command", choices=sorted(COMMANDS))
    args, remainder = parser.parse_known_args()
    return subprocess.run([*COMMANDS[args.command], *remainder], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

