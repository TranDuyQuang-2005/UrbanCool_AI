"""Compatibility entry point for the validated streaming master rebuild.

The former implementation concatenated every partition in memory and required
GeoPandas. Keep this historical command name, but route it to the Phase-14
staging/validation/atomic-promotion pipeline.
"""
from __future__ import annotations

from prepare_phase14_data import main


if __name__ == "__main__":
    raise SystemExit(main())
