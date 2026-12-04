"""Canonical executable wrapper using the exportable Phase-11 graph."""
from src.data.phase11_export import build_exportable_observations
import scripts.manage_phase11_tranche as manager

manager.build_monthly_observations = build_exportable_observations

if __name__ == "__main__":
    raise SystemExit(manager.main())
