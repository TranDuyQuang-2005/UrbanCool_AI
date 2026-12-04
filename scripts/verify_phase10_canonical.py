"""One-row live smoke test for the canonical phase-10 entry point."""
import json

import ee

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.phase10_features import build_monthly_observations


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    result = build_monthly_observations(
        projected_ee_grid(cell_ids={"1368_2400"}), 2024, 1
    ).first().getInfo()["properties"]
    required = ["lst_median_c", "ndvi", "dw_source", "population_total", "climate_source"]
    missing = [name for name in required if name not in result]
    payload = {"status": "PASS" if not missing else "FAIL", "cell_id": result.get("cell_id"),
               "year": result.get("year"), "month": result.get("month"),
               "dw_source": result.get("dw_source"), "climate_source": result.get("climate_source"),
               "missing_required_columns": missing}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
