"""Read-only adapter for the verified Phase 18 Annual 2025 products.

The adapter deliberately exposes observed, missing, hotspot and research-model
roles separately.  It never substitutes a model prediction for an observed LST
and never treats missing support as a non-hotspot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.parquet as pq


ANNUAL_YEAR = 2025
EXPECTED_CELLS = 27_962
EXPECTED_MONTH_ROWS = EXPECTED_CELLS
EXPECTED_ANNUAL_ROWS = EXPECTED_CELLS * 12


class Annual2025Adapter:
    """Column-projected access to canonical Annual 2025 artifacts."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.report_root = self.root / "reports" / "phase18_annual"
        self.observed_path = self.report_root / "full_city_2025_observed_lst.parquet"
        self.hotspot_path = self.report_root / "full_city_2025_persistent_hotspot.parquet"
        self.grid_path = self.root / "data" / "full_city" / "master" / "grid_catalog.parquet"
        self.audit_path = self.report_root / "full_city_2025_audit.json"
        self.model_summary_path = self.report_root / "model_a_research_summary.json"
        self._require_sources()

    def _require_sources(self) -> None:
        missing = [
            str(path)
            for path in (
                self.observed_path,
                self.hotspot_path,
                self.grid_path,
                self.audit_path,
                self.model_summary_path,
            )
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing canonical Annual 2025 artifacts: {missing}")

    @staticmethod
    def _validate_month(month: int) -> int:
        month = int(month)
        if month not in range(1, 13):
            raise ValueError("month must be in 1..12")
        return month

    def audit(self) -> dict[str, object]:
        value = json.loads(self.audit_path.read_text(encoding="utf-8-sig"))
        if int(value.get("rows", -1)) != EXPECTED_ANNUAL_ROWS:
            raise ValueError("Annual audit row count does not match 27,962 x 12")
        return value

    def available_periods(self) -> list[str]:
        return [f"{ANNUAL_YEAR}-{month:02d}" for month in range(1, 13)]

    def monthly_observations(
        self,
        month: int,
        *,
        cell_ids: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Return one real Annual 2025 month with explicit missingness fields."""

        month = self._validate_month(month)
        columns = [
            "cell_id",
            "year",
            "month",
            "accepted_observed_lst_c",
            "accepted_qa5",
            "valid_fraction_analysis_geometry",
            "relative_hotspot",
            "observed_rank_percentile",
            "observed_status",
            "missingness_reason",
            "quality_flag",
            "scene_count_l2sp",
            "annual_task_key",
        ]
        frame = pq.read_table(
            self.observed_path,
            columns=columns,
            filters=[("year", "=", ANNUAL_YEAR), ("month", "=", month)],
        ).to_pandas()
        if len(frame) != EXPECTED_MONTH_ROWS or frame["cell_id"].nunique() != EXPECTED_CELLS:
            raise ValueError(f"Canonical month {month} is not a complete 27,962-cell slot table")
        if cell_ids is not None:
            selected = {str(value) for value in cell_ids}
            frame = frame[frame["cell_id"].astype(str).isin(selected)]
        return frame.reset_index(drop=True)

    def cell_time_series(self, cell_id: str) -> pd.DataFrame:
        cell_id = str(cell_id)
        columns = [
            "cell_id",
            "year",
            "month",
            "accepted_observed_lst_c",
            "accepted_qa5",
            "valid_fraction_analysis_geometry",
            "relative_hotspot",
            "observed_status",
            "missingness_reason",
            "quality_flag",
        ]
        frame = pq.read_table(
            self.observed_path,
            columns=columns,
            filters=[("cell_id", "=", cell_id)],
        ).to_pandas()
        if frame.empty:
            raise KeyError(f"Unknown cell_id: {cell_id}")
        if len(frame) != 12:
            raise ValueError(f"Cell {cell_id} does not have exactly 12 Annual 2025 slots")
        return frame.sort_values(["year", "month"]).reset_index(drop=True)

    def annual_hotspots(self, *, cell_ids: Iterable[str] | None = None) -> pd.DataFrame:
        frame = pq.read_table(self.hotspot_path).to_pandas()
        if len(frame) != EXPECTED_CELLS or frame["cell_id"].nunique() != EXPECTED_CELLS:
            raise ValueError("Persistent-hotspot table is not one row per official grid cell")
        if cell_ids is not None:
            selected = {str(value) for value in cell_ids}
            frame = frame[frame["cell_id"].astype(str).isin(selected)]
        return frame.reset_index(drop=True)

    def grid_catalog(self, *, include_geometry: bool = False) -> pd.DataFrame:
        columns = [
            "cell_id",
            "grid_col",
            "grid_row",
            "boundary_intersection_ratio",
            "is_boundary_cell",
            "former_region",
            "spatial_block_id",
        ]
        if include_geometry:
            columns.append("geometry")
        frame = pq.read_table(self.grid_path, columns=columns).to_pandas()
        if len(frame) != EXPECTED_CELLS or frame["cell_id"].nunique() != EXPECTED_CELLS:
            raise ValueError("Grid catalog is not the official 27,962-cell catalog")
        return frame

    def model_a_research_summary(self) -> dict[str, object]:
        value = json.loads(self.model_summary_path.read_text(encoding="utf-8-sig"))
        value["display_role"] = "RESEARCH_ONLY_NOT_OPERATIONAL"
        value["predictions_are_observations"] = False
        return value

    def status_summary(self) -> dict[str, object]:
        audit = self.audit()
        hotspot = self.annual_hotspots()
        return {
            "dataset_status": audit["status"],
            "year": ANNUAL_YEAR,
            "periods": self.available_periods(),
            "cells": int(audit["cells"]),
            "rows": int(audit["rows"]),
            "accepted_observations": int(audit["accepted"]),
            "missing_observations": int(audit["missing"]),
            "coverage": float(audit["coverage"]),
            "annual_hotspot_status_counts": hotspot["status"].value_counts(dropna=False).to_dict(),
            "observed_estimated_separation": bool(audit["observed_estimated_separation"]),
            "model_a_role": "RESEARCH_ONLY_NOT_OPERATIONAL",
            "model_b_role": "BASELINE_DESIGN_READY_FULL_MODEL_BLOCKED",
        }
