"""Materialize and audit the complete authorized full-city 2025 observation set.

The script refuses to run until all 520 new logical tasks are QC-complete.  It
preserves actual null LST observations and produces observed-only hotspot
products under the predeclared annual support protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
FIG = OUT / "figures"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
TRANCHE = ROOT / "reports" / "phase18_continuation" / "observed_tranche_monthly.parquet"
TWO_PERIOD = ROOT / "reports" / "phase18_scaleup" / "full_city_two_period_observed_lst.parquet"
REGISTRY = OUT / "full_city_2025_task_registry.json"
PROTOCOL = OUT / "hotspot_support_protocol.json"
UNVERIFIED = ROOT / "data" / "spatial" / "region_assignment_unverified.csv"
REGION_MANIFEST = ROOT / "data" / "spatial" / "region_assignment_manifest.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
AUTHORIZED_MONTHS = {1, 3, 4, 5, 6, 7, 8, 10, 11, 12}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def parse_coords(cell_ids: pd.Series) -> np.ndarray:
    return np.asarray([tuple(map(int, value.split("_"))) for value in cell_ids.astype(str)], dtype=float)


def component_rows(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month in range(1, 13):
        missing = frame[(frame.month == month) & ~frame.accepted_qa5]
        coords = {tuple(map(int, cell_id.split("_"))) for cell_id in missing.cell_id.astype(str)}
        unseen = set(coords)
        sizes = []
        while unseen:
            seed = unseen.pop()
            stack = [seed]
            size = 0
            while stack:
                col, row = stack.pop()
                size += 1
                for neighbour in ((col - 1, row), (col + 1, row), (col, row - 1), (col, row + 1)):
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
            sizes.append(size)
        for rank, size in enumerate(sorted(sizes, reverse=True), start=1):
            rows.append({
                "month": month,
                "component_rank": rank,
                "missing_cell_count": size,
                "share_of_month_missing": size / len(missing) if len(missing) else 0.0,
            })
    return pd.DataFrame(rows)


def add_nearest_distance(frame: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for month in range(1, 13):
        part = frame[frame.month == month][["cell_id", "accepted_qa5"]].copy()
        coordinates = parse_coords(part.cell_id)
        valid = part.accepted_qa5.to_numpy(dtype=bool)
        distances = np.zeros(len(part), dtype=float)
        if valid.any():
            distances[~valid] = cKDTree(coordinates[valid]).query(coordinates[~valid], k=1)[0] * 500.0
        else:
            distances[:] = np.nan
        part["distance_to_nearest_valid_m"] = distances
        part["month"] = month
        parts.append(part[["cell_id", "month", "distance_to_nearest_valid_m"]])
    return pd.concat(parts, ignore_index=True)


def maps(frame: pd.DataFrame, persistent: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    grid = gpd.read_parquet(GRID).to_crs(32648)
    grid["cell_id"] = grid.cell_id.astype(str)
    for month in range(1, 13):
        values = frame[frame.month == month][
            ["cell_id", "accepted_observed_lst_c", "relative_hotspot", "accepted_qa5"]
        ]
        geo = grid.merge(values, on="cell_id", how="left", validate="one_to_one")
        ax = geo.plot(
            column="accepted_observed_lst_c", cmap="inferno", legend=True, figsize=(8, 8),
            missing_kwds={"color": "lightgrey"},
        )
        ax.set_axis_off(); ax.set_title(f"Observed qa_5 LST — 2025-{month:02d}")
        plt.tight_layout(); plt.savefig(FIG / f"observed_lst_2025{month:02d}_full_city.png", dpi=150); plt.close()
        hotspot_value = geo.relative_hotspot.map({True: 1.0, False: 0.0})
        ax = geo.assign(hotspot_value=hotspot_value).plot(
            column="hotspot_value", cmap="coolwarm", vmin=0, vmax=1, legend=True,
            figsize=(8, 8), missing_kwds={"color": "lightgrey"},
        )
        ax.set_axis_off(); ax.set_title(f"Observed relative top-10% hotspot — 2025-{month:02d}")
        plt.tight_layout(); plt.savefig(FIG / f"observed_hotspot_2025{month:02d}_full_city.png", dpi=150); plt.close()
        ax = geo.assign(observed_support=geo.accepted_qa5.astype(float)).plot(
            column="observed_support", cmap="Greens", vmin=0, vmax=1, legend=True,
            figsize=(8, 8), missing_kwds={"color": "lightgrey"},
        )
        ax.set_axis_off(); ax.set_title(f"Observed qa_5 support — 2025-{month:02d}")
        plt.tight_layout(); plt.savefig(FIG / f"observed_coverage_2025{month:02d}_full_city.png", dpi=150); plt.close()

    annual = grid.merge(persistent, on="cell_id", how="left", validate="one_to_one")
    for column, title, filename, cmap in (
        ("relative_hotspot_frequency", "Observed relative hotspot frequency — 2025", "observed_persistent_frequency_2025.png", "magma"),
        ("eligible_months", "Eligible observed months — 2025", "observed_hotspot_support_2025.png", "viridis"),
        ("support_uncertainty_score", "Observed-hotspot support uncertainty — 2025", "observed_hotspot_uncertainty_2025.png", "cividis"),
    ):
        ax = annual.plot(column=column, cmap=cmap, legend=True, figsize=(8, 8), missing_kwds={"color": "lightgrey"})
        ax.set_axis_off(); ax.set_title(title)
        plt.tight_layout(); plt.savefig(FIG / filename, dpi=160); plt.close()


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    registry = load(REGISTRY)
    tasks = registry["tasks"]
    if len(tasks) != 520 or any(task["status"] != "QC_COMPLETED" for task in tasks):
        raise RuntimeError("All 520 authorized annual tasks must be QC_COMPLETED before materialization")
    protocol = load(PROTOCOL)
    if protocol.get("status") != "PREDECLARED_BEFORE_FULL_CITY_ANNUAL_OUTCOMES":
        raise RuntimeError("Annual hotspot support protocol was not predeclared")

    parts = []
    for task in tasks:
        path = ROOT / task["download_path"]
        if sha256(path) != task["sha256"]:
            raise RuntimeError(f"Task output hash mismatch: {task['task_key']}")
        part = pd.read_parquet(path)
        part["cell_id"] = part.cell_id.astype(str)
        if "observed_lst_qa5_c" not in part:
            part["observed_lst_qa5_c"] = np.nan
        if "valid_observation_count_area_mean" not in part:
            part["valid_observation_count_area_mean"] = np.nan
        if "previous_reducer_mean_c" not in part:
            part["previous_reducer_mean_c"] = np.nan
        part["annual_row_source"] = "NEW_ANNUAL_EXPORT"
        part["annual_task_key"] = task["task_key"]
        parts.append(part)
    new = pd.concat(parts, ignore_index=True, sort=False)

    tranche = pd.read_parquet(TRANCHE)
    tranche = tranche[(tranche.year == 2025) & tranche.month.isin(AUTHORIZED_MONTHS)].copy()
    tranche["cell_id"] = tranche.cell_id.astype(str)
    tranche["annual_row_source"] = "EXACT_2000_CELL_TRANCHE_REUSE"
    tranche["annual_task_key"] = pd.NA
    two_period = pd.read_parquet(TWO_PERIOD)
    two_period["cell_id"] = two_period.cell_id.astype(str)
    two_period["annual_row_source"] = "COMPLETED_FULL_CITY_TWO_PERIOD_REUSE"
    two_period["annual_task_key"] = pd.NA
    frame = pd.concat([new, tranche, two_period], ignore_index=True, sort=False)
    if len(frame) != 335544 or frame.cell_id.nunique() != 27962:
        raise RuntimeError("Annual 335,544-row / 27,962-cell cardinality failed")
    if frame.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Duplicate annual logical keys")
    if set(frame.month.astype(int)) != set(range(1, 13)) or not frame.groupby("cell_id").size().eq(12).all():
        raise RuntimeError("Annual 12-month logical support failed")

    prior_columns = [
        "lst_missing", "former_region", "spatial_block_id", "is_boundary_cell",
        "worldcover_2021_mode", "dw_missing", "former_region_master",
        "spatial_block_id_master", "is_boundary_cell_master", "dw_water_prob",
        "dw_trees_prob", "dw_bare_prob", "_master_join", "_master_join_scaleup",
        "accepted_qa5", "original_target_missing", "target_transition",
        "relative_hotspot", "observed_rank_percentile", "observed_status",
        "missingness_reason", "temperature_quality_flag",
    ]
    frame = frame.drop(columns=[column for column in prior_columns if column in frame.columns])
    master_columns = [
        "cell_id", "year", "month", "lst_missing", "former_region", "spatial_block_id",
        "is_boundary_cell", "worldcover_2021_mode", "dw_missing",
    ]
    master = pd.read_parquet(MASTER, columns=master_columns)
    master["cell_id"] = master.cell_id.astype(str)
    frame = frame.merge(master, on=["cell_id", "year", "month"], how="left", validate="one_to_one", indicator="_master_join_annual")
    if not frame._master_join_annual.eq("both").all():
        raise RuntimeError("Annual exact-key reconciliation to master failed")

    frame["accepted_observed_lst_c"] = pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce")
    frame["accepted_qa5"] = frame.accepted_observed_lst_c.notna()
    scene_count = pd.to_numeric(frame.scene_count_l2sp, errors="coerce").fillna(0)
    source_fraction = pd.to_numeric(frame.scene_coverage_fraction_analysis_geometry, errors="coerce").fillna(0)
    valid_area = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
    frame["missingness_reason"] = np.select(
        [frame.accepted_qa5, (scene_count <= 0) | (source_fraction <= 0), valid_area <= 0],
        ["ACCEPTED_QA5", "NO_L2SP_SOURCE_FOOTPRINT", "SOURCE_PRESENT_NO_QA5_VALID_PIXEL"],
        default="SOURCE_PRESENT_TARGET_REJECTED_OR_MISSING",
    )
    values = frame.accepted_observed_lst_c
    valid_fraction = pd.to_numeric(frame.valid_fraction_analysis_geometry, errors="coerce")
    frame["quality_flag"] = np.select(
        [values.lt(-20) | values.gt(70), values.gt(60) & valid_fraction.lt(.02), values.gt(60)],
        ["OUTSIDE_PLAUSIBLE_RANGE_PRESERVED", "ABOVE_60C_LOW_SUPPORT_PRESERVED", "ABOVE_60C_PRESERVED"],
        default=np.where(values.notna(), "NO_EXTREME_FLAG", "MISSING"),
    )
    original_missing = frame.lst_missing.fillna(True).astype(bool)
    frame["target_transition"] = np.select(
        [~original_missing & frame.accepted_qa5, ~original_missing & ~frame.accepted_qa5, original_missing & frame.accepted_qa5],
        ["OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED", "MISSING_TO_RECOVERED"],
        default="MISSING_TO_STILL_MISSING",
    )

    distance = add_nearest_distance(frame)
    frame = frame.merge(distance, on=["cell_id", "month"], validate="one_to_one")
    frame["relative_hotspot"] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    frame["observed_rank_percentile"] = np.nan
    thresholds = []
    for month in range(1, 13):
        index = frame.index[(frame.month == month) & frame.accepted_qa5]
        threshold = float(frame.loc[index, "accepted_observed_lst_c"].quantile(.90)) if len(index) else math.nan
        frame.loc[index, "relative_hotspot"] = frame.loc[index, "accepted_observed_lst_c"].ge(threshold).to_numpy()
        frame.loc[index, "observed_rank_percentile"] = frame.loc[index, "accepted_observed_lst_c"].rank(pct=True, method="max")
        thresholds.append({
            "month": month, "eligible": len(index), "threshold_c": threshold,
            "ties_retained": int(frame.loc[index, "relative_hotspot"].sum()),
        })
    frame["observed_status"] = np.where(frame.accepted_qa5, "OBSERVED", "INSUFFICIENT_SUPPORT")
    frame.sort_values(["month", "cell_id"]).to_parquet(OUT / "full_city_2025_observed_lst.parquet", index=False)

    hotspot_columns = [
        "cell_id", "year", "month", "accepted_observed_lst_c", "relative_hotspot",
        "observed_rank_percentile", "observed_status", "valid_fraction_analysis_geometry",
    ]
    monthly_hotspot = frame[hotspot_columns].copy()
    monthly_hotspot.to_parquet(OUT / "full_city_2025_monthly_hotspot.parquet", index=False)

    dry = {12, 1, 2, 3, 4}
    summary = frame.groupby("cell_id", sort=False).agg(
        former_region=("former_region", "first"),
        is_boundary_cell=("is_boundary_cell", "first"),
        eligible_months=("accepted_qa5", "sum"),
        relative_hotspot_months=("relative_hotspot", lambda values_: int(pd.Series(values_).fillna(False).sum())),
        median_valid_fraction=("valid_fraction_analysis_geometry", "median"),
    ).reset_index()
    dry_counts = frame[frame.month.isin(dry)].groupby("cell_id").accepted_qa5.sum().rename("dry_eligible_months")
    wet_counts = frame[~frame.month.isin(dry)].groupby("cell_id").accepted_qa5.sum().rename("wet_eligible_months")
    summary = summary.merge(dry_counts, on="cell_id", validate="one_to_one").merge(wet_counts, on="cell_id", validate="one_to_one")
    summary["relative_hotspot_frequency"] = summary.relative_hotspot_months / summary.eligible_months.replace(0, np.nan)
    summary["status"] = np.where(
        (summary.eligible_months >= 8) & (summary.dry_eligible_months >= 2) & (summary.wet_eligible_months >= 2),
        "ESTIMABLE", "NOT_ESTIMABLE",
    )
    summary["persistent_relative_hotspot"] = pd.Series(pd.NA, index=summary.index, dtype="boolean")
    estimable = summary.status.eq("ESTIMABLE")
    summary.loc[estimable, "persistent_relative_hotspot"] = summary.loc[estimable, "relative_hotspot_frequency"].ge(.50).to_numpy()
    summary["support_uncertainty_score"] = 1.0 - summary.eligible_months / 12.0
    summary.to_parquet(OUT / "full_city_2025_persistent_hotspot.parquet", index=False)

    dimensions = {
        "MONTH": ["month"], "FORMER_REGION": ["former_region"],
        "SPATIAL_BLOCK": ["spatial_block_id"], "BOUNDARY": ["is_boundary_cell"],
        "SURFACE_PROXY": ["worldcover_2021_mode"],
        "DYNAMIC_WORLD_PROXY_AVAILABILITY": ["dw_missing"],
        "HISTORICAL_MISSINGNESS": ["lst_missing"],
    }
    frame["scene_count_band"] = pd.cut(scene_count, [-1, 0, 1, 2, 4, np.inf], labels=["0", "1", "2", "3_4", "5_PLUS"])
    frame["valid_support_band"] = pd.cut(valid_fraction, [-np.inf, 0, .01, .10, .50, .80, np.inf], labels=["ZERO", "GT0_LT1PCT", "1_10PCT", "10_50PCT", "50_80PCT", "GT80PCT"])
    dimensions["OBSERVATION_COUNT"] = ["scene_count_band"]
    dimensions["QUALITY_SUPPORT"] = ["valid_support_band"]
    coverage = []
    for dimension, columns in dimensions.items():
        part = frame.groupby(columns, dropna=False, observed=True).agg(
            slots=("cell_id", "size"), accepted=("accepted_qa5", "sum"), cells=("cell_id", "nunique")
        ).reset_index()
        part["dimension"] = dimension
        part["group"] = part[columns].astype(str).agg("|".join, axis=1)
        part["coverage"] = part.accepted / part.slots
        coverage.append(part[["dimension", "group", "slots", "accepted", "cells", "coverage"]])
    pd.concat(coverage, ignore_index=True).to_csv(OUT / "full_city_2025_coverage.csv", index=False)

    missing_audit = frame[[
        "cell_id", "month", "former_region", "spatial_block_id", "is_boundary_cell",
        "accepted_qa5", "missingness_reason", "scene_count_l2sp",
        "valid_fraction_analysis_geometry", "distance_to_nearest_valid_m",
    ]].copy()
    missing_audit.to_csv(OUT / "full_city_2025_missingness_audit.csv", index=False)
    components = component_rows(frame)
    components.to_csv(OUT / "full_city_2025_missingness_components.csv", index=False)
    transitions = frame.groupby(["month", "target_transition"], dropna=False).size().rename("cell_month_count").reset_index()
    transitions["share_of_month"] = transitions.cell_month_count / 27962
    transitions["original_target_missing"] = transitions.target_transition.str.startswith("MISSING_")
    transitions["new_observation_accepted"] = transitions.target_transition.isin(["OBSERVED_TO_ACCEPTED", "MISSING_TO_RECOVERED"])
    transitions.to_csv(OUT / "full_city_2025_transition_matrix.csv", index=False)

    block = frame.groupby(["month", "spatial_block_id"], dropna=False).accepted_qa5.agg(["size", "sum"]).reset_index()
    block["coverage"] = block["sum"] / block["size"]
    block_summary = block.groupby("month").agg(
        blocks=("spatial_block_id", "size"), zero_valid_blocks=("sum", lambda values_: int((values_ == 0).sum())),
        below_10pct_blocks=("coverage", lambda values_: int((values_ < .10).sum())),
    ).reset_index()
    block_summary.to_csv(OUT / "full_city_2025_block_support.csv", index=False)

    unverified = pd.read_csv(UNVERIFIED)
    dump(OUT / "unverified_region_assignment_audit.json", {
        "status": "AUDITED_LOCAL_EVIDENCE_GRID_UNCHANGED",
        "generated_at_utc": now(),
        "unverified_rows": len(unverified),
        "expected_rows": 1393,
        "evidence_file": str(UNVERIFIED.relative_to(ROOT)),
        "evidence_sha256": sha256(UNVERIFIED),
        "manifest_file": str(REGION_MANIFEST.relative_to(ROOT)),
        "manifest_sha256": sha256(REGION_MANIFEST),
        "candidate_region_counts": unverified.get("former_region_candidate", pd.Series(dtype=str)).value_counts(dropna=False).to_dict(),
        "official_grid_modified": False,
        "interpretation": "candidate assignments remain audit-only; published former_region remains UNVERIFIED",
    })

    component_summary = components.groupby("month").agg(
        components=("component_rank", "size"), largest_component=("missing_cell_count", "max")
    ).reset_index().fillna(0)
    support_audit = {
        "status": "OBSERVED_ONLY_ANNUAL_HOTSPOT_COMPLETE",
        "generated_at_utc": now(),
        "protocol": protocol,
        "thresholds": thresholds,
        "estimable_cells": int(estimable.sum()),
        "insufficient_support_cells": int((~estimable).sum()),
        "persistent_relative_hotspot_cells": int(summary.persistent_relative_hotspot.fillna(False).sum()),
        "missing_never_non_hotspot": True,
        "multi_year_persistence_claim": False,
    }
    dump(OUT / "hotspot_support_audit.json", support_audit)

    maps(frame, summary)
    audit = {
        "status": "FULL_CITY_2025_OBSERVED_LST_COMPLETED",
        "generated_at_utc": now(),
        "master_sha256": sha256(MASTER),
        "rows": len(frame), "cells": int(frame.cell_id.nunique()), "months": 12,
        "accepted": int(frame.accepted_qa5.sum()), "missing": int((~frame.accepted_qa5).sum()),
        "coverage": float(frame.accepted_qa5.mean()),
        "row_sources": frame.annual_row_source.value_counts().to_dict(),
        "monthly": frame.groupby("month").accepted_qa5.agg(["size", "sum", "mean"]).reset_index().to_dict("records"),
        "missingness_reasons": frame.missingness_reason.value_counts().to_dict(),
        "quality_flags": frame.quality_flag.value_counts().to_dict(),
        "missing_components": component_summary.to_dict("records"),
        "temperatures_winsorized": False,
        "nulls_imputed": False,
        "observed_estimated_separation": True,
    }
    dump(OUT / "full_city_2025_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
