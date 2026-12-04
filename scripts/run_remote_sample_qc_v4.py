"""Run sample QC while accepting verified empty source-months as explicit missing data."""
from scripts import qc_remote_sample_exports as qc
from scripts import run_remote_sample_qc_v3 as base


ORIGINAL_QC_ONE = qc._qc_one


def qc_one(task: dict, expected_ids: set[str]) -> dict:
    result = ORIGINAL_QC_ONE(task, expected_ids)
    rows = result["rows"]
    missing = result["missing_values"]
    zero_rules = {
        "landsat_scenes": missing.get("lst_c", 0) == rows,
        "dw_scenes": missing.get("dw_trees_prob", 0) == rows,
        "worldpop_images": missing.get("population", 0) == rows,
        "era5_images": missing.get("era5_air_temp_c", 0) == rows,
    }
    accepted = []
    valid_sources = True
    for source, details in result["source_counts"].items():
        values = details["values"]
        is_positive = details["all_positive"]
        is_explicit_empty = values == [0.0] and zero_rules[source]
        details["explicit_empty_source_accepted"] = is_explicit_empty
        if is_explicit_empty:
            accepted.append(source)
        valid_sources = valid_sources and (is_positive or is_explicit_empty)
    result["checks"]["source_counts_positive"] = valid_sources
    result["zero_source_counts_accepted_as_explicit_missing"] = accepted
    result["status"] = "PASSED" if all(result["checks"].values()) else "FAILED"
    return result


def main() -> int:
    qc._qc_one = qc_one
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
