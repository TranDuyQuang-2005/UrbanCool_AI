"""Compatibility entry point for EE single-band reducer property naming."""
import scripts.extract_phase11_static_tranche as runner


_frame = runner.frame


def normalized_frame(collection):
    result = _frame(collection)
    if "mean" in result.columns:
        result["dem_coverage"] = result["mean"]
        result["lcz_coverage"] = result["mean"]
    return result


runner.frame = normalized_frame

if __name__ == "__main__":
    raise SystemExit(runner.main())
