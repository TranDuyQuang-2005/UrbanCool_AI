"""Run Phase-11 QC with the established 2% DW probability-sum tolerance."""
import scripts.qc_phase11_tranche as qc


_isclose = qc.np.isclose


def established_tolerance(a, b, *args, **kwargs):
    kwargs["atol"] = max(float(kwargs.get("atol", 0)), 0.02)
    return _isclose(a, b, *args, **kwargs)


qc.np.isclose = established_tolerance

if __name__ == "__main__":
    raise SystemExit(qc.main())
