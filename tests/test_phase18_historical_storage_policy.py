import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_phase18_historical_full.py"
SPEC = importlib.util.spec_from_file_location("phase18_historical_runner_storage_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.path.insert(0, str(SCRIPT.parent))
SPEC.loader.exec_module(MODULE)


class StoragePolicyTests(unittest.TestCase):
    def test_projection_dispatch_at_15_gib_boundary(self):
        gib = 1024**3
        for free in (20 * gib, 15 * gib, 15 * gib - 1):
            with self.subTest(free=free):
                result = MODULE.evaluate_storage_trend([
                    {"checked_unix_s": 0, "c_free_bytes": free + 3 * gib},
                    {"checked_unix_s": 60, "c_free_bytes": free + 2 * gib},
                    {"checked_unix_s": 120, "c_free_bytes": free + gib},
                ], free, 180)
                self.assertTrue(result["depletion_risk"])
                self.assertEqual(result["depletion_projection_blocks_submission"], free < 15 * gib)
                self.assertEqual(result["depletion_projection_warning"], free >= 15 * gib)

    def test_projection_warning_keeps_watchdog_healthy(self):
        reasons, _ = MODULE.watchdog_health_reasons(
            {"checked_unix_s": 100, "status": "WARNING", "owner_pid": "42"}, 101, "42"
        )
        self.assertEqual(reasons, [])

    def test_bom_aware_json(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime" / "phase18_historical_full" / "temp") as directory:
            path = Path(directory) / "heartbeat.json"
            path.write_text(json.dumps({"status": "PASS"}), encoding="utf-8-sig")
            self.assertEqual(MODULE.read_json_local_retry(path)["status"], "PASS")

    def test_transient_drop_does_not_stop(self):
        gib = 1024**3
        result = MODULE.evaluate_storage_trend(
            [{"checked_unix_s": 0, "c_free_bytes": 31 * gib}],
            31 * gib - 600 * 1024**2,
            20,
        )
        self.assertTrue(result["abnormal_interval_drop_observed"])
        self.assertFalse(result["sustained_drop"])

    def test_sustained_drop_is_detected(self):
        gib = 1024**3
        result = MODULE.evaluate_storage_trend(
            [
                {"checked_unix_s": 0, "c_free_bytes": 31 * gib},
                {"checked_unix_s": 60, "c_free_bytes": int(30.7 * gib)},
                {"checked_unix_s": 120, "c_free_bytes": int(30.4 * gib)},
            ],
            int(30.1 * gib),
            180,
        )
        self.assertTrue(result["sustained_drop"])
        self.assertEqual(result["rolling_decline_intervals"], 3)
        self.assertFalse(result["depletion_risk"])

    def test_disk_space_recovery_does_not_stop(self):
        gib = 1024**3
        result = MODULE.evaluate_storage_trend(
            [
                {"checked_unix_s": 0, "c_free_bytes": 31 * gib},
                {"checked_unix_s": 60, "c_free_bytes": 30 * gib},
                {"checked_unix_s": 120, "c_free_bytes": 29 * gib},
            ],
            31 * gib,
            180,
        )
        self.assertFalse(result["sustained_drop"])
        self.assertFalse(result["depletion_risk"])

    def test_high_free_space_fluctuation_does_not_stop(self):
        gib = 1024**3
        result = MODULE.evaluate_storage_trend(
            [
                {"checked_unix_s": 0, "c_free_bytes": 31 * gib},
                {"checked_unix_s": 60, "c_free_bytes": 25 * gib},
                {"checked_unix_s": 120, "c_free_bytes": 30 * gib},
            ],
            int(30.5 * gib),
            180,
        )
        self.assertFalse(result["sustained_drop"])
        self.assertFalse(result["depletion_risk"])

    def test_near_threshold_rapid_depletion_stops(self):
        gib = 1024**3
        result = MODULE.evaluate_storage_trend(
            [
                {"checked_unix_s": 0, "c_free_bytes": 7 * gib},
                {"checked_unix_s": 60, "c_free_bytes": int(6.5 * gib)},
                {"checked_unix_s": 120, "c_free_bytes": 6 * gib},
            ],
            int(5.5 * gib),
            180,
        )
        self.assertTrue(result["sustained_drop"])
        self.assertTrue(result["depletion_risk"])

    def test_controlled_path_violation(self):
        violations = MODULE.controlled_path_violations({"TEMP": r"C:\\Temp", "TMP": r"E:\\Runtime\\Temp"})
        self.assertEqual(violations, {"TEMP": r"C:\\Temp"})

    def test_watchdog_small_future_skew_is_healthy(self):
        reasons, age = MODULE.watchdog_health_reasons(
            {"checked_unix_s": 100.016, "status": "PASS", "owner_pid": "42"}, 100.0, "42"
        )
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(age, -0.016, places=3)

    def test_watchdog_stale_and_owner_mismatch(self):
        stale, _ = MODULE.watchdog_health_reasons(
            {"checked_unix_s": 0.0, "status": "PASS", "owner_pid": "41"}, 66.0, "42"
        )
        self.assertIn("DEDICATED_STORAGE_WATCHDOG_STALE", stale)
        self.assertIn("DEDICATED_STORAGE_WATCHDOG_OWNER_MISMATCH", stale)

    def test_watchdog_large_future_skew_is_stale(self):
        reasons, _ = MODULE.watchdog_health_reasons(
            {"checked_unix_s": 106.0, "status": "PASS", "owner_pid": "42"}, 100.0, "42"
        )
        self.assertIn("DEDICATED_STORAGE_WATCHDOG_STALE", reasons)

    def test_canonical_contract(self):
        self.assertEqual(MODULE.STORAGE_POLICY["status"], "ACTIVE_CANONICAL_POLICY")
        self.assertEqual(MODULE.C_SAFE_PAUSE_BYTES, 5 * 1024**3)
        self.assertEqual(MODULE.C_DEPLETION_RISK_HORIZON_SECONDS, 3600)


if __name__ == "__main__":
    unittest.main()
