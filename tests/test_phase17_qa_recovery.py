"""Regression tests for the Phase-17 targeted QA recovery."""
from __future__ import annotations

import unittest

import pandas as pd

from src.data.phase17_qa_recovery import logical_key_audit, weighted_area_fractions


class LogicalKeyRegressionTests(unittest.TestCase):
    def test_duplicate_control_fixture_fails_uniqueness(self) -> None:
        fixture = pd.DataFrame({
            "cell_id": ["A", "A", "B"],
            "year": [2022, 2022, 2022],
            "month": [10, 10, 10],
        })
        audit = logical_key_audit(fixture)
        self.assertFalse(audit["is_unique"])
        self.assertEqual(audit["row_count"], 3)
        self.assertEqual(audit["unique_key_count"], 2)
        self.assertEqual(audit["duplicate_key_count"], 1)

    def test_unique_control_fixture_passes(self) -> None:
        fixture = pd.DataFrame({
            "cell_id": ["A", "B", "C"],
            "year": [2022, 2022, 2023],
            "month": [10, 10, 7],
        })
        self.assertTrue(logical_key_audit(fixture)["is_unique"])


class ValidAreaRegressionTests(unittest.TestCase):
    def test_partial_scene_uses_two_explicit_denominators(self) -> None:
        result = weighted_area_fractions(
            [25, 25, 25, 25], [True, True, False, False], [True, False, False, False],
            analysis_geometry_area_m2=100,
        )
        self.assertEqual(result["scene_covered_area_m2"], 50)
        self.assertEqual(result["valid_observation_area_m2"], 25)
        self.assertEqual(result["valid_fraction_of_analysis_geometry"], 0.25)
        self.assertEqual(result["valid_fraction_of_scene_covered_area"], 0.5)

    def test_empty_coverage_has_null_scene_fraction(self) -> None:
        result = weighted_area_fractions([50, 50], [False, False], [False, False], analysis_geometry_area_m2=100)
        self.assertEqual(result["valid_fraction_of_analysis_geometry"], 0)
        self.assertIsNone(result["valid_fraction_of_scene_covered_area"])

    def test_boundary_pixels_are_area_weighted(self) -> None:
        result = weighted_area_fractions([25, 20, 5], [True, True, True], [True, False, True], analysis_geometry_area_m2=50)
        self.assertEqual(result["valid_observation_area_m2"], 30)
        self.assertEqual(result["valid_fraction_of_analysis_geometry"], 0.6)


if __name__ == "__main__":
    unittest.main()
