"""Unit test untuk analisis sensitivitas ternormalisasi maju terhadap R_0."""

from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401
from sirs_si_dengue.analysis import compute_sensitivity_analysis
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO


class TestSensitivityAnalysis(unittest.TestCase):
    def test_analytical_matches_numerical_for_all_parameters(self) -> None:
        report = compute_sensitivity_analysis(DISEASE_FREE_SCENARIO.params)
        self.assertEqual(len(report.entries), 13)
        self.assertLess(report.max_analytical_vs_numerical_error, 1e-6)

    def test_ranking_and_key_indices(self) -> None:
        report = compute_sensitivity_analysis(DISEASE_FREE_SCENARIO.params)
        ranked = report.ranked_by_magnitude()

        self.assertEqual(ranked[0].symbol, "u2")
        self.assertAlmostEqual(ranked[0].analytical_index, -4.5, places=10)
        self.assertEqual(ranked[1].symbol, "b")
        self.assertAlmostEqual(ranked[1].analytical_index, 1.0, places=10)
        self.assertEqual(ranked[2].symbol, "u1")
        self.assertAlmostEqual(report.by_symbol("A_h").analytical_index, 0.0, places=12)
        self.assertAlmostEqual(report.by_symbol("theta_h").analytical_index, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
