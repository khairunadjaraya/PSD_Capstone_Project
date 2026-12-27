"""Unit test untuk matriks Jacobian, kriteria Routh-Hurwitz, dan kestabilan lokal."""

from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401
from sirs_si_dengue.analysis import (
    analyze_disease_free_stability,
    analyze_endemic_stability,
    jacobian_matrix,
    numerical_jacobian_finite_diff,
)
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO


class TestLocalStability(unittest.TestCase):
    def test_analytical_jacobian_matches_finite_difference(self) -> None:
        for scenario in (DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO):
            y0 = scenario.initial_conditions.as_array()
            J_exact = jacobian_matrix(y0, scenario.params)
            J_fd = numerical_jacobian_finite_diff(y0, scenario.params)
            self.assertLess(float(np.max(np.abs(J_exact - J_fd))), 1e-7)

    def test_disease_free_stability_e0(self) -> None:
        stab = analyze_disease_free_stability(DISEASE_FREE_SCENARIO.params)
        self.assertTrue(stab.is_locally_asymptotically_stable)
        self.assertFalse(stab.has_oscillation)
        self.assertIsNotNone(stab.routh_hurwitz_2)
        assert stab.routh_hurwitz_2 is not None
        self.assertTrue(stab.routh_hurwitz_2.satisfied)
        self.assertTrue(np.all(np.real(stab.eigenvalues) < 0.0))

    def test_endemic_stability_estar_with_damped_oscillation(self) -> None:
        stab = analyze_endemic_stability(ENDEMIC_SCENARIO.params)
        self.assertTrue(stab.is_locally_asymptotically_stable)
        self.assertTrue(stab.has_oscillation)
        self.assertIsNotNone(stab.routh_hurwitz_3)
        assert stab.routh_hurwitz_3 is not None
        self.assertTrue(stab.routh_hurwitz_3.satisfied)
        self.assertTrue(np.all(np.real(stab.eigenvalues) < 0.0))

    def test_disease_free_becomes_unstable_when_R0_gt_1(self) -> None:
        stab = analyze_disease_free_stability(ENDEMIC_SCENARIO.params)
        self.assertFalse(stab.is_locally_asymptotically_stable)
        self.assertGreater(stab.max_real_part, 0.0)


if __name__ == "__main__":
    unittest.main()
