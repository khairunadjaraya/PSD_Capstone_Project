"""Unit test untuk metode NGM (R_0), ambang batas kritis, dan titik kesetimbangan."""

from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401
from sirs_si_dengue.analysis import (
    compute_basic_reproduction_number,
    compute_critical_mosquito_recruitment,
    compute_critical_vaccination_rate,
    compute_disease_free_equilibrium,
    compute_endemic_equilibrium,
    compute_next_generation_matrix,
)
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO


class TestEquilibriumAndR0(unittest.TestCase):
    def test_ngm_matches_closed_form_R0(self) -> None:
        for scenario in (DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO):
            ngm = compute_next_generation_matrix(scenario.params)
            r0_closed = compute_basic_reproduction_number(scenario.params)
            self.assertAlmostEqual(ngm.R0, r0_closed, places=12)
            self.assertAlmostEqual(ngm.R0**2, ngm.R0_squared, places=12)

    def test_disease_free_equilibrium_residual_and_nonexistence_of_endemic(self) -> None:
        p = DISEASE_FREE_SCENARIO.params
        e0 = compute_disease_free_equilibrium(p)
        e_star = compute_endemic_equilibrium(p)

        self.assertTrue(e0.exists)
        self.assertIsNotNone(e0.max_abs_residual)
        assert e0.max_abs_residual is not None
        self.assertLess(e0.max_abs_residual, 1e-11)
        self.assertFalse(e_star.exists)
        self.assertIsNone(e_star.state)

    def test_endemic_equilibrium_residual_and_conservation(self) -> None:
        p = ENDEMIC_SCENARIO.params
        e_star = compute_endemic_equilibrium(p)

        self.assertTrue(e_star.exists)
        self.assertIsNotNone(e_star.state)
        self.assertIsNotNone(e_star.max_abs_residual)
        assert e_star.state is not None and e_star.max_abs_residual is not None

        self.assertLess(e_star.max_abs_residual, 1e-10)
        self.assertAlmostEqual(float(np.sum(e_star.state[:3])), p.N_h, places=10)
        self.assertTrue(np.all(e_star.state > 0.0))

    def test_critical_thresholds_yield_unit_R0(self) -> None:
        p = ENDEMIC_SCENARIO.params
        u2_crit = compute_critical_vaccination_rate(p)
        av_crit = compute_critical_mosquito_recruitment(p)

        self.assertAlmostEqual(compute_basic_reproduction_number(p.with_updates(u2=u2_crit)), 1.0, places=12)
        self.assertAlmostEqual(compute_basic_reproduction_number(p.with_updates(A_v=av_crit)), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
