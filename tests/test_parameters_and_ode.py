"""Unit test untuk konfigurasi parameter dan sistem PDB SIRS-SI."""

from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401
from sirs_si_dengue.config import (
    DISEASE_FREE_SCENARIO,
    ENDEMIC_SCENARIO,
    InitialConditions,
    ModelParameters,
)
from sirs_si_dengue.models import compute_auxiliary_constants, sirs_si_rhs


class TestParametersAndODE(unittest.TestCase):
    def test_default_human_population_conservation_relation(self) -> None:
        params = DISEASE_FREE_SCENARIO.params
        self.assertTrue(params.preserves_human_population)
        self.assertAlmostEqual(params.A_h, params.mu_h * params.N_h, places=15)

    def test_parameter_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            ModelParameters(u2=1.0)
        with self.assertRaises(ValueError):
            ModelParameters(u2=-0.1)
        with self.assertRaises(ValueError):
            ModelParameters(A_v=-100.0)
        with self.assertRaises(ValueError):
            InitialConditions(I_h0=-1.0)

    def test_immutability_and_with_updates(self) -> None:
        p1 = DISEASE_FREE_SCENARIO.params
        p2 = p1.with_updates(A_v=150_000.0, u2=0.99)
        self.assertEqual(p1.A_v, 25_000.0)
        self.assertEqual(p1.u2, 0.90)
        self.assertEqual(p2.A_v, 150_000.0)
        self.assertEqual(p2.u2, 0.99)

    def test_ode_preserves_total_human_population_derivative(self) -> None:
        params = ENDEMIC_SCENARIO.params
        y0 = ENDEMIC_SCENARIO.initial_conditions.as_array()
        dydt = sirs_si_rhs(0.0, y0, params)
        self.assertEqual(dydt.shape, (5,))
        # d(S_h + I_h + R_h)/dt = A_h - mu_h * N_h = 0
        self.assertAlmostEqual(float(np.sum(dydt[:3])), 0.0, places=12)

    def test_auxiliary_constants_values(self) -> None:
        aux = compute_auxiliary_constants(DISEASE_FREE_SCENARIO.params)
        self.assertAlmostEqual(aux.k1, 1.0 / 14.0 + 0.55 * 0.9 + 1.0 / (65.0 * 365.0), places=12)
        self.assertAlmostEqual(aux.k2, 0.87 + 1.0 / (65.0 * 365.0), places=12)
        self.assertAlmostEqual(aux.k3, 1.0 + 1.0 / 30.0, places=12)


if __name__ == "__main__":
    unittest.main()
