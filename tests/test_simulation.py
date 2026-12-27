"""Unit test untuk simulasi numerik RK45 dan verifikasi benchmark laporan."""

from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401
from sirs_si_dengue.analysis import (
    compute_disease_free_equilibrium,
    compute_endemic_equilibrium,
)
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO
from sirs_si_dengue.simulation import run_scenario, run_simulation
from sirs_si_dengue.verification import run_report_verification


class TestNumericalSimulation(unittest.TestCase):
    def test_conservation_and_nonnegativity(self) -> None:
        for scenario in (DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO):
            sim = run_scenario(scenario)
            self.assertLess(sim.max_human_conservation_error, 1e-8)
            self.assertTrue(np.all(sim.states >= -1e-10))

    def test_long_term_convergence_to_equilibria(self) -> None:
        # Horizon 120 hari mengonfirmasi kestabilan asimtotik lokal E_0 dan E^*
        sim_df = run_simulation(
            DISEASE_FREE_SCENARIO.params,
            DISEASE_FREE_SCENARIO.initial_conditions,
            t_span=(0.0, 120.0),
            num_points=1_201,
        )
        e0 = compute_disease_free_equilibrium(DISEASE_FREE_SCENARIO.params)
        assert e0.state is not None
        self.assertLess(float(np.max(np.abs(sim_df.states[:, -1] - e0.state))), 1e-3)

        sim_en = run_simulation(
            ENDEMIC_SCENARIO.params,
            ENDEMIC_SCENARIO.initial_conditions,
            t_span=(0.0, 120.0),
            num_points=1_201,
        )
        e_star = compute_endemic_equilibrium(ENDEMIC_SCENARIO.params)
        assert e_star.state is not None
        self.assertLess(float(np.max(np.abs(sim_en.states[:, -1] - e_star.state))), 1e-3)

    def test_all_report_benchmarks_pass(self) -> None:
        summary = run_report_verification()
        failed = [c for c in summary.checks if not c.passed]
        self.assertTrue(
            summary.all_passed,
            msg=f"Terdapat {len(failed)} benchmark gagal: {failed[:5]}",
        )


if __name__ == "__main__":
    unittest.main()
