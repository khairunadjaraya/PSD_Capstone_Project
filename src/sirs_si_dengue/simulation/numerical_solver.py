"""Solver numerik Runge-Kutta adaptif (Dormand-Prince RK45) untuk model SIRS-SI.

Merujuk pada Subbab 2.8, 4.5, dan 4.7 laporan penelitian (Dormand & Prince, 1980;
Virtanen et al., 2020 / SciPy ``solve_ivp``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from sirs_si_dengue.analysis.reproduction import compute_basic_reproduction_number
from sirs_si_dengue.config.parameters import InitialConditions, ModelParameters, ScenarioConfig
from sirs_si_dengue.models.ode_system import (
    STATE_NAMES,
    human_population_total,
    sirs_si_rhs,
    vector_population_total,
)


@dataclass(frozen=True)
class ExtremaInfo:
    """Nilai maksimum dan minimum suatu kompartemen beserta waktu kemunculannya."""

    t_max: float
    val_max: float
    t_min: float
    val_min: float


@dataclass(frozen=True)
class SimulationResult:
    """Hasil lengkap simulasi numerik satu skenario model SIRS-SI."""

    t: NDArray[np.float64]
    S_h: NDArray[np.float64]
    I_h: NDArray[np.float64]
    R_h: NDArray[np.float64]
    S_v: NDArray[np.float64]
    I_v: NDArray[np.float64]
    params: ModelParameters
    initial_conditions: InitialConditions
    R0: float
    max_human_conservation_error: float
    solver_method: str

    @property
    def states(self) -> NDArray[np.float64]:
        """Matriks trayektori berukuran ``(5, len(t))``."""
        return np.vstack([self.S_h, self.I_h, self.R_h, self.S_v, self.I_v])

    @property
    def total_human(self) -> NDArray[np.float64]:
        """Trayektori populasi manusia total ``S_h(t) + I_h(t) + R_h(t)``."""
        return human_population_total(self.states)

    @property
    def total_vector(self) -> NDArray[np.float64]:
        """Trayektori populasi nyamuk total ``S_v(t) + I_v(t)``."""
        return vector_population_total(self.states)

    def compartment(self, name: str) -> NDArray[np.float64]:
        """Mengembalikan array trayektori satu kompartemen berdasarkan namanya."""
        if name not in STATE_NAMES:
            raise KeyError(f"Kompartemen '{name}' tidak dikenal. Pilih dari {STATE_NAMES}.")
        return getattr(self, name)

    def value_at(self, compartment_name: str, time_point: float) -> float:
        """Menginterpolasi nilai suatu kompartemen pada waktu ``time_point``."""
        series = self.compartment(compartment_name)
        return float(np.interp(time_point, self.t, series))

    def snapshot_at(self, time_point: float) -> dict[str, float]:
        """Mengembalikan nilai seluruh 5 kompartemen pada waktu ``time_point``."""
        return {name: self.value_at(name, time_point) for name in STATE_NAMES}

    def extrema(self, compartment_name: str) -> ExtremaInfo:
        """Menghitung waktu dan nilai puncak (maksimum) serta lembah (minimum) suatu kompartemen."""
        series = self.compartment(compartment_name)
        idx_max = int(np.argmax(series))
        idx_min = int(np.argmin(series))
        return ExtremaInfo(
            t_max=float(self.t[idx_max]),
            val_max=float(series[idx_max]),
            t_min=float(self.t[idx_min]),
            val_min=float(series[idx_min]),
        )


@dataclass(frozen=True)
class SweepCurve:
    """Satu kurva hasil simulasi variasi parameter (``u_2`` atau ``A_v``)."""

    parameter_name: str
    parameter_value: float
    label: str
    R0: float
    simulation: SimulationResult


def run_simulation(
    params: ModelParameters,
    initial_conditions: InitialConditions,
    t_span: tuple[float, float] = (0.0, 10.0),
    num_points: int = 1_001,
    method: str = "RK45",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> SimulationResult:
    """Menyelesaikan sistem PDB SIRS-SI secara numerik dengan ``scipy.integrate.solve_ivp``."""
    t_eval = np.linspace(t_span[0], t_span[1], num_points, dtype=np.float64)
    y0 = initial_conditions.as_array()

    solution = solve_ivp(
        fun=lambda t, y: sirs_si_rhs(t, y, params),
        t_span=t_span,
        y0=y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )

    if not solution.success:
        raise RuntimeError(f"Integrasi numerik gagal: {solution.message}")

    S_h, I_h, R_h, S_v, I_v = solution.y
    total_h = S_h + I_h + R_h
    conservation_err = float(np.max(np.abs(total_h - params.N_h)))

    return SimulationResult(
        t=solution.t,
        S_h=S_h,
        I_h=I_h,
        R_h=R_h,
        S_v=S_v,
        I_v=I_v,
        params=params,
        initial_conditions=initial_conditions,
        R0=compute_basic_reproduction_number(params),
        max_human_conservation_error=conservation_err,
        solver_method=method,
    )


def run_scenario(scenario: ScenarioConfig) -> SimulationResult:
    """Menjalankan simulasi numerik langsung dari objek ``ScenarioConfig``."""
    return run_simulation(
        params=scenario.params,
        initial_conditions=scenario.initial_conditions,
        t_span=scenario.t_span,
        num_points=scenario.num_points,
    )


def _describe_u2_label(value: float, baseline: float = 0.90) -> str:
    val_str = f"{value:.2f}".replace(".", "{,}")
    if np.isclose(value, baseline):
        return f"$u_2 = {val_str}$ (Nilai acuan)"
    if value < baseline:
        return f"$u_2 = {val_str}$ (Penurunan cakupan vaksinasi)"
    return f"$u_2 = {val_str}$ (Peningkatan cakupan vaksinasi)"


def _describe_Av_label(value: float) -> str:
    val_str = f"{int(round(value)):,}".replace(",", ".")
    if np.isclose(value, 25_000.0):
        return f"$A_v = {val_str}$ (Acuan bebas penyakit)"
    if np.isclose(value, 150_000.0):
        return f"$A_v = {val_str}$ (Acuan endemik)"
    if value < 25_000.0:
        return f"$A_v = {val_str}$ (Penurunan laju rekrutmen vektor)"
    return f"$A_v = {val_str}$ (Peningkatan laju rekrutmen vektor)"


def run_u2_sweep(
    base_params: ModelParameters,
    initial_conditions: InitialConditions,
    u2_values: Iterable[float],
    t_span: tuple[float, float] = (0.0, 10.0),
    num_points: int = 1_001,
) -> list[SweepCurve]:
    """Menjalankan simulasi variasi tingkat kontrol vaksinasi ``u_2``."""
    curves: list[SweepCurve] = []
    for u2_val in u2_values:
        updated = base_params.with_updates(u2=float(u2_val))
        sim = run_simulation(updated, initial_conditions, t_span=t_span, num_points=num_points)
        curves.append(
            SweepCurve(
                parameter_name="u2",
                parameter_value=float(u2_val),
                label=_describe_u2_label(float(u2_val), baseline=base_params.u2),
                R0=sim.R0,
                simulation=sim,
            )
        )
    return curves


def run_Av_sweep(
    base_params: ModelParameters,
    initial_conditions: InitialConditions,
    Av_values: Iterable[float],
    t_span: tuple[float, float] = (0.0, 10.0),
    num_points: int = 1_001,
) -> list[SweepCurve]:
    """Menjalankan simulasi variasi laju rekrutmen nyamuk ``A_v``."""
    curves: list[SweepCurve] = []
    for av_val in Av_values:
        updated = base_params.with_updates(A_v=float(av_val))
        sim = run_simulation(updated, initial_conditions, t_span=t_span, num_points=num_points)
        curves.append(
            SweepCurve(
                parameter_name="A_v",
                parameter_value=float(av_val),
                label=_describe_Av_label(float(av_val)),
                R0=sim.R0,
                simulation=sim,
            )
        )
    return curves
