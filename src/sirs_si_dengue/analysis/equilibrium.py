"""Penentuan titik kesetimbangan bebas penyakit (E_0) dan endemik (E^*).

Merujuk pada Subbab 3.3 dan 4.2 laporan penelitian.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sirs_si_dengue.analysis.reproduction import compute_basic_reproduction_number
from sirs_si_dengue.config.parameters import ModelParameters
from sirs_si_dengue.models.ode_system import compute_auxiliary_constants, sirs_si_rhs


@dataclass(frozen=True)
class EquilibriumResult:
    """Representasi titik kesetimbangan sistem PDB SIRS-SI beserta verifikasi residu."""

    kind: str
    symbol: str
    exists: bool
    state: NDArray[np.float64] | None
    residual_vector: NDArray[np.float64] | None
    max_abs_residual: float | None
    R0: float

    @property
    def as_dict(self) -> dict[str, float] | None:
        """Mengembalikan komponen kesetimbangan dalam bentuk kamus ``{kompartemen: nilai}``."""
        if self.state is None:
            return None
        return {
            "S_h": float(self.state[0]),
            "I_h": float(self.state[1]),
            "R_h": float(self.state[2]),
            "S_v": float(self.state[3]),
            "I_v": float(self.state[4]),
        }


def compute_disease_free_equilibrium(params: ModelParameters) -> EquilibriumResult:
    """Menghitung titik kesetimbangan bebas penyakit ``E_0 = (A_h/mu_h, 0, 0, A_v/k_3, 0)``."""
    aux = compute_auxiliary_constants(params)
    r0 = compute_basic_reproduction_number(params)

    state = np.array(
        [
            params.A_h / params.mu_h,
            0.0,
            0.0,
            params.A_v / aux.k3,
            0.0,
        ],
        dtype=np.float64,
    )
    residual = sirs_si_rhs(0.0, state, params)

    return EquilibriumResult(
        kind="Bebas penyakit",
        symbol="E_0",
        exists=True,
        state=state,
        residual_vector=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
        R0=r0,
    )


def compute_endemic_equilibrium(params: ModelParameters) -> EquilibriumResult:
    """Menghitung titik kesetimbangan endemik ``E^*`` yang eksis dan tunggal saat ``R_0 > 1``."""
    aux = compute_auxiliary_constants(params)
    r0 = compute_basic_reproduction_number(params)
    r0_sq = r0**2

    if r0 <= 1.0:
        return EquilibriumResult(
            kind="Endemik",
            symbol="E^*",
            exists=False,
            state=None,
            residual_vector=None,
            max_abs_residual=None,
            R0=r0,
        )

    S_h0 = params.A_h / params.mu_h
    numerator = aux.k1 * (aux.k3**2) * params.N_h * (r0_sq - 1.0)
    denominator = (
        params.b
        * params.beta_v
        * (
            aux.k1 * aux.k3
            + aux.q * (1.0 - params.u2) * params.b * params.beta_h * params.A_v / params.N_h
        )
    )

    I_h_star = numerator / denominator
    R_h_star = (aux.recovery_rate / aux.k2) * I_h_star
    S_h_star = S_h0 - aux.q * I_h_star
    S_v_star = (params.A_v * params.N_h) / (params.b * params.beta_v * I_h_star + aux.k3 * params.N_h)
    I_v_star = (params.b * params.beta_v * S_v_star * I_h_star) / (aux.k3 * params.N_h)

    state = np.array([S_h_star, I_h_star, R_h_star, S_v_star, I_v_star], dtype=np.float64)
    exists = bool(np.all(state > 0.0))
    residual = sirs_si_rhs(0.0, state, params)

    return EquilibriumResult(
        kind="Endemik",
        symbol="E^*",
        exists=exists,
        state=state if exists else None,
        residual_vector=residual if exists else None,
        max_abs_residual=float(np.max(np.abs(residual))) if exists else None,
        R0=r0,
    )


def compute_all_equilibria(params: ModelParameters) -> tuple[EquilibriumResult, EquilibriumResult]:
    """Mengembalikan pasangan ``(E_0, E^*)`` untuk himpunan parameter yang diberikan."""
    return (
        compute_disease_free_equilibrium(params),
        compute_endemic_equilibrium(params),
    )
