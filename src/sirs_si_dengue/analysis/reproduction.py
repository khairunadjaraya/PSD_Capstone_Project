"""Perhitungan bilangan reproduksi dasar (R_0) menggunakan metode Next Generation Matrix (NGM).

Merujuk pada Subbab 2.6, 3.4, dan 4.3 laporan penelitian (Diekmann et al., 1990;
van den Driessche & Watmough, 2002).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sirs_si_dengue.config.parameters import ModelParameters
from sirs_si_dengue.models.ode_system import compute_auxiliary_constants


@dataclass(frozen=True)
class NGMResult:
    """Hasil lengkap penurunan Next Generation Matrix dan nilai R_0."""

    F: NDArray[np.float64]
    V: NDArray[np.float64]
    V_inv: NDArray[np.float64]
    FV_inv: NDArray[np.float64]
    R0_human_to_vector_factor: float
    R0_vector_to_human_factor: float
    R0_squared: float
    R0: float
    regime: str


def compute_next_generation_matrix(params: ModelParameters) -> NGMResult:
    """Membangun matriks ``F``, ``V``, ``V^{-1}``, ``FV^{-1}``, dan menghitung ``R_0 = rho(FV^{-1})``.

    Kompartemen terinfeksi disusun dalam urutan ``(I_h, I_v)`` dan dievaluasi pada
    titik kesetimbangan bebas penyakit ``E_0 = (A_h/mu_h, 0, 0, A_v/k_3, 0)``.
    """
    aux = compute_auxiliary_constants(params)
    S_h0 = params.A_h / params.mu_h
    S_v0 = params.A_v / aux.k3

    f_12 = (1.0 - params.u2) * params.b * params.beta_h * S_h0 / params.N_h
    f_21 = params.b * params.beta_v * S_v0 / params.N_h

    F = np.array(
        [
            [0.0, f_12],
            [f_21, 0.0],
        ],
        dtype=np.float64,
    )
    V = np.array(
        [
            [aux.k1, 0.0],
            [0.0, aux.k3],
        ],
        dtype=np.float64,
    )
    V_inv = np.array(
        [
            [1.0 / aux.k1, 0.0],
            [0.0, 1.0 / aux.k3],
        ],
        dtype=np.float64,
    )
    FV_inv = F @ V_inv

    # Jari-jari spektral dari matriks 2x2 anti-diagonal FV^{-1}
    eigenvalues = np.linalg.eigvals(FV_inv)
    r0_spectral = float(np.max(np.abs(eigenvalues)))

    # Faktor dua jalur penularan (nyamuk -> manusia dan manusia -> nyamuk)
    vector_to_human_factor = float(FV_inv[0, 1])
    human_to_vector_factor = float(FV_inv[1, 0])
    r0_squared = vector_to_human_factor * human_to_vector_factor

    if r0_spectral < 1.0:
        regime = "Bebas penyakit (R_0 < 1)"
    elif np.isclose(r0_spectral, 1.0, atol=1e-12):
        regime = "Ambang batas (R_0 = 1)"
    else:
        regime = "Endemik (R_0 > 1)"

    return NGMResult(
        F=F,
        V=V,
        V_inv=V_inv,
        FV_inv=FV_inv,
        R0_human_to_vector_factor=human_to_vector_factor,
        R0_vector_to_human_factor=vector_to_human_factor,
        R0_squared=r0_squared,
        R0=r0_spectral,
        regime=regime,
    )


def compute_basic_reproduction_number(params: ModelParameters) -> float:
    """Menghitung bilangan reproduksi dasar ``R_0`` dalam bentuk rumus eksplisit tertutup."""
    aux = compute_auxiliary_constants(params)
    S_h0 = params.A_h / params.mu_h
    r0_squared = (
        (1.0 - params.u2)
        * (params.b**2)
        * params.beta_h
        * params.beta_v
        * S_h0
        * params.A_v
    ) / (aux.k1 * (aux.k3**2) * (params.N_h**2))
    return float(np.sqrt(r0_squared))


def compute_critical_vaccination_rate(params: ModelParameters) -> float:
    """Menghitung ambang batas kritis kontrol vaksinasi ``u_2^*`` agar ``R_0 = 1``.

    Nilai negatif berarti ``R_0 < 1`` bahkan tanpa vaksinasi (``u_2 = 0``).
    """
    params_no_vaccine = params.with_updates(u2=0.0)
    r0_no_vaccine_sq = compute_basic_reproduction_number(params_no_vaccine) ** 2
    return float(1.0 - 1.0 / r0_no_vaccine_sq)


def compute_critical_mosquito_recruitment(params: ModelParameters) -> float:
    """Menghitung ambang batas kritis laju rekrutmen nyamuk ``A_v^*`` agar ``R_0 = 1``."""
    aux = compute_auxiliary_constants(params)
    S_h0 = params.A_h / params.mu_h
    numerator = aux.k1 * (aux.k3**2) * (params.N_h**2)
    denominator = (1.0 - params.u2) * (params.b**2) * params.beta_h * params.beta_v * S_h0
    return float(numerator / denominator)
