"""Definisi sistem persamaan diferensial biasa (PDB) non-linear model SIRS-SI.

Merujuk pada Subbab 3.2.4 dan notasi bantu Subbab 4.2 laporan penelitian.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sirs_si_dengue.config.parameters import ModelParameters

STATE_NAMES: tuple[str, ...] = ("S_h", "I_h", "R_h", "S_v", "I_v")
STATE_LABELS: dict[str, str] = {
    "S_h": "Manusia Rentan",
    "I_h": "Manusia Terinfeksi",
    "R_h": "Manusia Sembuh",
    "S_v": "Nyamuk Rentan",
    "I_v": "Nyamuk Terinfeksi",
}


@dataclass(frozen=True)
class AuxiliaryConstants:
    """Konstanta bantu aljabar untuk menyederhanakan penulisan analisis model.

    Definisi (Subbab 4.2):
        - ``k1 = gamma_h + c * u3 + mu_h`` (laju keluar total dari kompartemen ``I_h``)
        - ``k2 = mu_h + theta_h`` (laju keluar total dari kompartemen ``R_h``)
        - ``k3 = mu_v + u1`` (laju kematian total nyamuk akibat alami dan pengasapan)
        - ``recovery_rate = gamma_h + c * u3`` (laju kesembuhan total manusia)
        - ``q = 1 + (gamma_h + c * u3) / k2`` (rasio pengali ``I_h*`` terhadap ``S_h*``)
    """

    k1: float
    k2: float
    k3: float
    recovery_rate: float
    q: float


def compute_auxiliary_constants(params: ModelParameters) -> AuxiliaryConstants:
    """Menghitung konstanta bantu ``(k1, k2, k3, recovery_rate, q)`` dari parameter model."""
    recovery_rate = params.gamma_h + params.c * params.u3
    k1 = recovery_rate + params.mu_h
    k2 = params.mu_h + params.theta_h
    k3 = params.mu_v + params.u1
    q = 1.0 + recovery_rate / k2
    return AuxiliaryConstants(
        k1=k1,
        k2=k2,
        k3=k3,
        recovery_rate=recovery_rate,
        q=q,
    )


def sirs_si_rhs(
    t: float,
    state: ArrayLike,
    params: ModelParameters,
) -> NDArray[np.float64]:
    """Menghitung ruas kanan sistem 5 PDB non-linear model SIRS-SI.

    Parameters
    ----------
    t : float
        Waktu pengamatan (hari). Sistem bersifat autonomus sehingga ``t`` tidak
        muncul eksplisit, namun dipertahankan agar kompatibel dengan ``scipy.integrate.solve_ivp``.
    state : ArrayLike
        Vektor keadaan ``[S_h, I_h, R_h, S_v, I_v]``.
    params : ModelParameters
        Parameter biologis dan kontrol model SIRS-SI.

    Returns
    -------
    NDArray[np.float64]
        Vektor laju perubahan ``[dS_h/dt, dI_h/dt, dR_h/dt, dS_v/dt, dI_v/dt]``.
    """
    _ = t  # Sistem autonomus (parameter kontrol konstan terhadap waktu)
    y = np.asarray(state, dtype=np.float64)
    if y.shape != (5,):
        raise ValueError(f"Vektor keadaan harus berukuran (5,), diperoleh {y.shape}.")

    S_h, I_h, R_h, S_v, I_v = y
    aux = compute_auxiliary_constants(params)

    human_infection_flux = (1.0 - params.u2) * params.b * params.beta_h * S_h * I_v / params.N_h
    vector_infection_flux = params.b * params.beta_v * S_v * I_h / params.N_h

    dS_h = params.A_h - human_infection_flux - params.mu_h * S_h + params.theta_h * R_h
    dI_h = human_infection_flux - aux.k1 * I_h
    dR_h = aux.recovery_rate * I_h - aux.k2 * R_h
    dS_v = params.A_v - vector_infection_flux - aux.k3 * S_v
    dI_v = vector_infection_flux - aux.k3 * I_v

    return np.array([dS_h, dI_h, dR_h, dS_v, dI_v], dtype=np.float64)


def human_population_total(state_trajectory: ArrayLike) -> NDArray[np.float64]:
    """Menghitung jumlah populasi manusia total ``S_h + I_h + R_h`` pada vektor atau trayektori."""
    arr = np.asarray(state_trajectory, dtype=np.float64)
    if arr.ndim == 1:
        return np.array(arr[0] + arr[1] + arr[2], dtype=np.float64)
    return arr[0] + arr[1] + arr[2]


def vector_population_total(state_trajectory: ArrayLike) -> NDArray[np.float64]:
    """Menghitung jumlah populasi nyamuk total ``S_v + I_v`` pada vektor atau trayektori."""
    arr = np.asarray(state_trajectory, dtype=np.float64)
    if arr.ndim == 1:
        return np.array(arr[3] + arr[4], dtype=np.float64)
    return arr[3] + arr[4]
