"""Analisis kestabilan lokal melalui matriks Jacobian, nilai eigen, dan kriteria Routh-Hurwitz.

Merujuk pada Subbab 2.7, 3.5, dan 4.4 laporan penelitian (Perko, 2001; Allen, 2007).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sirs_si_dengue.analysis.equilibrium import (
    EquilibriumResult,
    compute_disease_free_equilibrium,
    compute_endemic_equilibrium,
)
from sirs_si_dengue.config.parameters import ModelParameters
from sirs_si_dengue.models.ode_system import compute_auxiliary_constants, sirs_si_rhs


@dataclass(frozen=True)
class RouthHurwitzOrder2:
    """Kriteria Routh-Hurwitz orde 2 untuk polinomial ``lambda^2 + a1*lambda + a2 = 0``."""

    a1: float
    a2: float
    satisfied: bool


@dataclass(frozen=True)
class RouthHurwitzOrder3:
    """Kriteria Routh-Hurwitz orde 3 untuk polinomial ``lambda^3 + a1*lambda^2 + a2*lambda + a3 = 0``."""

    a1: float
    a2: float
    a3: float
    hurwitz_margin: float  # a1 * a2 - a3
    satisfied: bool


@dataclass(frozen=True)
class StabilityResult:
    """Ringkasan hasil analisis kestabilan lokal pada suatu titik kesetimbangan."""

    equilibrium: EquilibriumResult
    jacobian: NDArray[np.float64]
    eigenvalues: NDArray[np.complex128]
    max_real_part: float
    is_locally_asymptotically_stable: bool
    has_oscillation: bool
    classification: str
    routh_hurwitz_2: RouthHurwitzOrder2 | None = None
    routh_hurwitz_3: RouthHurwitzOrder3 | None = None


def jacobian_matrix(state: ArrayLike, params: ModelParameters) -> NDArray[np.float64]:
    """Menghitung matriks Jacobian analitik ``5 x 5`` dari sistem PDB SIRS-SI pada ``state``.

    Urutan baris dan kolom mengikuti ``(S_h, I_h, R_h, S_v, I_v)`` (Gambar 3 laporan).
    """
    y = np.asarray(state, dtype=np.float64)
    if y.shape != (5,):
        raise ValueError(f"Vektor keadaan harus berukuran (5,), diperoleh {y.shape}.")

    S_h, I_h, _R_h, S_v, I_v = y
    aux = compute_auxiliary_constants(params)

    lambda_h = (1.0 - params.u2) * params.b * params.beta_h * I_v / params.N_h
    beta_h_eff_S = (1.0 - params.u2) * params.b * params.beta_h * S_h / params.N_h
    beta_v_eff_S = params.b * params.beta_v * S_v / params.N_h
    lambda_v = params.b * params.beta_v * I_h / params.N_h

    return np.array(
        [
            [-lambda_h - params.mu_h, 0.0, params.theta_h, 0.0, -beta_h_eff_S],
            [lambda_h, -aux.k1, 0.0, 0.0, beta_h_eff_S],
            [0.0, aux.recovery_rate, -aux.k2, 0.0, 0.0],
            [0.0, -beta_v_eff_S, 0.0, -lambda_v - aux.k3, 0.0],
            [0.0, beta_v_eff_S, 0.0, lambda_v, -aux.k3],
        ],
        dtype=np.float64,
    )


def numerical_jacobian_finite_diff(
    state: ArrayLike,
    params: ModelParameters,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Menghitung matriks Jacobian numerik melalui beda hingga pusat untuk verifikasi silang."""
    y = np.asarray(state, dtype=np.float64)
    J_num = np.zeros((5, 5), dtype=np.float64)
    for j in range(5):
        step = max(eps, eps * abs(y[j]))
        y_plus = y.copy()
        y_minus = y.copy()
        y_plus[j] += step
        y_minus[j] -= step
        J_num[:, j] = (sirs_si_rhs(0.0, y_plus, params) - sirs_si_rhs(0.0, y_minus, params)) / (
            2.0 * step
        )
    return J_num


def _reduced_endemic_jacobian(state: NDArray[np.float64], params: ModelParameters) -> NDArray[np.float64]:
    """Matriks Jacobian tereduksi ``3 x 3`` dalam koordinat ``(I_h, R_h, I_v)``.

    Diperoleh dengan memanfaatkan dua mode peluruhan eksak populasi total
    ``lambda = -mu_h`` (manusia) dan ``lambda = -k_3`` (nyamuk), sehingga polinomial
    karakteristiknya persis sama dengan faktor kubik polinomial karakteristik ``J(E^*)``.
    """
    S_h, I_h, _R_h, S_v, I_v = state
    aux = compute_auxiliary_constants(params)

    lambda_h = (1.0 - params.u2) * params.b * params.beta_h * I_v / params.N_h
    beta_h_eff_S = (1.0 - params.u2) * params.b * params.beta_h * S_h / params.N_h
    beta_v_eff_S = params.b * params.beta_v * S_v / params.N_h
    lambda_v = params.b * params.beta_v * I_h / params.N_h

    return np.array(
        [
            [-lambda_h - aux.k1, -lambda_h, beta_h_eff_S],
            [aux.recovery_rate, -aux.k2, 0.0],
            [beta_v_eff_S, 0.0, -lambda_v - aux.k3],
        ],
        dtype=np.float64,
    )


def _check_routh_hurwitz_order2(a1: float, a2: float) -> RouthHurwitzOrder2:
    """Memeriksa kriteria Routh-Hurwitz orde 2: ``a1 > 0`` dan ``a2 > 0``."""
    return RouthHurwitzOrder2(a1=a1, a2=a2, satisfied=bool(a1 > 0.0 and a2 > 0.0))


def _check_routh_hurwitz_order3(J_red: NDArray[np.float64]) -> RouthHurwitzOrder3:
    """Mengekstrak koefisien kubik eksak dari ``J_red`` dan memeriksa kriteria Routh-Hurwitz orde 3."""
    M = -J_red
    a1 = float(np.trace(M))
    # Jumlah minor utama 2x2 dari M = -J_red
    a2 = float(
        (M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
        + (M[0, 0] * M[2, 2] - M[0, 2] * M[2, 0])
        + (M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1])
    )
    a3 = float(np.linalg.det(M))
    margin = a1 * a2 - a3
    satisfied = bool(a1 > 0.0 and a3 > 0.0 and margin > 0.0)
    return RouthHurwitzOrder3(
        a1=a1,
        a2=a2,
        a3=a3,
        hurwitz_margin=margin,
        satisfied=satisfied,
    )


def _order_eigenvalues_report_style(
    eigenvalues: NDArray[np.complex128],
    params: ModelParameters,
    is_endemic: bool,
) -> NDArray[np.complex128]:
    """Mengurutkan nilai eigen agar konsisten dengan konvensi penomoran pada Tabel 4 laporan."""
    aux = compute_auxiliary_constants(params)
    remaining = list(eigenvalues)

    def pop_closest(target: float) -> complex:
        idx = int(np.argmin([abs(val - target) for val in remaining]))
        return remaining.pop(idx)

    ordered: list[complex] = []
    ordered.append(pop_closest(-params.mu_h))
    if is_endemic:
        ordered.append(pop_closest(-aux.k3))
        # Sisa 3 nilai eigen dari kubik: urutkan real dulu, lalu kompleks sekawan (+i, -i)
        reals = sorted([v for v in remaining if abs(v.imag) <= 1e-10], key=lambda z: z.real)
        complexes = sorted(
            [v for v in remaining if abs(v.imag) > 1e-10],
            key=lambda z: (-z.imag, z.real),
        )
        ordered.extend(reals)
        ordered.extend(complexes)
    else:
        ordered.append(pop_closest(-aux.k2))
        ordered.append(pop_closest(-aux.k3))
        # Sisa 2 nilai eigen subblok (I_h, I_v): paling negatif dulu (lambda_4, lambda_5)
        remaining.sort(key=lambda z: (z.real, -z.imag))
        ordered.extend(remaining)

    return np.array(ordered, dtype=np.complex128)


def _classify_stability(eigenvalues: NDArray[np.complex128], tol: float = 1e-12) -> tuple[bool, bool, str]:
    """Mengklasifikasikan kestabilan lokal berdasarkan bagian real dan imajiner nilai eigen."""
    real_parts = np.real(eigenvalues)
    imag_parts = np.imag(eigenvalues)
    max_real = float(np.max(real_parts))
    has_oscillation = bool(np.any(np.abs(imag_parts) > 1e-9))

    if max_real < -tol:
        if has_oscillation:
            label = "Stabil asimtotik lokal (osilasi teredam)"
        else:
            label = "Stabil asimtotik lokal"
        return True, has_oscillation, label
    if max_real > tol:
        return False, has_oscillation, "Tidak stabil"
    return False, has_oscillation, "Kritis / non-hiperbolik (linearisasi tidak cukup)"


def analyze_local_stability(
    equilibrium: EquilibriumResult,
    params: ModelParameters,
) -> StabilityResult:
    """Menganalisis kestabilan lokal pada titik kesetimbangan yang diberikan."""
    if not equilibrium.exists or equilibrium.state is None:
        raise ValueError(
            f"Titik kesetimbangan {equilibrium.symbol} tidak eksis untuk R_0 = {equilibrium.R0:.4f}."
        )

    J = jacobian_matrix(equilibrium.state, params)
    raw_eigenvalues = np.linalg.eigvals(J).astype(np.complex128)
    is_endemic = equilibrium.symbol == "E^*"
    eigenvalues = _order_eigenvalues_report_style(raw_eigenvalues, params, is_endemic=is_endemic)

    is_stable, has_osc, classification = _classify_stability(eigenvalues)
    max_real = float(np.max(np.real(eigenvalues)))

    rh2: RouthHurwitzOrder2 | None = None
    rh3: RouthHurwitzOrder3 | None = None
    aux = compute_auxiliary_constants(params)

    if not is_endemic:
        a1 = aux.k1 + aux.k3
        a2 = aux.k1 * aux.k3 * (1.0 - equilibrium.R0**2)
        rh2 = _check_routh_hurwitz_order2(a1, a2)
    else:
        J_red = _reduced_endemic_jacobian(equilibrium.state, params)
        rh3 = _check_routh_hurwitz_order3(J_red)

    return StabilityResult(
        equilibrium=equilibrium,
        jacobian=J,
        eigenvalues=eigenvalues,
        max_real_part=max_real,
        is_locally_asymptotically_stable=is_stable,
        has_oscillation=has_osc,
        classification=classification,
        routh_hurwitz_2=rh2,
        routh_hurwitz_3=rh3,
    )


def analyze_disease_free_stability(params: ModelParameters) -> StabilityResult:
    """Shortcut analisis kestabilan lokal pada titik kesetimbangan bebas penyakit ``E_0``."""
    e0 = compute_disease_free_equilibrium(params)
    return analyze_local_stability(e0, params)


def analyze_endemic_stability(params: ModelParameters) -> StabilityResult:
    """Shortcut analisis kestabilan lokal pada titik kesetimbangan endemik ``E^*``."""
    e_star = compute_endemic_equilibrium(params)
    return analyze_local_stability(e_star, params)
