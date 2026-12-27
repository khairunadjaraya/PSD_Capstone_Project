"""Analisis sensitivitas ternormalisasi maju (normalized forward sensitivity index) terhadap R_0.

Merujuk pada Subbab 2.9 dan 4.6 laporan penelitian (Chitnis et al., 2008):
    Y_p^{R_0} = (d R_0 / d p) * (p / R_0)

Catatan penting sesuai Subbab 4.6:
    Indeks sensitivitas dievaluasi pada rumus R_0 setelah substitusi A_h = mu_h * N_h
    (populasi manusia N_h konstan), sehingga indeks terhadap A_h dan theta_h bernilai 0,
    sedangkan indeks terhadap mu_h bernilai -mu_h / (2 * k_1) = -0,00004.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sirs_si_dengue.analysis.reproduction import compute_basic_reproduction_number
from sirs_si_dengue.config.parameters import ModelParameters
from sirs_si_dengue.models.ode_system import compute_auxiliary_constants


@dataclass(frozen=True)
class SensitivityEntry:
    """Entri hasil indeks sensitivitas satu parameter terhadap R_0."""

    symbol: str
    latex_symbol: str
    description: str
    short_label: str
    parameter_value: float
    analytical_index: float
    numerical_index: float
    abs_discrepancy: float
    direction: str


@dataclass(frozen=True)
class SensitivityReport:
    """Laporan lengkap indeks sensitivitas seluruh 13 parameter model SIRS-SI."""

    base_R0: float
    entries: tuple[SensitivityEntry, ...]
    max_analytical_vs_numerical_error: float

    def ranked_by_magnitude(self) -> list[SensitivityEntry]:
        """Mengembalikan daftar parameter terurut dari ``|Y_p^{R_0}|`` terbesar ke terkecil."""
        return sorted(self.entries, key=lambda item: abs(item.analytical_index), reverse=True)

    def by_symbol(self, symbol: str) -> SensitivityEntry:
        """Mengambil satu entri sensitivitas berdasarkan simbol parameter."""
        for entry in self.entries:
            if entry.symbol == symbol:
                return entry
        raise KeyError(f"Simbol parameter '{symbol}' tidak ditemukan pada laporan sensitivitas.")


# Urutan baku 13 parameter sesuai Tabel 5 laporan penelitian
PARAMETER_METADATA: tuple[tuple[str, str, str, str], ...] = (
    ("u1", r"$u_1$", "Kontrol pengasapan", "Pengasapan"),
    ("u2", r"$u_2$", "Kontrol vaksinasi", "Vaksinasi"),
    ("u3", r"$u_3$", "Kontrol pengobatan", "Pengobatan"),
    ("b", r"$b$", "Laju gigitan nyamuk", "Laju gigitan"),
    ("mu_v", r"$\mu_v$", "Laju kematian alami nyamuk", "Kematian nyamuk"),
    ("mu_h", r"$\mu_h$", "Laju kematian alami manusia", "Kematian manusia"),
    ("beta_h", r"$\beta_h$", "Probabilitas penularan nyamuk ke manusia", "Nyamuk → Manusia"),
    ("beta_v", r"$\beta_v$", "Probabilitas penularan manusia ke nyamuk", "Manusia → Nyamuk"),
    ("A_v", r"$A_v$", "Laju rekrutmen nyamuk", "Rekrutmen nyamuk"),
    ("A_h", r"$A_h$", "Laju rekrutmen manusia", "Rekrutmen manusia"),
    ("c", r"$c$", "Koefisien efektivitas pengobatan", "Efektivitas obat"),
    ("gamma_h", r"$\gamma_h$", "Laju kesembuhan alami manusia", "Sembuh alami"),
    ("theta_h", r"$\theta_h$", "Laju hilangnya kekebalan manusia", "Hilang kekebalan"),
)


def _analytical_indices_constant_Nh(params: ModelParameters) -> dict[str, float]:
    """Rumus analitik eksak indeks sensitivitas ternormalisasi maju (dengan ``A_h = mu_h * N_h``)."""
    aux = compute_auxiliary_constants(params)
    return {
        "u1": -params.u1 / aux.k3,
        "u2": -0.5 * params.u2 / (1.0 - params.u2),
        "u3": -0.5 * (params.c * params.u3) / aux.k1,
        "b": 1.0,
        "mu_v": -params.mu_v / aux.k3,
        "mu_h": -0.5 * params.mu_h / aux.k1,
        "beta_h": 0.5,
        "beta_v": 0.5,
        "A_v": 0.5,
        "A_h": 0.0,
        "c": -0.5 * (params.c * params.u3) / aux.k1,
        "gamma_h": -0.5 * params.gamma_h / aux.k1,
        "theta_h": 0.0,
    }


def _numerical_sensitivity_index(
    params: ModelParameters,
    symbol: str,
    rel_step: float = 1e-6,
) -> float:
    """Verifikasi silang indeks sensitivitas melalui turunan beda hingga pusat."""
    # Sesuai Subbab 4.6: setelah substitusi A_h = mu_h * N_h (N_h konstan),
    # A_h tidak muncul secara independen di dalam rumus R_0.
    if symbol == "A_h":
        return 0.0

    p0 = float(getattr(params, symbol))
    if p0 == 0.0:
        return 0.0

    # Pastikan A_h tetap terikat ke mu_h * N_h saat mu_h diganggu
    base = params.with_updates(A_h_override=None)
    r0 = compute_basic_reproduction_number(base)

    dp = p0 * rel_step
    p_plus = base.with_updates(**{symbol: p0 + dp})
    p_minus = base.with_updates(**{symbol: p0 - dp})

    r0_plus = compute_basic_reproduction_number(p_plus)
    r0_minus = compute_basic_reproduction_number(p_minus)
    dR0_dp = (r0_plus - r0_minus) / (2.0 * dp)
    return float(dR0_dp * (p0 / r0))


def _classify_direction(index_value: float) -> str:
    if np.isclose(index_value, 0.0, atol=1e-12):
        return "Netral"
    return "Positif (menaikkan R_0)" if index_value > 0.0 else "Negatif (menekan R_0)"


def compute_sensitivity_analysis(params: ModelParameters) -> SensitivityReport:
    """Menghitung indeks sensitivitas analitik & numerik untuk seluruh 13 parameter model."""
    base_params = params.with_updates(A_h_override=None)
    base_r0 = compute_basic_reproduction_number(base_params)
    analytical_map = _analytical_indices_constant_Nh(base_params)

    entries: list[SensitivityEntry] = []
    max_err = 0.0

    for symbol, latex_symbol, description, short_label in PARAMETER_METADATA:
        param_value = float(getattr(base_params, symbol))
        idx_analytical = float(analytical_map[symbol])
        idx_numerical = _numerical_sensitivity_index(base_params, symbol)
        discrepancy = abs(idx_analytical - idx_numerical)
        max_err = max(max_err, discrepancy)

        entries.append(
            SensitivityEntry(
                symbol=symbol,
                latex_symbol=latex_symbol,
                description=description,
                short_label=short_label,
                parameter_value=param_value,
                analytical_index=idx_analytical,
                numerical_index=idx_numerical,
                abs_discrepancy=discrepancy,
                direction=_classify_direction(idx_analytical),
            )
        )

    return SensitivityReport(
        base_R0=base_r0,
        entries=tuple(entries),
        max_analytical_vs_numerical_error=max_err,
    )
