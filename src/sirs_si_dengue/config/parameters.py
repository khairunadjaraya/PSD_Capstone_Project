"""Konfigurasi parameter model SIRS-SI, kondisi awal, dan preset skenario Kota Tangerang.

Seluruh nilai acuan merujuk pada Tabel 2 dan Subbab 4.1 laporan penelitian
(penyesuaian atas Utomo & Azizah, 2024).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModelParameters:
    """Parameter biologis dan kontrol intervensi untuk model SIRS-SI penularan dengue.

    Semua laju dinyatakan dalam satuan per hari (/hari) dan ukuran populasi dalam
    jiwa (manusia) atau ekor (nyamuk). Parameter ``A_h`` dapat dikosongkan agar
    otomatis memenuhi hukum kekekalan populasi manusia konstan ``A_h = mu_h * N_h``.
    """

    N_h: float = 2_274.0
    mu_h: float = 1.0 / (65.0 * 365.0)
    mu_v: float = 1.0 / 30.0
    A_v: float = 25_000.0
    u1: float = 1.0
    u2: float = 0.90
    u3: float = 0.90
    b: float = 1.0
    beta_h: float = 0.75
    beta_v: float = 0.375
    gamma_h: float = 1.0 / 14.0
    c: float = 0.55
    theta_h: float = 0.87
    A_h_override: float | None = None

    def __post_init__(self) -> None:
        strictly_positive = {
            "N_h": self.N_h,
            "mu_h": self.mu_h,
            "mu_v": self.mu_v,
            "A_v": self.A_v,
            "b": self.b,
            "beta_h": self.beta_h,
            "beta_v": self.beta_v,
            "gamma_h": self.gamma_h,
            "c": self.c,
        }
        for name, value in strictly_positive.items():
            if value <= 0.0:
                raise ValueError(f"Parameter '{name}' harus bernilai positif, diperoleh {value}.")

        if self.theta_h < 0.0:
            raise ValueError(f"Parameter 'theta_h' tidak boleh negatif, diperoleh {self.theta_h}.")
        if self.u1 < 0.0:
            raise ValueError(f"Kontrol pengasapan 'u1' tidak boleh negatif, diperoleh {self.u1}.")
        if not (0.0 <= self.u2 < 1.0):
            raise ValueError(f"Kontrol vaksinasi 'u2' harus berada pada [0, 1), diperoleh {self.u2}.")
        if not (0.0 <= self.u3 <= 1.0):
            raise ValueError(f"Kontrol pengobatan 'u3' harus berada pada [0, 1], diperoleh {self.u3}.")
        if self.A_h_override is not None and self.A_h_override <= 0.0:
            raise ValueError(
                f"Parameter 'A_h_override' harus bernilai positif, diperoleh {self.A_h_override}."
            )

    @property
    def A_h(self) -> float:
        """Laju rekrutmen konstan manusia (jiwa/hari).

        Secara baku memenuhi ``A_h = mu_h * N_h`` agar total populasi manusia konstan.
        """
        if self.A_h_override is not None:
            return self.A_h_override
        return self.mu_h * self.N_h

    @property
    def preserves_human_population(self) -> bool:
        """Memeriksa apakah parameter memenuhi syarat populasi manusia konstan ``A_h = mu_h * N_h``."""
        return bool(np.isclose(self.A_h, self.mu_h * self.N_h, rtol=1e-12, atol=1e-15))

    def with_updates(self, **changes: Any) -> ModelParameters:
        """Mengembalikan salinan baru ``ModelParameters`` dengan nilai parameter yang diperbarui."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, float]:
        """Mengembalikan representasi kamus parameter (termasuk nilai ``A_h`` efektif)."""
        return {
            "A_h": self.A_h,
            "A_v": self.A_v,
            "mu_h": self.mu_h,
            "mu_v": self.mu_v,
            "u1": self.u1,
            "u2": self.u2,
            "u3": self.u3,
            "b": self.b,
            "beta_h": self.beta_h,
            "beta_v": self.beta_v,
            "gamma_h": self.gamma_h,
            "N_h": self.N_h,
            "c": self.c,
            "theta_h": self.theta_h,
        }


@dataclass(frozen=True)
class InitialConditions:
    """Nilai awal kelima kompartemen model SIRS-SI: ``(S_h, I_h, R_h, S_v, I_v)``."""

    S_h0: float = 1_943.0
    I_h0: float = 331.0
    R_h0: float = 0.0
    S_v0: float = 225.0
    I_v0: float = 50.0

    def __post_init__(self) -> None:
        values = {
            "S_h0": self.S_h0,
            "I_h0": self.I_h0,
            "R_h0": self.R_h0,
            "S_v0": self.S_v0,
            "I_v0": self.I_v0,
        }
        for name, value in values.items():
            if value < 0.0:
                raise ValueError(f"Kondisi awal '{name}' tidak boleh negatif, diperoleh {value}.")

    @property
    def total_human_initial(self) -> float:
        """Total populasi manusia awal ``S_h(0) + I_h(0) + R_h(0)``."""
        return self.S_h0 + self.I_h0 + self.R_h0

    @property
    def total_vector_initial(self) -> float:
        """Total populasi nyamuk awal ``S_v(0) + I_v(0)``."""
        return self.S_v0 + self.I_v0

    def as_array(self) -> NDArray[np.float64]:
        """Mengonversi kondisi awal ke vektor NumPy ``[S_h0, I_h0, R_h0, S_v0, I_v0]``."""
        return np.array(
            [self.S_h0, self.I_h0, self.R_h0, self.S_v0, self.I_v0],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ScenarioConfig:
    """Konfigurasi lengkap satu skenario simulasi dan analisis."""

    key: str
    name: str
    description: str
    params: ModelParameters
    initial_conditions: InitialConditions
    t_span: tuple[float, float] = (0.0, 10.0)
    num_points: int = 1_001

    def __post_init__(self) -> None:
        if self.t_span[1] <= self.t_span[0]:
            raise ValueError(f"Rentang waktu tidak valid: {self.t_span}.")
        if self.num_points < 2:
            raise ValueError(f"Jumlah titik evaluasi minimal 2, diperoleh {self.num_points}.")
        if self.params.preserves_human_population and not np.isclose(
            self.initial_conditions.total_human_initial,
            self.params.N_h,
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(
                "Total populasi manusia awal "
                f"({self.initial_conditions.total_human_initial}) tidak sama dengan "
                f"N_h ({self.params.N_h})."
            )


# ---------------------------------------------------------------------------
# Preset Studi Kasus Kota Tangerang (Laporan Penelitian 2026)
# ---------------------------------------------------------------------------

TANGERANG_INITIAL_CONDITIONS = InitialConditions(
    S_h0=1_943.0,
    I_h0=331.0,
    R_h0=0.0,
    S_v0=225.0,
    I_v0=50.0,
)

DISEASE_FREE_SCENARIO = ScenarioConfig(
    key="bebas_penyakit",
    name="Kondisi Bebas Penyakit (A_v = 25.000)",
    description="Skenario acuan bebas penyakit Kota Tangerang dengan R_0 < 1.",
    params=ModelParameters(A_v=25_000.0),
    initial_conditions=TANGERANG_INITIAL_CONDITIONS,
    t_span=(0.0, 10.0),
    num_points=1_001,
)

ENDEMIC_SCENARIO = ScenarioConfig(
    key="endemik",
    name="Kondisi Endemik (A_v = 150.000)",
    description="Skenario acuan endemik revisi Kota Tangerang dengan R_0 > 1.",
    params=ModelParameters(A_v=150_000.0),
    initial_conditions=TANGERANG_INITIAL_CONDITIONS,
    t_span=(0.0, 10.0),
    num_points=1_001,
)

ARCHIVE_ENDEMIC_SCENARIO = ScenarioConfig(
    key="endemik_arsip_50rb",
    name="Kondisi Endemik Pembanding Jurnal (A_v = 50.000)",
    description="Skenario pembanding A_v = 50.000 (R_0 sedikit di atas 1, arsip pembanding).",
    params=ModelParameters(A_v=50_000.0),
    initial_conditions=TANGERANG_INITIAL_CONDITIONS,
    t_span=(0.0, 10.0),
    num_points=1_001,
)

# Preset variasi parameter untuk validasi dinamis analisis sensitivitas (Subbab 4.7)
U2_SWEEP_FIVE_CURVES: tuple[float, ...] = (0.45, 0.60, 0.75, 0.90, 0.99)
U2_SWEEP_THREE_CURVES: tuple[float, ...] = (0.45, 0.90, 0.99)
AV_SWEEP_VALUES: tuple[float, ...] = (10_000.0, 25_000.0, 50_000.0, 80_000.0, 150_000.0)
