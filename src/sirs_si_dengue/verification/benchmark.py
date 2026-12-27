"""Verifikasi numerik komprehensif hasil implementasi terhadap seluruh angka laporan penelitian.

Mengecek kecocokan:
- Bilangan reproduksi dasar R_0 pada skenario acuan & skenario variasi
- Titik kesetimbangan E_0, E^* (Av=150.000), dan E^* arsip (Av=50.000)
- Nilai eigen & koefisien Routh-Hurwitz orde 2 dan orde 3
- Seluruh 13 indeks sensitivitas ternormalisasi maju (Tabel 5)
- Nilai trayektori simulasi numerik pada t=2, t=5, t=10 serta titik puncak/minimum
- Nilai akhir variasi parameter u_2 dan A_v pada t=10 hari (Subbab 4.7)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sirs_si_dengue.analysis.equilibrium import (
    compute_disease_free_equilibrium,
    compute_endemic_equilibrium,
)
from sirs_si_dengue.analysis.reproduction import compute_basic_reproduction_number
from sirs_si_dengue.analysis.sensitivity import compute_sensitivity_analysis
from sirs_si_dengue.analysis.stability import (
    analyze_disease_free_stability,
    analyze_endemic_stability,
)
from sirs_si_dengue.config.parameters import (
    ARCHIVE_ENDEMIC_SCENARIO,
    DISEASE_FREE_SCENARIO,
    ENDEMIC_SCENARIO,
    TANGERANG_INITIAL_CONDITIONS,
)
from sirs_si_dengue.simulation.numerical_solver import run_scenario, run_simulation


@dataclass(frozen=True)
class BenchmarkCheck:
    """Satu butir perbandingan antara hasil komputasi kode dan nilai acuan laporan."""

    category: str
    metric: str
    computed: float
    report_reference: float
    abs_diff: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class VerificationSummary:
    """Ringkasan seluruh pemeriksaan benchmark numerik."""

    checks: tuple[BenchmarkCheck, ...]

    @property
    def total_checks(self) -> int:
        return len(self.checks)

    @property
    def passed_checks(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def all_passed(self) -> bool:
        return self.passed_checks == self.total_checks


def _make_check(
    category: str,
    metric: str,
    computed: float,
    reference: float,
    tolerance: float,
) -> BenchmarkCheck:
    diff = abs(computed - reference)
    return BenchmarkCheck(
        category=category,
        metric=metric,
        computed=computed,
        report_reference=reference,
        abs_diff=diff,
        tolerance=tolerance,
        passed=bool(diff <= tolerance),
    )


def run_report_verification() -> VerificationSummary:
    """Menjalankan seluruh pemeriksaan kecocokan numerik terhadap laporan penelitian."""
    checks: list[BenchmarkCheck] = []

    p_df = DISEASE_FREE_SCENARIO.params
    p_en = ENDEMIC_SCENARIO.params
    p_50 = ARCHIVE_ENDEMIC_SCENARIO.params

    # 1. Bilangan Reproduksi Dasar R_0
    checks.extend(
        [
            _make_check("R_0", "R_0 (Av=25.000, u2=0,90)", compute_basic_reproduction_number(p_df), 0.7150, 1e-4),
            _make_check("R_0", "R_0 (Av=150.000, u2=0,90)", compute_basic_reproduction_number(p_en), 1.7513, 1e-4),
            _make_check("R_0", "R_0 (Av=50.000, u2=0,90)", compute_basic_reproduction_number(p_50), 1.0111, 1e-4),
            _make_check("R_0", "R_0 (Av=80.000, u2=0,90)", compute_basic_reproduction_number(p_df.with_updates(A_v=80_000.0)), 1.2790, 1e-4),
            _make_check("R_0", "R_0 (Av=25.000, u2=0,99)", compute_basic_reproduction_number(p_df.with_updates(u2=0.99)), 0.2261, 1e-4),
            _make_check("R_0", "R_0 (Av=150.000, u2=0,99)", compute_basic_reproduction_number(p_en.with_updates(u2=0.99)), 0.5538, 1e-4),
            _make_check("R_0", "R_0 (Av=25.000, u2=0,75)", compute_basic_reproduction_number(p_df.with_updates(u2=0.75)), 1.1305, 1e-4),
            _make_check("R_0", "R_0 (Av=25.000, u2=0,60)", compute_basic_reproduction_number(p_df.with_updates(u2=0.60)), 1.4300, 1e-4),
            _make_check("R_0", "R_0 (Av=25.000, u2=0,45)", compute_basic_reproduction_number(p_df.with_updates(u2=0.45)), 1.6768, 1e-4),
        ]
    )

    # 2. Titik Kesetimbangan E_0 & E^*
    e0 = compute_disease_free_equilibrium(p_df)
    e_star = compute_endemic_equilibrium(p_en)
    e_star_50 = compute_endemic_equilibrium(p_50)
    assert e0.state is not None and e_star.state is not None and e_star_50.state is not None

    checks.extend(
        [
            _make_check("Kesetimbangan", "E_0: S_h^0 (Av=25.000)", float(e0.state[0]), 2_274.0, 1e-6),
            _make_check("Kesetimbangan", "E_0: S_v^0 (Av=25.000)", float(e0.state[3]), 24_193.55, 0.01),
            _make_check("Kesetimbangan", "E^*: S_h^* (Av=150.000)", float(e_star.state[0]), 843.89, 0.02),
            _make_check("Kesetimbangan", "E^*: I_h^* (Av=150.000)", float(e_star.state[1]), 866.19, 0.02),
            _make_check("Kesetimbangan", "E^*: R_h^* (Av=150.000)", float(e_star.state[2]), 563.92, 0.02),
            _make_check("Kesetimbangan", "E^*: S_v^* (Av=150.000)", float(e_star.state[3]), 127_532.10, 0.05),
            _make_check("Kesetimbangan", "E^*: I_v^* (Av=150.000)", float(e_star.state[4]), 17_629.19, 0.05),
            _make_check("Kesetimbangan", "E^* arsip: I_h^* (Av=50.000)", float(e_star_50.state[1]), 24.82, 0.02),
        ]
    )

    # 3. Kestabilan Lokal (Routh-Hurwitz & Nilai Eigen)
    stab_e0 = analyze_disease_free_stability(p_df)
    stab_es = analyze_endemic_stability(p_en)
    assert stab_e0.routh_hurwitz_2 is not None and stab_es.routh_hurwitz_3 is not None

    checks.extend(
        [
            _make_check("Kestabilan", "RH orde 2 E_0: a1", stab_e0.routh_hurwitz_2.a1, 1.5998, 1e-4),
            _make_check("Kestabilan", "RH orde 2 E_0: a2", stab_e0.routh_hurwitz_2.a2, 0.2861, 1e-4),
            _make_check("Kestabilan", "E_0: lambda_4", float(np.real(stab_e0.eigenvalues[3])), -1.3946, 1e-4),
            _make_check("Kestabilan", "E_0: lambda_5", float(np.real(stab_e0.eigenvalues[4])), -0.2052, 1e-4),
            _make_check("Kestabilan", "RH orde 3 E^*: a1", stab_es.routh_hurwitz_3.a1, 3.1941, 1e-4),
            _make_check("Kestabilan", "RH orde 3 E^*: a2", stab_es.routh_hurwitz_3.a2, 3.1162, 1e-4),
            _make_check("Kestabilan", "RH orde 3 E^*: a3", stab_es.routh_hurwitz_3.a3, 1.0528, 1e-4),
            _make_check("Kestabilan", "RH orde 3 E^*: a1*a2 - a3", stab_es.routh_hurwitz_3.hurwitz_margin, 8.9007, 5e-4),
            _make_check("Kestabilan", "E^*: lambda_3", float(np.real(stab_es.eigenvalues[2])), -1.7690, 1e-4),
            _make_check("Kestabilan", "E^*: Re(lambda_4)", float(np.real(stab_es.eigenvalues[3])), -0.7126, 1e-4),
            _make_check("Kestabilan", "E^*: Im(lambda_4)", float(np.imag(stab_es.eigenvalues[3])), 0.2956, 1e-4),
        ]
    )

    # 4. Indeks Sensitivitas (Tabel 5)
    sens = compute_sensitivity_analysis(p_df)
    expected_sens = {
        "u1": -0.9677,
        "u2": -4.5,
        "u3": -0.4369,
        "b": 1.0,
        "mu_v": -0.0323,
        "mu_h": -0.00004,
        "beta_h": 0.5,
        "beta_v": 0.5,
        "A_v": 0.5,
        "A_h": 0.0,
        "c": -0.4369,
        "gamma_h": -0.0630,
        "theta_h": 0.0,
    }
    for sym, ref_val in expected_sens.items():
        tol = 1e-5 if sym == "mu_h" else 1e-4
        checks.append(
            _make_check("Sensitivitas", f"Y_{sym}^R0", sens.by_symbol(sym).analytical_index, ref_val, tol)
        )

    # 5. Simulasi Numerik Bebas Penyakit (Av=25.000)
    sim_df = run_scenario(DISEASE_FREE_SCENARIO)
    rh_df_ext = sim_df.extrema("R_h")
    iv_df_ext = sim_df.extrema("I_v")
    checks.extend(
        [
            _make_check("Simulasi E_0", "S_h(t=2)", sim_df.value_at("S_h", 2.0), 2_048.47, 0.05),
            _make_check("Simulasi E_0", "S_h(t=5)", sim_df.value_at("S_h", 5.0), 2_166.67, 0.05),
            _make_check("Simulasi E_0", "S_h(t=10)", sim_df.value_at("S_h", 10.0), 2_238.08, 0.05),
            _make_check("Simulasi E_0", "I_h(t=2)", sim_df.value_at("I_h", 2.0), 128.54, 0.05),
            _make_check("Simulasi E_0", "I_h(t=5)", sim_df.value_at("I_h", 5.0), 56.65, 0.05),
            _make_check("Simulasi E_0", "I_h(t=10)", sim_df.value_at("I_h", 10.0), 19.29, 0.05),
            _make_check("Simulasi E_0", "R_h puncak", rh_df_ext.val_max, 100.01, 0.05),
            _make_check("Simulasi E_0", "R_h(t=10)", sim_df.value_at("R_h", 10.0), 16.63, 0.05),
            _make_check("Simulasi E_0", "S_v(t=10)", sim_df.value_at("S_v", 10.0), 24_099.64, 0.5),
            _make_check("Simulasi E_0", "I_v puncak", iv_df_ext.val_max, 394.80, 0.1),
            _make_check("Simulasi E_0", "I_v(t=10)", sim_df.value_at("I_v", 10.0), 93.13, 0.05),
        ]
    )

    # 6. Simulasi Numerik Endemik (Av=150.000)
    sim_en = run_scenario(ENDEMIC_SCENARIO)
    sh_en_ext = sim_en.extrema("S_h")
    ih_en_ext = sim_en.extrema("I_h")
    sv_en_ext = sim_en.extrema("S_v")
    checks.extend(
        [
            _make_check("Simulasi E^*", "S_h puncak awal", sh_en_ext.val_max, 1_952.97, 0.05),
            _make_check("Simulasi E^*", "S_h(t=5)", sim_en.value_at("S_h", 5.0), 1_385.20, 0.05),
            _make_check("Simulasi E^*", "S_h(t=10)", sim_en.value_at("S_h", 10.0), 864.82, 0.05),
            _make_check("Simulasi E^*", "I_h minimum awal", ih_en_ext.val_min, 222.54, 0.05),
            _make_check("Simulasi E^*", "I_h(t=5)", sim_en.value_at("I_h", 5.0), 592.42, 0.05),
            _make_check("Simulasi E^*", "I_h(t=10)", sim_en.value_at("I_h", 10.0), 863.21, 0.05),
            _make_check("Simulasi E^*", "R_h(t=10)", sim_en.value_at("R_h", 10.0), 545.97, 0.05),
            _make_check("Simulasi E^*", "S_v puncak", sv_en_ext.val_max, 135_350.79, 1.0),
            _make_check("Simulasi E^*", "S_v(t=10)", sim_en.value_at("S_v", 10.0), 127_826.30, 1.0),
            _make_check("Simulasi E^*", "I_v(t=10)", sim_en.value_at("I_v", 10.0), 17_330.28, 0.5),
        ]
    )

    # 7. Validasi Variasi Parameter Sensitif (Subbab 4.7)
    sweep_cases = [
        ("Sweep u_2 (Av=25k)", "I_h(10) u2=0,99", p_df.with_updates(u2=0.99), 1.72),
        ("Sweep u_2 (Av=25k)", "I_h(10) u2=0,75", p_df.with_updates(u2=0.75), 186.28),
        ("Sweep u_2 (Av=25k)", "I_h(10) u2=0,60", p_df.with_updates(u2=0.60), 549.40),
        ("Sweep u_2 (Av=25k)", "I_h(10) u2=0,45", p_df.with_updates(u2=0.45), 811.58),
        ("Sweep u_2 (Av=150k)", "I_h(10) u2=0,99", p_en.with_updates(u2=0.99), 7.74),
        ("Sweep u_2 (Av=150k)", "I_h(10) u2=0,75", p_en.with_updates(u2=0.75), 1_164.28),
        ("Sweep u_2 (Av=150k)", "I_h(10) u2=0,60", p_en.with_updates(u2=0.60), 1_242.78),
        ("Sweep u_2 (Av=150k)", "I_h(10) u2=0,45", p_en.with_updates(u2=0.45), 1_279.01),
        ("Sweep A_v (u2=0,90)", "I_h(10) Av=10.000", p_df.with_updates(A_v=10_000.0), 4.63),
        ("Sweep A_v (u2=0,90)", "I_h(10) Av=50.000", p_df.with_updates(A_v=50_000.0), 100.93),
        ("Sweep A_v (u2=0,90)", "I_h(10) Av=80.000", p_df.with_updates(A_v=80_000.0), 344.52),
    ]
    for category, label, param_set, ref in sweep_cases:
        sim = run_simulation(param_set, TANGERANG_INITIAL_CONDITIONS)
        checks.append(_make_check(category, label, sim.value_at("I_h", 10.0), ref, 0.05))

    return VerificationSummary(checks=tuple(checks))
