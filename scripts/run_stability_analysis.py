"""Entry point khusus: Analisis titik kesetimbangan, R_0 (NGM), dan kestabilan lokal.

Jalankan dari direktori proyek:
    python scripts/run_stability_analysis.py
"""

from __future__ import annotations

import numpy as np

from _paths import FIGURES_DIR, ensure_src_on_path

ensure_src_on_path()

from sirs_si_dengue.analysis import (
    analyze_disease_free_stability,
    analyze_endemic_stability,
    compute_critical_mosquito_recruitment,
    compute_critical_vaccination_rate,
    compute_next_generation_matrix,
    numerical_jacobian_finite_diff,
)
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO
from sirs_si_dengue.visualization import (
    plot_comparison_table,
    plot_numeric_jacobians,
    plot_stability_table,
    plot_symbolic_jacobian,
)


def _format_complex(z: complex) -> str:
    re, im = float(np.real(z)), float(np.imag(z))
    if abs(im) < 1e-10:
        return f"{re: .8f}" if abs(re) < 1e-3 else f"{re: .4f}"
    sign = "+" if im >= 0 else "-"
    return f"{re: .4f} {sign} {abs(im):.4f}i"


def main(save_figures: bool = True) -> dict[str, object]:
    """Menjalankan seluruh analisis kesetimbangan, NGM, dan kestabilan lokal."""
    p_df = DISEASE_FREE_SCENARIO.params
    p_en = ENDEMIC_SCENARIO.params

    ngm_df = compute_next_generation_matrix(p_df)
    ngm_en = compute_next_generation_matrix(p_en)
    stab_e0 = analyze_disease_free_stability(p_df)
    stab_es = analyze_endemic_stability(p_en)

    # Cross-check Jacobian analitik vs beda hingga numerik
    assert stab_e0.equilibrium.state is not None and stab_es.equilibrium.state is not None
    jac_err_e0 = float(np.max(np.abs(stab_e0.jacobian - numerical_jacobian_finite_diff(stab_e0.equilibrium.state, p_df))))
    jac_err_es = float(np.max(np.abs(stab_es.jacobian - numerical_jacobian_finite_diff(stab_es.equilibrium.state, p_en))))

    print("=" * 78)
    print("ANALISIS TITIK KESETIMBANGAN, R_0 (NGM), DAN KESTABILAN LOKAL MODEL SIRS-SI")
    print("=" * 78)

    print("\n[1] Bilangan Reproduksi Dasar (Next Generation Matrix)")
    print(f"    Bebas Penyakit (A_v = 25.000) : R_0^2 = {ngm_df.R0_squared:.4f} -> R_0 = {ngm_df.R0:.4f} [{ngm_df.regime}]")
    print(f"    Endemik        (A_v = 150.000): R_0^2 = {ngm_en.R0_squared:.4f} -> R_0 = {ngm_en.R0:.4f} [{ngm_en.regime}]")
    print(f"    Ambang kritis A_v^* (R_0 = 1, u_2 = 0,90) : {compute_critical_mosquito_recruitment(p_df):,.2f} ekor/hari")
    print(f"    Ambang kritis u_2^* (R_0 = 1, A_v = 25k)  : {compute_critical_vaccination_rate(p_df):.4f}")
    print(f"    Ambang kritis u_2^* (R_0 = 1, A_v = 150k) : {compute_critical_vaccination_rate(p_en):.4f}")

    print("\n[2] Titik Kesetimbangan & Verifikasi Residu ||f(E)||_inf")
    e0_s = stab_e0.equilibrium.state
    es_s = stab_es.equilibrium.state
    print(
        f"    E_0 (A_v = 25.000)  = ({e0_s[0]:.2f}, {e0_s[1]:.2f}, {e0_s[2]:.2f}, {e0_s[3]:.2f}, {e0_s[4]:.2f})"
        f" | galat = {stab_e0.equilibrium.max_abs_residual:.2e}"
    )
    print(
        f"    E^* (A_v = 150.000) = ({es_s[0]:.2f}, {es_s[1]:.2f}, {es_s[2]:.2f}, {es_s[3]:.2f}, {es_s[4]:.2f})"
        f" | galat = {stab_es.equilibrium.max_abs_residual:.2e}"
    )

    print("\n[3] Kestabilan Lokal, Nilai Eigen, & Kriteria Routh-Hurwitz")
    assert stab_e0.routh_hurwitz_2 is not None and stab_es.routh_hurwitz_3 is not None
    print(f"    --- E_0 (A_v = 25.000): {stab_e0.classification} ---")
    print(
        f"    Routh-Hurwitz orde 2: a1 = {stab_e0.routh_hurwitz_2.a1:.4f} > 0, "
        f"a2 = {stab_e0.routh_hurwitz_2.a2:.4f} > 0 (terpenuhi: {stab_e0.routh_hurwitz_2.satisfied})"
    )
    for idx, lam in enumerate(stab_e0.eigenvalues, start=1):
        print(f"      lambda_{idx} = {_format_complex(lam)}")

    print(f"\n    --- E^* (A_v = 150.000): {stab_es.classification} ---")
    rh3 = stab_es.routh_hurwitz_3
    print(
        f"    Routh-Hurwitz orde 3: a1 = {rh3.a1:.4f}, a2 = {rh3.a2:.4f}, a3 = {rh3.a3:.4f}, "
        f"a1*a2 - a3 = {rh3.hurwitz_margin:.4f} (terpenuhi: {rh3.satisfied})"
    )
    for idx, lam in enumerate(stab_es.eigenvalues, start=1):
        print(f"      lambda_{idx} = {_format_complex(lam)}")

    print(f"\n    Verifikasi silang Jacobian (analitik vs beda hingga): max err E_0={jac_err_e0:.2e}, E^*={jac_err_es:.2e}")

    saved_paths: list[str] = []
    if save_figures:
        out_dir = FIGURES_DIR / "03_tabel_dan_jacobian"
        files = [
            (plot_symbolic_jacobian, out_dir / "matriks_jacobian_simbolik.png"),
            (lambda output_path: plot_numeric_jacobians(stab_e0, stab_es, output_path), out_dir / "matriks_jacobian_numerik_150rb.png"),
            (lambda output_path: plot_stability_table(stab_e0, stab_es, output_path), out_dir / "tabel_kestabilan_lokal_150rb.png"),
            (plot_comparison_table, out_dir / "tabel_perbandingan_penelitian_150rb.png"),
        ]
        for fn, path in files:
            fn(output_path=path)
            saved_paths.append(str(path))
        print(f"\n    Gambar tabel & matriks Jacobian tersimpan di: {out_dir}")

    return {
        "ngm_disease_free": ngm_df,
        "ngm_endemic": ngm_en,
        "stability_e0": stab_e0,
        "stability_estar": stab_es,
        "saved_paths": saved_paths,
    }


if __name__ == "__main__":
    main(save_figures=True)
