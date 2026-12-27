"""Entry point khusus: Analisis sensitivitas R_0 dan simulasi variasi parameter (u_2, A_v).

Jalankan dari direktori proyek:
    python scripts/run_sensitivity_analysis.py
"""

from __future__ import annotations

from _paths import FIGURES_DIR, ensure_src_on_path

ensure_src_on_path()

from sirs_si_dengue.analysis import compute_sensitivity_analysis
from sirs_si_dengue.config import (
    AV_SWEEP_VALUES,
    DISEASE_FREE_SCENARIO,
    ENDEMIC_SCENARIO,
    TANGERANG_INITIAL_CONDITIONS,
    U2_SWEEP_FIVE_CURVES,
    U2_SWEEP_THREE_CURVES,
)
from sirs_si_dengue.simulation import run_Av_sweep, run_u2_sweep
from sirs_si_dengue.visualization import (
    plot_Av_sweep,
    plot_sensitivity_tornado,
    plot_u2_sweep,
)


def main(save_figures: bool = True) -> dict[str, object]:
    """Menjalankan perhitungan indeks sensitivitas serta sweep variasi u_2 dan A_v."""
    p_df = DISEASE_FREE_SCENARIO.params
    p_en = ENDEMIC_SCENARIO.params

    report = compute_sensitivity_analysis(p_df)

    print("=" * 78)
    print("ANALISIS SENSITIVITAS TERNORMALISASI MAJU TERHADAP R_0 (SUBBAB 4.6 & 4.7)")
    print("=" * 78)
    print(f"{'Simbol':<10} | {'Keterangan':<40} | {'Analitik':>10} | {'Numerik':>10}")
    print("-" * 78)
    for entry in report.entries:
        print(
            f"{entry.symbol:<10} | {entry.description:<40} | "
            f"{entry.analytical_index:+10.5f} | {entry.numerical_index:+10.5f}"
        )
    print("-" * 78)
    print(f"Galat maks analitik vs numerik: {report.max_analytical_vs_numerical_error:.2e}")

    # Sweep validasi dinamis (5 kurva gaya laporan & 3 kurva ringkas)
    u2_df_5 = run_u2_sweep(p_df, TANGERANG_INITIAL_CONDITIONS, U2_SWEEP_FIVE_CURVES)
    u2_en_5 = run_u2_sweep(p_en, TANGERANG_INITIAL_CONDITIONS, U2_SWEEP_FIVE_CURVES)
    u2_df_3 = run_u2_sweep(p_df, TANGERANG_INITIAL_CONDITIONS, U2_SWEEP_THREE_CURVES)
    u2_en_3 = run_u2_sweep(p_en, TANGERANG_INITIAL_CONDITIONS, U2_SWEEP_THREE_CURVES)
    av_sweep = run_Av_sweep(p_df, TANGERANG_INITIAL_CONDITIONS, AV_SWEEP_VALUES)

    print("\n[Variasi u_2 pada Kondisi Bebas Penyakit (A_v = 25.000)]")
    for c in u2_df_5:
        print(f"  u_2 = {c.parameter_value:.2f} -> R_0 = {c.R0:.4f}, I_h(10) = {c.simulation.value_at('I_h', 10.0):7.2f} jiwa")

    print("\n[Variasi u_2 pada Kondisi Endemik (A_v = 150.000)]")
    for c in u2_en_5:
        ext = c.simulation.extrema("I_h")
        print(
            f"  u_2 = {c.parameter_value:.2f} -> R_0 = {c.R0:.4f}, "
            f"I_h puncak = {ext.val_max:7.2f} (t={ext.t_max:.2f}), "
            f"I_h(10) = {c.simulation.value_at('I_h', 10.0):7.2f} jiwa"
        )

    print("\n[Variasi A_v pada u_2 = 0,90]")
    for c in av_sweep:
        print(f"  A_v = {c.parameter_value:9,.0f} -> R_0 = {c.R0:.4f}, I_h(10) = {c.simulation.value_at('I_h', 10.0):7.2f} jiwa")

    if save_figures:
        main_dir = FIGURES_DIR / "01_grafik_utama"
        gaya_asli_dir = FIGURES_DIR / "02_sensitivitas_gaya_asli"

        plot_sensitivity_tornado(report, output_path=main_dir / "chart_sensitivitas_tornado.png")
        plot_u2_sweep(u2_df_3, A_v=25_000.0, output_path=main_dir / "gambar8_variasi_u2_bebas.png", report_style=False)
        plot_u2_sweep(u2_en_3, A_v=150_000.0, output_path=main_dir / "gambar9_variasi_u2_endemik.png", report_style=False)
        plot_Av_sweep(av_sweep, u2_value=0.90, output_path=main_dir / "gambar10_variasi_Av.png", report_style=False)

        plot_u2_sweep(
            u2_df_5,
            A_v=25_000.0,
            output_path=gaya_asli_dir / "gambar8_variasi_u2_bebas_331_gaya_asli.png",
            report_style=True,
        )
        plot_u2_sweep(
            u2_en_5,
            A_v=150_000.0,
            output_path=gaya_asli_dir / "gambar9_variasi_u2_endemik_331_gaya_asli.png",
            report_style=True,
        )
        plot_Av_sweep(
            av_sweep,
            u2_value=0.90,
            output_path=gaya_asli_dir / "gambar10_variasi_Av_331_gaya_asli.png",
            report_style=True,
        )
        print(f"\nGrafik sensitivitas tersimpan di: {main_dir} dan {gaya_asli_dir}")

    return {
        "sensitivity_report": report,
        "u2_df_5": u2_df_5,
        "u2_en_5": u2_en_5,
        "av_sweep": av_sweep,
    }


if __name__ == "__main__":
    main(save_figures=True)
