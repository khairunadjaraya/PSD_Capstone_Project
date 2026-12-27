"""Entry point khusus: Simulasi numerik RK45 dinamika populasi manusia dan nyamuk.

Jalankan dari direktori proyek:
    python scripts/run_simulation.py
"""

from __future__ import annotations

from _paths import FIGURES_DIR, ensure_src_on_path

ensure_src_on_path()

from sirs_si_dengue.analysis import (
    compute_disease_free_equilibrium,
    compute_endemic_equilibrium,
)
from sirs_si_dengue.config import DISEASE_FREE_SCENARIO, ENDEMIC_SCENARIO
from sirs_si_dengue.simulation import SimulationResult, run_scenario
from sirs_si_dengue.visualization import (
    plot_compartment_diagram,
    plot_human_dynamics,
    plot_mosquito_dynamics_single_panel,
    plot_mosquito_dynamics_two_panel,
)


def _print_checkpoints(title: str, sim: SimulationResult) -> None:
    print(f"\n--- {title} (R_0 = {sim.R0:.4f}, galat kekekalan N_h = {sim.max_human_conservation_error:.2e}) ---")
    print(f"{'t (hari)':>10} | {'S_h':>10} | {'I_h':>10} | {'R_h':>10} | {'S_v':>12} | {'I_v':>10}")
    print("-" * 74)
    for t_val in (0.0, 2.0, 5.0, 10.0):
        snap = sim.snapshot_at(t_val)
        print(
            f"{t_val:10.1f} | {snap['S_h']:10.2f} | {snap['I_h']:10.2f} | "
            f"{snap['R_h']:10.2f} | {snap['S_v']:12.2f} | {snap['I_v']:10.2f}"
        )

    for comp in ("S_h", "I_h", "R_h", "S_v", "I_v"):
        ext = sim.extrema(comp)
        print(
            f"  Ekstrema {comp:3s}: maks = {ext.val_max:10.2f} (t={ext.t_max:4.2f}) | "
            f"min = {ext.val_min:10.2f} (t={ext.t_min:4.2f})"
        )


def main(save_figures: bool = True) -> dict[str, object]:
    """Menjalankan simulasi skenario bebas penyakit & endemik serta menyimpan grafiknya."""
    sim_df = run_scenario(DISEASE_FREE_SCENARIO)
    sim_en = run_scenario(ENDEMIC_SCENARIO)

    eq_df = compute_disease_free_equilibrium(DISEASE_FREE_SCENARIO.params)
    eq_en = compute_endemic_equilibrium(ENDEMIC_SCENARIO.params)

    print("=" * 78)
    print("SIMULASI NUMERIK MODEL SIRS-SI KOTA TANGERANG (RK45, t = 0..10 hari)")
    print("=" * 78)
    _print_checkpoints("Skenario Bebas Penyakit (A_v = 25.000)", sim_df)
    _print_checkpoints("Skenario Endemik (A_v = 150.000)", sim_en)

    saved_paths: list[str] = []
    if save_figures:
        out_dir = FIGURES_DIR / "01_grafik_utama"
        targets = [
            plot_compartment_diagram(output_path=out_dir / "gambar1_kompartemen.png"),
            plot_human_dynamics(
                sim_df,
                "Kondisi Bebas Penyakit",
                equilibrium=eq_df,
                output_path=out_dir / "gambar3_manusia_bebas_penyakit.png",
            ),
            plot_mosquito_dynamics_two_panel(
                sim_df,
                "Kondisi Bebas Penyakit",
                equilibrium=eq_df,
                output_path=out_dir / "gambar4_nyamuk_bebas_penyakit.png",
            ),
            plot_mosquito_dynamics_single_panel(
                sim_df,
                "Kondisi Bebas Penyakit",
                equilibrium=eq_df,
                output_path=out_dir / "gambar4_nyamuk_bebas_penyakit_1panel.png",
            ),
            plot_human_dynamics(
                sim_en,
                "Kondisi Endemik",
                equilibrium=eq_en,
                output_path=out_dir / "gambar6_manusia_endemik.png",
            ),
            plot_mosquito_dynamics_two_panel(
                sim_en,
                "Kondisi Endemik",
                equilibrium=eq_en,
                output_path=out_dir / "gambar7_nyamuk_endemik.png",
            ),
            plot_mosquito_dynamics_single_panel(
                sim_en,
                "Kondisi Endemik",
                equilibrium=eq_en,
                output_path=out_dir / "gambar7_nyamuk_endemik_1panel_150rb.png",
            ),
        ]
        _ = targets
        saved_paths = [str(p) for p in sorted(out_dir.glob("*.png"))]
        print(f"\nGrafik simulasi populasi tersimpan di: {out_dir}")

    return {
        "sim_disease_free": sim_df,
        "sim_endemic": sim_en,
        "saved_paths": saved_paths,
    }


if __name__ == "__main__":
    main(save_figures=True)
