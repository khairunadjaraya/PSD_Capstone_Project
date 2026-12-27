"""Visualisasi dinamika populasi manusia (S_h, I_h, R_h) dan nyamuk (S_v, I_v).

Menghasilkan grafik yang selaras dengan Gambar 7, 8, 10, dan 11 pada laporan penelitian
serta aset pada ``GRAFIK_CAPSTONE_PSD/01_Grafik_Utama_Av150rb``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from sirs_si_dengue.analysis.equilibrium import EquilibriumResult
from sirs_si_dengue.simulation.numerical_solver import SimulationResult
from sirs_si_dengue.visualization.style import (
    COLORS,
    apply_publication_style,
    format_id_float_tex,
    format_id_int,
    id_thousands_formatter,
    save_figure,
)


def plot_human_dynamics(
    sim: SimulationResult,
    scenario_label: str,
    equilibrium: EquilibriumResult | None = None,
    output_path: Path | None = None,
) -> Figure:
    """Memplot dinamika populasi manusia ``(S_h, I_h, R_h)`` beserta garis konstan ``N_h``."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    show_eq = equilibrium is not None and equilibrium.exists and equilibrium.symbol == "E^*" and equilibrium.state is not None
    if show_eq and equilibrium is not None and equilibrium.state is not None:
        s_eq, i_eq, r_eq = equilibrium.state[0], equilibrium.state[1], equilibrium.state[2]
        label_sh = rf"$S_h$ (Manusia Rentan; $S_h^* = {format_id_float_tex(s_eq, 2)}$)"
        label_ih = rf"$I_h$ (Manusia Terinfeksi; $I_h^* = {format_id_float_tex(i_eq, 2)}$)"
        label_rh = rf"$R_h$ (Manusia Sembuh; $R_h^* = {format_id_float_tex(r_eq, 2)}$)"
        legend_loc = "upper right"
    else:
        label_sh = r"$S_h$ (Manusia Rentan)"
        label_ih = r"$I_h$ (Manusia Terinfeksi)"
        label_rh = r"$R_h$ (Manusia Sembuh)"
        legend_loc = "center right"

    ax.plot(sim.t, sim.S_h, color=COLORS["S_h"], linewidth=2.6, label=label_sh)
    ax.plot(sim.t, sim.I_h, color=COLORS["I_h"], linewidth=2.6, label=label_ih)
    ax.plot(sim.t, sim.R_h, color=COLORS["R_h"], linewidth=2.6, label=label_rh)
    ax.axhline(
        sim.params.N_h,
        color=COLORS["N_h"],
        linestyle=":",
        linewidth=1.5,
        label=rf"Total Populasi $N_h = {format_id_int(sim.params.N_h)}$",
    )

    av_str = format_id_int(sim.params.A_v)
    ax.set_title(
        rf"Dinamika Populasi Manusia ($S_h, I_h, R_h$) - {scenario_label} ($A_v = {av_str}$)",
        pad=10,
    )
    ax.set_xlabel(r"Waktu ($t$, hari)")
    ax.set_ylabel("Jumlah Populasi Manusia (jiwa)")
    ax.set_xlim(sim.t[0], sim.t[-1])
    ax.set_ylim(-50, 2_450)
    ax.yaxis.set_major_formatter(id_thousands_formatter())
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc=legend_loc, frameon=True, framealpha=0.95)
    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_mosquito_dynamics_two_panel(
    sim: SimulationResult,
    scenario_label: str,
    equilibrium: EquilibriumResult | None = None,
    output_path: Path | None = None,
) -> Figure:
    """Memplot dinamika populasi nyamuk ``S_v`` dan ``I_v`` dalam 2 panel berdampingan."""
    apply_publication_style()
    fig, (ax_sv, ax_iv) = plt.subplots(1, 2, figsize=(12.0, 4.9))

    is_endemic = equilibrium is not None and equilibrium.exists and equilibrium.symbol == "E^*" and equilibrium.state is not None
    if is_endemic and equilibrium is not None and equilibrium.state is not None:
        sv_eq, iv_eq = equilibrium.state[3], equilibrium.state[4]
        label_sv = rf"$S_v$ (Nyamuk Rentan; $S_v^* = {format_id_float_tex(sv_eq, 2)}$)"
        label_iv = rf"$I_v$ (Nyamuk Terinfeksi; $I_v^* = {format_id_float_tex(iv_eq, 2)}$)"
        iv_legend_loc = "lower right"
    else:
        sv_eq = equilibrium.state[3] if (equilibrium is not None and equilibrium.state is not None) else sim.S_v[-1]
        label_sv = rf"$S_v$ (Nyamuk Rentan; $S_v^0 = {format_id_float_tex(sv_eq, 2)}$)"
        label_iv = r"$I_v$ (Nyamuk Terinfeksi)"
        iv_legend_loc = "upper right"

    # Panel (a): Nyamuk Rentan
    ax_sv.plot(sim.t, sim.S_v, color=COLORS["S_v"], linewidth=2.6, label=label_sv)
    ax_sv.set_title(r"(a) Nyamuk Rentan ($S_v$)", pad=10)
    ax_sv.set_xlabel(r"Waktu ($t$, hari)")
    ax_sv.set_ylabel("Jumlah Populasi (ekor)")
    ax_sv.set_xlim(sim.t[0], sim.t[-1])
    ax_sv.set_ylim(-0.04 * float(sim.S_v.max()), 1.11 * float(sim.S_v.max()))
    ax_sv.yaxis.set_major_formatter(id_thousands_formatter())
    ax_sv.grid(True, linestyle="--", alpha=0.55)
    ax_sv.legend(loc="lower right", frameon=True, framealpha=0.95)

    # Panel (b): Nyamuk Terinfeksi
    ax_iv.plot(sim.t, sim.I_v, color=COLORS["I_v"], linewidth=2.6, label=label_iv)
    ax_iv.set_title(r"(b) Nyamuk Terinfeksi ($I_v$)", pad=10)
    ax_iv.set_xlabel(r"Waktu ($t$, hari)")
    ax_iv.set_ylabel("Jumlah Populasi (ekor)")
    ax_iv.set_xlim(sim.t[0], sim.t[-1])
    iv_max = max(float(sim.I_v.max()), 1.0)
    ax_iv.set_ylim(-0.04 * iv_max, 1.15 * iv_max)
    ax_iv.yaxis.set_major_formatter(id_thousands_formatter())
    ax_iv.grid(True, linestyle="--", alpha=0.55)
    ax_iv.legend(loc=iv_legend_loc, frameon=True, framealpha=0.95)

    av_str = format_id_int(sim.params.A_v)
    fig.suptitle(
        rf"Dinamika Populasi Nyamuk ($S_v, I_v$) - {scenario_label} ($A_v = {av_str}$)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_mosquito_dynamics_single_panel(
    sim: SimulationResult,
    scenario_label: str,
    equilibrium: EquilibriumResult | None = None,
    output_path: Path | None = None,
) -> Figure:
    """Memplot dinamika populasi nyamuk ``S_v`` dan ``I_v`` dalam 1 panel gabungan (opsi PPT)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.0))

    is_endemic = equilibrium is not None and equilibrium.exists and equilibrium.symbol == "E^*" and equilibrium.state is not None
    if is_endemic and equilibrium is not None and equilibrium.state is not None:
        sv_eq, iv_eq = equilibrium.state[3], equilibrium.state[4]
        label_sv = rf"$S_v$ (Nyamuk Rentan; $S_v^* = {format_id_float_tex(sv_eq, 2)}$)"
        label_iv = rf"$I_v$ (Nyamuk Terinfeksi; $I_v^* = {format_id_float_tex(iv_eq, 2)}$)"
    else:
        sv_eq = equilibrium.state[3] if (equilibrium is not None and equilibrium.state is not None) else sim.S_v[-1]
        label_sv = rf"$S_v$ (Nyamuk Rentan; $S_v^0 = {format_id_float_tex(sv_eq, 2)}$)"
        label_iv = r"$I_v$ (Nyamuk Terinfeksi; $I_v^0 = 0$)"

    ax.plot(sim.t, sim.S_v, color=COLORS["S_v"], linewidth=2.6, label=label_sv)
    ax.plot(sim.t, sim.I_v, color=COLORS["I_v"], linewidth=2.6, label=label_iv)

    av_str = format_id_int(sim.params.A_v)
    ax.set_title(
        rf"Dinamika Populasi Nyamuk ($S_v, I_v$) - {scenario_label} ($A_v = {av_str}$)",
        pad=10,
    )
    ax.set_xlabel(r"Waktu ($t$, hari)")
    ax.set_ylabel("Jumlah Populasi Nyamuk (ekor)")
    ax.set_xlim(sim.t[0], sim.t[-1])
    ax.set_ylim(-0.04 * float(sim.S_v.max()), 1.11 * float(sim.S_v.max()))
    ax.yaxis.set_major_formatter(id_thousands_formatter())
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="center right", frameon=True, framealpha=0.95)
    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig
