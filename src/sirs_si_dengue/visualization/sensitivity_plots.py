"""Visualisasi analisis sensitivitas R_0 (diagram tornado) dan simulasi variasi parameter.

Menghasilkan grafik yang selaras dengan Gambar 12, 13, 14, dan 15 laporan penelitian
serta aset pada ``01_Grafik_Utama_Av150rb`` dan ``02_Grafik_Sensitivitas_Gaya_Asli``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from sirs_si_dengue.analysis.sensitivity import SensitivityReport
from sirs_si_dengue.simulation.numerical_solver import SweepCurve
from sirs_si_dengue.visualization.style import (
    COLORS,
    SWEEP_FIVE_COLORS_AV,
    SWEEP_FIVE_COLORS_U2,
    SWEEP_THREE_COLORS_U2,
    apply_publication_style,
    format_id_float,
    format_id_float_tex,
    format_id_int,
    id_thousands_formatter,
    save_figure,
)


def plot_sensitivity_tornado(
    report: SensitivityReport,
    output_path: Path | None = None,
    include_title: bool = True,
) -> Figure:
    """Membuat diagram batang tornado peringkat indeks sensitivitas terhadap ``R_0`` (Gambar 12)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.set_facecolor("#F7F9FE")

    # Gabungkan A_h dan theta_h pada satu baris netral persis seperti Gambar 12 laporan
    ranked = report.ranked_by_magnitude()
    non_neutral = [e for e in ranked if e.symbol not in {"A_h", "theta_h"}]

    labels = [f"{entry.latex_symbol} ({entry.short_label})" for entry in non_neutral]
    values = [entry.analytical_index for entry in non_neutral]
    labels.append(r"$A_h, \theta_h$ (Netral di $R_0$)")
    values.append(0.0)

    # Balik urutan agar parameter paling sensitif berada di posisi paling atas
    labels = labels[::-1]
    values = values[::-1]
    y_pos = list(range(len(labels)))
    bar_colors = [
        COLORS["tornado_pos"] if v > 0 else COLORS["tornado_neg"]
        for v in values
    ]

    ax.barh(y_pos, values, height=0.68, color=bar_colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=COLORS["navy_title"], linewidth=1.4, zorder=4)

    for y_idx, val in zip(y_pos, values):
        if abs(val) < 1e-12:
            ax.text(
                0.08,
                y_idx,
                "0,0000*",
                va="center",
                ha="left",
                fontsize=9.8,
                fontweight="bold",
                color="#4A5568",
            )
        elif val < 0:
            decimals = 5 if abs(val) < 1e-3 else 4
            txt = format_id_float(val, decimals)
            ax.text(
                val - 0.08,
                y_idx,
                txt,
                va="center",
                ha="right",
                fontsize=9.8,
                fontweight="bold",
                color=COLORS["tornado_neg"],
            )
        else:
            txt = "+" + format_id_float(val, 4)
            ax.text(
                val + 0.08,
                y_idx,
                txt,
                va="center",
                ha="left",
                fontsize=9.8,
                fontweight="bold",
                color=COLORS["tornado_pos"],
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold", color="#1A202C")
    ax.set_xlim(-5.35, 1.75)
    ax.set_xlabel(
        r"Indeks Sensitivitas Ternormalisasi ($Y_p^{R_0}$)",
        fontsize=11.5,
        fontweight="bold",
        color=COLORS["navy_title"],
        labelpad=8,
    )
    if include_title:
        ax.set_title(
            r"Peringkat Sensitivitas Parameter terhadap $R_0$",
            fontsize=13.5,
            fontweight="bold",
            color=COLORS["navy_title"],
            pad=12,
        )

    ax.xaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=COLORS["tornado_neg"], label=r"Negatif (menekan $R_0$)"),
        Patch(facecolor=COLORS["tornado_pos"], label=r"Positif (menaikkan $R_0$)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_u2_sweep(
    curves: list[SweepCurve],
    A_v: float,
    output_path: Path | None = None,
    report_style: bool = True,
) -> Figure:
    """Memplot pengaruh variasi kontrol vaksinasi ``u_2`` terhadap ``I_h(t)`` (Gambar 13 & 14).

    Parameters
    ----------
    report_style : bool
        Jika ``True``, menghasilkan gaya laporan bersih tanpa judul atas (``gaya_asli``).
        Jika ``False``, menyertakan judul atas dan bingkai penuh seperti folder ``01_Grafik_Utama``.
    """
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))

    palette = SWEEP_FIVE_COLORS_U2 if len(curves) == 5 else SWEEP_THREE_COLORS_U2
    for idx, curve in enumerate(curves):
        color = palette[idx % len(palette)]
        if not report_style and len(curves) == 3:
            pct = int(round((curve.parameter_value - 0.90) / 0.90 * 100))
            val_str = format_id_float_tex(curve.parameter_value, 2)
            label = (
                rf"$u_2 = {val_str}$ (Acuan)"
                if pct == 0
                else rf"$u_2 = {val_str}$ ({pct:+d}%)"
            )
        else:
            label = curve.label

        ax.plot(curve.simulation.t, curve.simulation.I_h, color=color, linewidth=2.5, label=label)

    t_start = curves[0].simulation.t[0]
    t_end = curves[0].simulation.t[-1]
    y_max = max(float(c.simulation.I_h.max()) for c in curves)

    ax.set_xlim(t_start, t_end)
    ax.set_ylim(0, max(y_max * 1.07, 850 if A_v <= 50_000 else 1_450))
    ax.yaxis.set_major_formatter(id_thousands_formatter())

    if report_style:
        ax.set_xlabel(r"Waktu ($t$)")
        ax.set_ylabel(r"Populasi Manusia Terinfeksi ($I_h$)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.minorticks_on()
        ax.grid(True, which="major", linestyle="--", alpha=0.55)
        ax.grid(True, which="minor", linestyle=":", alpha=0.25)
        legend_loc = "upper left" if A_v <= 50_000 else "lower right"
        ax.legend(loc=legend_loc, frameon=True, framealpha=0.95)
    else:
        av_str = format_id_int(A_v)
        ax.set_title(
            rf"Pengaruh Variasi Kontrol Vaksinasi ($u_2$) Terhadap Populasi Manusia Terinfeksi ($A_v = {av_str}$)",
            pad=10,
        )
        ax.set_xlabel(r"Waktu ($t$, hari)")
        ax.set_ylabel(r"Populasi Manusia Terinfeksi ($I_h$, jiwa)")
        ax.grid(True, linestyle="--", alpha=0.55)
        if A_v > 50_000:
            ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.34), frameon=True, framealpha=0.95)
        else:
            ax.legend(loc="center right", frameon=True, framealpha=0.95)

    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_Av_sweep(
    curves: list[SweepCurve],
    u2_value: float = 0.90,
    output_path: Path | None = None,
    report_style: bool = True,
) -> Figure:
    """Memplot pengaruh variasi laju rekrutmen nyamuk ``A_v`` terhadap ``I_h(t)`` (Gambar 15)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))

    for idx, curve in enumerate(curves):
        color = SWEEP_FIVE_COLORS_AV[idx % len(SWEEP_FIVE_COLORS_AV)]
        ax.plot(
            curve.simulation.t,
            curve.simulation.I_h,
            color=color,
            linewidth=2.5,
            label=curve.label,
        )

    t_start = curves[0].simulation.t[0]
    t_end = curves[0].simulation.t[-1]
    y_max = max(float(c.simulation.I_h.max()) for c in curves)

    ax.set_xlim(t_start, t_end)
    ax.set_ylim(0, y_max * 1.09)
    ax.yaxis.set_major_formatter(id_thousands_formatter())

    if report_style:
        ax.set_xlabel(r"Waktu ($t$)")
        ax.set_ylabel(r"Populasi Manusia Terinfeksi ($I_h$)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.minorticks_on()
        ax.grid(True, which="major", linestyle="--", alpha=0.55)
        ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    else:
        u2_str = format_id_float_tex(u2_value, 2)
        ax.set_title(
            rf"Pengaruh Variasi Laju Rekrutmen Nyamuk ($A_v$) Terhadap Populasi Manusia Terinfeksi ($u_2 = {u2_str}$)",
            pad=10,
        )
        ax.set_xlabel(r"Waktu ($t$, hari)")
        ax.set_ylabel(r"Populasi Manusia Terinfeksi ($I_h$, jiwa)")
        ax.grid(True, linestyle="--", alpha=0.55)

    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    fig.tight_layout()

    if output_path is not None:
        save_figure(fig, output_path)
    return fig
