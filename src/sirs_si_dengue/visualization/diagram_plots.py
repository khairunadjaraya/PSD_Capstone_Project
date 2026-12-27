"""Visualisasi diagram alir kompartemen model SIRS-SI penularan virus dengue.

Menghasilkan diagram yang selaras dengan Gambar 1 laporan penelitian (termasuk koreksi
label panah balik hilangnya kekebalan menjadi ``theta_h R_h``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from sirs_si_dengue.visualization.style import apply_publication_style, save_figure


def _draw_compartment_box(ax: plt.Axes, x: float, y: float, w: float, h: float, label: str) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="square,pad=0.0",
        linewidth=1.7,
        edgecolor="black",
        facecolor="white",
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=22, zorder=4)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], ls: str = "-") -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": "black", "linestyle": ls},
        zorder=2,
    )


def plot_compartment_diagram(output_path: Path | None = None) -> Figure:
    """Menggambar diagram kompartemen SIRS-SI untuk populasi manusia dan nyamuk."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 5.8)
    ax.axis("off")

    bw, bh = 1.5, 0.85
    # Kompartemen manusia (baris atas)
    _draw_compartment_box(ax, 1.2, 3.45, bw, bh, r"$S_h$")
    _draw_compartment_box(ax, 4.2, 3.45, bw, bh, r"$I_h$")
    _draw_compartment_box(ax, 7.2, 3.45, bw, bh, r"$R_h$")

    # Kompartemen nyamuk (baris bawah)
    _draw_compartment_box(ax, 1.2, 1.10, bw, bh, r"$S_v$")
    _draw_compartment_box(ax, 4.2, 1.10, bw, bh, r"$I_v$")

    # Panah rekrutmen & transisi manusia
    _arrow(ax, (0.2, 3.875), (1.2, 3.875))
    ax.text(0.65, 4.08, r"$A_h$", ha="center", va="bottom", fontsize=13)

    _arrow(ax, (2.7, 3.875), (4.2, 3.875))
    ax.text(3.45, 4.02, r"$(1 - u_2)\frac{b\beta_h S_h I_v}{N_h}$", ha="center", va="bottom", fontsize=11.5)

    _arrow(ax, (5.7, 3.875), (7.2, 3.875))
    ax.text(6.45, 4.05, r"$(\gamma_h + cu_3)I_h$", ha="center", va="bottom", fontsize=12)

    _arrow(ax, (8.7, 3.875), (9.95, 3.875))
    ax.text(9.25, 4.05, r"$\mu_h R_h$", ha="center", va="bottom", fontsize=12.5)

    # Kematian alami S_h dan I_h
    _arrow(ax, (2.7, 3.66), (3.4, 3.66))
    ax.text(3.05, 3.50, r"$\mu_h S_h$", ha="center", va="top", fontsize=12)

    _arrow(ax, (5.7, 3.66), (6.4, 3.66))
    ax.text(6.05, 3.50, r"$\mu_h I_h$", ha="center", va="top", fontsize=12)

    # Jalur hilangnya kekebalan R_h -> S_h (dengan label lengkap theta_h R_h)
    ax.plot([7.95, 7.95, 1.95], [4.30, 5.20, 5.20], color="black", linewidth=1.6, zorder=2)
    _arrow(ax, (1.95, 5.20), (1.95, 4.30))
    ax.text(4.95, 5.38, r"$\theta_h R_h$", ha="center", va="bottom", fontsize=13)

    # Panah rekrutmen, transisi, & kematian nyamuk
    _arrow(ax, (0.2, 1.525), (1.2, 1.525))
    ax.text(0.65, 1.72, r"$A_v$", ha="center", va="bottom", fontsize=13)

    _arrow(ax, (2.7, 1.525), (4.2, 1.525))
    ax.text(3.45, 1.66, r"$\frac{b\beta_v S_v I_h}{N_h}$", ha="center", va="bottom", fontsize=12)

    _arrow(ax, (5.7, 1.525), (7.25, 1.525))
    ax.text(6.42, 1.72, r"$(\mu_v + u_1)I_v$", ha="center", va="bottom", fontsize=12)

    _arrow(ax, (1.95, 1.10), (1.95, 0.20))
    ax.text(1.80, 0.55, r"$(\mu_v + u_1)S_v$", ha="right", va="center", fontsize=12)

    # Garis putus-putus interaksi penularan silang (cross-infection)
    ax.plot([4.95, 4.95], [3.45, 2.85], color="black", linestyle="--", linewidth=1.4, zorder=1)
    _arrow(ax, (4.95, 2.85), (1.95, 1.95), ls="--")

    ax.plot([4.95, 1.95], [1.95, 2.85], color="black", linestyle="--", linewidth=1.4, zorder=1)
    _arrow(ax, (1.95, 2.85), (1.95, 3.45), ls="--")

    fig.tight_layout()
    if output_path is not None:
        save_figure(fig, output_path)
    return fig
