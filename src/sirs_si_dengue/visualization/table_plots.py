"""Visualisasi tabel ringkasan dan matriks Jacobian (simbolik serta numerik).

Menghasilkan aset visual yang setara dengan ``GRAFIK_CAPSTONE_PSD/03_Tabel_dan_Jacobian``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from sirs_si_dengue.analysis.stability import StabilityResult
from sirs_si_dengue.visualization.style import (
    COLORS,
    apply_publication_style,
    format_id_float,
    format_id_float_tex,
    save_figure,
)


def _format_matrix_entry(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    if abs(value) < 1e-3:
        return format_id_float(value, 8)
    return format_id_float(value, 4)


def _format_eigenvalue(val: complex) -> str:
    re = float(np.real(val))
    im = float(np.imag(val))
    if abs(im) < 1e-9:
        decimals = 8 if abs(re) < 1e-3 else 4
        return format_id_float_tex(re, decimals)
    sign = "+" if im >= 0 else "-"
    return f"{format_id_float_tex(re, 4)} {sign} {format_id_float_tex(abs(im), 4)}i"


def _draw_matrix_panel(
    ax: plt.Axes,
    entries: list[list[str]],
    title: str,
    fontsize: float = 11.5,
) -> None:
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.4)
    ax.axis("off")

    ax.text(0.15, 5.10, title, fontsize=13, fontweight="bold", color=COLORS["navy_title"], va="center")

    # Tanda kurung siku matriks kiri dan kanan
    bx_l, bx_r = 0.25, 9.75
    by_b, by_t = 0.35, 4.55
    tick = 0.22
    ax.plot([bx_l + tick, bx_l, bx_l, bx_l + tick], [by_t, by_t, by_b, by_b], color="black", lw=2.0)
    ax.plot([bx_r - tick, bx_r, bx_r, bx_r - tick], [by_t, by_t, by_b, by_b], color="black", lw=2.0)

    col_xs = [1.45, 3.35, 5.05, 6.95, 8.65]
    row_ys = [4.05, 3.22, 2.40, 1.58, 0.78]

    for r_idx, row in enumerate(entries):
        for c_idx, cell in enumerate(row):
            ax.text(
                col_xs[c_idx],
                row_ys[r_idx],
                cell,
                ha="center",
                va="center",
                fontsize=fontsize,
                color="#111111",
            )


def plot_symbolic_jacobian(output_path: Path | None = None) -> Figure:
    """Merender gambar matriks Jacobian simbolik ``5 x 5`` model SIRS-SI."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    symbolic_entries = [
        [r"$-\frac{(1-u_2)b\beta_h}{N_h}I_v - \mu_h$", "0", r"$\theta_h$", "0", r"$-\frac{(1-u_2)b\beta_h}{N_h}S_h$"],
        [r"$\frac{(1-u_2)b\beta_h}{N_h}I_v$", r"$-(\gamma_h + cu_3 + \mu_h)$", "0", "0", r"$\frac{(1-u_2)b\beta_h}{N_h}S_h$"],
        ["0", r"$\gamma_h + cu_3$", r"$-(\mu_h + \theta_h)$", "0", "0"],
        ["0", r"$-\frac{b\beta_v}{N_h}S_v$", "0", r"$-\frac{b\beta_v}{N_h}I_h - (\mu_v + u_1)$", "0"],
        ["0", r"$\frac{b\beta_v}{N_h}S_v$", "0", r"$\frac{b\beta_v}{N_h}I_h$", r"$-(\mu_v + u_1)$"],
    ]
    _draw_matrix_panel(
        ax,
        symbolic_entries,
        r"Matriks Jacobian Model SIRS-SI: $J(S_h, I_h, R_h, S_v, I_v)$",
        fontsize=12.0,
    )
    fig.tight_layout()
    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_numeric_jacobians(
    stability_e0: StabilityResult,
    stability_estar: StabilityResult,
    output_path: Path | None = None,
) -> Figure:
    """Merender matriks Jacobian numerik ``J(E_0)`` dan ``J(E^*)`` dalam satu gambar."""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.6))

    def format_grid(J: NDArray[np.float64]) -> list[list[str]]:
        return [[_format_matrix_entry(float(J[r, c])) for c in range(5)] for r in range(5)]

    title_e0 = (
        rf"Matriks Jacobian Numerik pada Titik Bebas Penyakit $J(E_0)$ "
        rf"($A_v = 25.000,\ R_0 = {format_id_float_tex(stability_e0.equilibrium.R0, 4)}$)"
    )
    title_es = (
        rf"Matriks Jacobian Numerik pada Titik Endemik $J(E^*)$ "
        rf"($A_v = 150.000,\ R_0 = {format_id_float_tex(stability_estar.equilibrium.R0, 4)}$)"
    )

    _draw_matrix_panel(ax1, format_grid(stability_e0.jacobian), title_e0, fontsize=11.0)
    _draw_matrix_panel(ax2, format_grid(stability_estar.jacobian), title_es, fontsize=11.0)
    fig.tight_layout()
    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_stability_table(
    stability_e0: StabilityResult,
    stability_estar: StabilityResult,
    output_path: Path | None = None,
) -> Figure:
    """Merender tabel ringkasan hasil analisis kestabilan lokal (setara Tabel 4 laporan)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    ax.text(0.2, 9.45, "Hasil Analisis Kestabilan Lokal", fontsize=17, fontweight="bold", color=COLORS["navy_title"])

    col_x = [0.35, 3.70, 6.65]
    headers = ["Aspek", r"Bebas penyakit ($E_0$)", r"Endemik ($E^*$)"]
    for x, header in zip(col_x, headers):
        ax.text(x, 8.65, header, fontsize=11.5, fontweight="bold", color="#1A202C", va="center")
    ax.axhline(8.30, xmin=0.02, xmax=0.98, color="#CBD5E0", lw=1.2)

    rows = [
        ("Titik kesetimbangan", r"$E_0$", r"$E^*$"),
        (r"Laju rekrutmen nyamuk ($A_v$)", "25.000", "150.000"),
        (
            r"Bilangan reproduksi dasar ($R_0$)",
            format_id_float(stability_e0.equilibrium.R0, 4),
            format_id_float(stability_estar.equilibrium.R0, 4),
        ),
        (r"Kondisi $R_0$", r"$R_0 < 1$", r"$R_0 > 1$"),
    ]

    y = 7.82
    for aspect, val0, vals in rows:
        ax.text(col_x[0], y, aspect, fontsize=10.8, va="center")
        ax.text(col_x[1], y, val0, fontsize=10.8, va="center")
        ax.text(col_x[2], y, vals, fontsize=10.8, va="center")
        ax.axhline(y - 0.36, xmin=0.02, xmax=0.98, color="#E2E8F0", lw=0.9)
        y -= 0.72

    # Blok 5 nilai eigen
    ax.text(col_x[0], y - 0.05, "Nilai eigen", fontsize=10.8, va="center")
    for idx in range(5):
        yi = y - idx * 0.42
        e0_str = rf"$\lambda_{idx + 1} = {_format_eigenvalue(stability_e0.eigenvalues[idx])}$"
        es_str = rf"$\lambda_{idx + 1} = {_format_eigenvalue(stability_estar.eigenvalues[idx])}$"
        ax.text(col_x[1], yi, e0_str, fontsize=10.4, va="center")
        ax.text(col_x[2], yi, es_str, fontsize=10.4, va="center")

    y_after_eig = y - 4 * 0.42 - 0.38
    ax.axhline(y_after_eig, xmin=0.02, xmax=0.98, color="#E2E8F0", lw=0.9)

    tail_rows = [
        ("Kestabilan", "Stabil asimtotik lokal", "Stabil asimtotik lokal"),
        ("Kondisi penyakit", "Cenderung menghilang", "Bertahan dalam populasi (endemik)"),
    ]
    y_tail = y_after_eig - 0.42
    for aspect, val0, vals in tail_rows:
        ax.text(col_x[0], y_tail, aspect, fontsize=10.8, va="center")
        ax.text(col_x[1], y_tail, val0, fontsize=10.8, va="center")
        ax.text(col_x[2], y_tail, vals, fontsize=10.8, va="center")
        ax.axhline(y_tail - 0.36, xmin=0.02, xmax=0.98, color="#E2E8F0", lw=0.9)
        y_tail -= 0.74

    ax.text(
        0.2,
        0.55,
        r"$\mathbf{Kesimpulan:}$ Kedua titik kesetimbangan stabil asimtotik lokal karena seluruh nilai eigen memiliki bagian real negatif ($\mathrm{Re}(\lambda) < 0$).",
        fontsize=10.2,
        color="#1A202C",
        va="center",
    )

    fig.tight_layout()
    if output_path is not None:
        save_figure(fig, output_path)
    return fig


def plot_comparison_table(output_path: Path | None = None) -> Figure:
    """Merender tabel perbandingan penyesuaian terhadap jurnal acuan (setara Tabel 3 laporan)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    ax.text(
        5.0,
        9.45,
        "Perbandingan dengan Penelitian Sebelumnya",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="center",
        color="#111111",
    )

    col_x = [0.25, 2.30, 5.15, 7.05]
    headers = ["Aspek", "Jurnal sebelumnya", "Penelitian ini", "Bentuk perubahan"]
    for x, header in zip(col_x, headers):
        ax.text(x, 8.70, header, fontsize=10.8, fontweight="bold", va="center")
    ax.axhline(8.38, xmin=0.02, xmax=0.98, color="#CBD5E0", lw=1.2)

    rows = [
        (r"Definisi $A_h$", "Amount of human birth per\ncapita", "Laju rekrutmen konstan\nmanusia", "Koreksi interpretasi parameter"),
        (r"Nilai $A_h$", r"$\frac{1000}{65(365)}$", r"$\frac{2274}{65(365)}$", r"Disesuaikan agar memenuhi $A_h = \mu_h N_h$"),
        (r"Nilai $A_v$" + "\n(kondisi endemik)", "50.000", "150.000", "Ditingkatkan agar dinamika endemik\nsignifikan ($R_0 = 1{,}7513$);\nbebas penyakit tetap 25.000"),
        (r"Kondisi awal $S_h(0)$", "2.274 (uraian simulasi)", "1.943 jiwa", "Disesuaikan total populasi & kasus awal"),
        (r"Kondisi awal $I_h(0)$", "0,053", "331 jiwa", "Disesuaikan dengan data kasus DBD"),
        (r"Kondisi awal $R_h(0)$", "0,083", "0 jiwa", "Disesuaikan untuk akumulasi kesembuhan"),
        (r"Kondisi awal $S_v(0)$", "225 ekor", "225 ekor", "Tetap"),
        (r"Kondisi awal $I_v(0)$", "0,008", "50 ekor", "Disesuaikan kondisi awal vektor"),
    ]

    y = 7.80
    for c0, c1, c2, c3 in rows:
        ax.text(col_x[0], y, c0, fontsize=9.8, va="center")
        ax.text(col_x[1], y, c1, fontsize=9.8, va="center")
        ax.text(col_x[2], y, c2, fontsize=9.8, va="center")
        ax.text(col_x[3], y, c3, fontsize=9.8, va="center")
        ax.axhline(y - 0.50, xmin=0.02, xmax=0.98, color="#E2E8F0", lw=0.9)
        y -= 0.96

    fig.tight_layout()
    if output_path is not None:
        save_figure(fig, output_path)
    return fig
