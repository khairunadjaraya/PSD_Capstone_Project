"""Konstanta gaya visual, palet warna, dan pemformatan angka bahasa Indonesia.

Konsisten dengan konvensi visual pada folder referensi ``GRAFIK_CAPSTONE_PSD``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

# Palet warna konsisten antar kompartemen (sama dengan Gambar 6-15 laporan)
COLORS: dict[str, str] = {
    "S_h": "#E60000",         # Merah: Manusia Rentan
    "I_h": "#000000",         # Hitam: Manusia Terinfeksi
    "R_h": "#0000FF",         # Biru: Manusia Sembuh
    "S_v": "#008000",         # Hijau: Nyamuk Rentan
    "I_v": "#D95F02",         # Jingga: Nyamuk Terinfeksi
    "N_h": "#808080",         # Abu-abu putus-putus: Total Populasi N_h
    "tornado_neg": "#0B2E8A", # Biru tua: Sensitivitas negatif (menekan R_0)
    "tornado_pos": "#CC1414", # Merah tegas: Sensitivitas positif (menaikkan R_0)
    "navy_title": "#0B245B",  # Biru tua judul akademis
}

SWEEP_FIVE_COLORS_U2: tuple[str, ...] = (
    "#C82323",  # u2 = 0.45 (merah)
    "#F58216",  # u2 = 0.60 (oranye)
    "#2CA02C",  # u2 = 0.75 (hijau)
    "#000000",  # u2 = 0.90 (hitam - acuan)
    "#1F77B4",  # u2 = 0.99 (biru)
)

SWEEP_THREE_COLORS_U2: tuple[str, ...] = (
    "#C80000",  # u2 = 0.45 (-50%)
    "#0000CD",  # u2 = 0.90 (Acuan)
    "#008000",  # u2 = 0.99 (+10%)
)

SWEEP_FIVE_COLORS_AV: tuple[str, ...] = (
    "#C82323",  # Av = 10.000 (merah)
    "#F58216",  # Av = 25.000 (oranye - acuan bebas penyakit)
    "#2CA02C",  # Av = 50.000 (hijau)
    "#1F77B4",  # Av = 80.000 (biru)
    "#000000",  # Av = 150.000 (hitam - acuan endemik)
)


def format_id_int(value: float) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik (contoh: ``25.000``)."""
    return f"{int(round(value)):,}".replace(",", ".")


def format_id_float(value: float, decimals: int = 2) -> str:
    """Memformat bilangan desimal bergaya Indonesia (titik ribuan, koma desimal)."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def format_id_float_tex(value: float, decimals: int = 2) -> str:
    """Memformat bilangan desimal Indonesia untuk mode mathtext LaTeX tanpa spasi ekstra setelah koma."""
    return format_id_float(value, decimals).replace(",", "{,}")


def id_thousands_formatter() -> FuncFormatter:
    """Formatter sumbu Matplotlib dengan pemisah ribuan titik."""
    return FuncFormatter(lambda x, _pos: format_id_int(x) if abs(x) >= 1_000 else f"{int(round(x))}")


def apply_publication_style() -> None:
    """Menerapkan pengaturan tipografi dan grid bersih berstandar publikasi ilmiah."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "mathtext.fontset": "dejavusans",
        }
    )


def save_figure(fig: Figure, output_path: Path, dpi: int = 300) -> Path:
    """Menyimpan ``Figure`` ke lokasi tujuan (membuat direktori otomatis) dan menutupnya."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path
