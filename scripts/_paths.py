"""Utilitas jalur direktori proyek dan konfigurasi ``sys.path`` untuk seluruh skrip."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
REFERENCE_FIGURES_DIR = PROJECT_ROOT / "GRAFIK_CAPSTONE_PSD"


def ensure_src_on_path() -> None:
    """Memastikan direktori ``src/`` tersedia di ``sys.path`` tanpa perlu instalasi manual."""
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
