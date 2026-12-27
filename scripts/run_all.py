"""Orkestrator penuh pipeline penelitian model SIRS-SI Kota Tangerang.

Menjalankan secara berurutan:
    1. Analisis kesetimbangan, NGM (R_0), & kestabilan lokal
    2. Simulasi numerik RK45 bebas penyakit & endemik + pembuatan grafik
    3. Analisis sensitivitas R_0 & sweep variasi u_2, A_v + pembuatan grafik
    4. Verifikasi otomatis terhadap seluruh angka acuan laporan PDF

Jalankan dari direktori proyek:
    python scripts/run_all.py
"""

from __future__ import annotations

import run_sensitivity_analysis
import run_simulation
import run_stability_analysis
import run_verification


def main() -> None:
    run_stability_analysis.main(save_figures=True)
    print()
    run_simulation.main(save_figures=True)
    print()
    run_sensitivity_analysis.main(save_figures=True)
    print()
    all_ok = run_verification.main(save_json=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
