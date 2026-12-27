"""Entry point khusus: Verifikasi kecocokan hasil kode terhadap angka laporan penelitian.

Jalankan dari direktori proyek:
    python scripts/run_verification.py
"""

from __future__ import annotations

import json
from dataclasses import asdict

from _paths import REPORTS_DIR, ensure_src_on_path

ensure_src_on_path()

from sirs_si_dengue.verification import run_report_verification


def main(save_json: bool = True) -> bool:
    """Menjalankan seluruh benchmark verifikasi terhadap angka laporan PDF."""
    summary = run_report_verification()

    print("=" * 94)
    print("VERIFIKASI NUMERIK HASIL KODE TERHADAP LAPORAN PENELITIAN & GRAFIK REFERENSI")
    print("=" * 94)
    print(f"{'Status':<6} | {'Kategori':<20} | {'Metrik':<28} | {'Kode':>12} | {'Laporan':>12} | {'Selisih':>9}")
    print("-" * 94)
    for chk in summary.checks:
        badge = "LULUS" if chk.passed else "GAGAL"
        print(
            f"{badge:<6} | {chk.category:<20} | {chk.metric:<28} | "
            f"{chk.computed:12.4f} | {chk.report_reference:12.4f} | {chk.abs_diff:9.5f}"
        )
    print("-" * 94)
    print(f"Ringkasan: {summary.passed_checks}/{summary.total_checks} pemeriksaan LULUS.")

    if save_json:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / "verifikasi_benchmark.json"
        payload = {
            "total_checks": summary.total_checks,
            "passed_checks": summary.passed_checks,
            "all_passed": summary.all_passed,
            "checks": [asdict(c) for c in summary.checks],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Laporan JSON tersimpan di: {out_path}")

    return summary.all_passed


if __name__ == "__main__":
    all_ok = main(save_json=True)
    raise SystemExit(0 if all_ok else 1)
