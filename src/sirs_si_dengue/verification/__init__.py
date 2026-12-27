"""Subpaket verifikasi otomatis hasil kode terhadap angka laporan dan grafik referensi."""

from sirs_si_dengue.verification.benchmark import (
    BenchmarkCheck,
    VerificationSummary,
    run_report_verification,
)

__all__ = [
    "BenchmarkCheck",
    "VerificationSummary",
    "run_report_verification",
]
