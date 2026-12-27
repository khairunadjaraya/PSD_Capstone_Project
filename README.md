# Pemodelan dan Analisis Kestabilan Model SIRS-SI Penularan Virus Dengue (Kota Tangerang)

Implementasi Python yang terstruktur rapi berdasarkan prinsip **Separation of Concerns** dan **Clean Code** untuk Proyek Capstone IPB (2026): *Pemodelan dan Analisis Kestabilan Model SIRS-SI Penularan Virus Dengue dengan Intervensi Pengasapan ($u_1$), Vaksinasi ($u_2$), dan Pengobatan ($u_3$) di Kota Tangerang*.

## Arsitektur Proyek (Separation of Concerns)

```text
Code Python PSD/
├── GRAFIK_CAPSTONE_PSD/            # Aset grafik referensi asli (tidak diubah)
├── output/                         # Keluaran otomatis kode (grafik & laporan JSON)
│   ├── figures/
│   │   ├── 01_grafik_utama/
│   │   ├── 02_sensitivitas_gaya_asli/
│   │   └── 03_tabel_dan_jacobian/
│   └── reports/
│       └── verifikasi_benchmark.json
├── src/
│   └── sirs_si_dengue/
│       ├── config/
│       │   └── parameters.py       # Dataclass parameter, validasi, kondisi awal, & skenario
│       ├── models/
│       │   └── ode_system.py       # Fungsi sistem 5 PDB non-linear SIRS-SI & konstanta bantu
│       ├── analysis/
│       │   ├── reproduction.py     # Metode Next Generation Matrix (F, V, FV^-1, R_0, ambang kritis)
│       │   ├── equilibrium.py      # Titik kesetimbangan E_0 & E^* beserta verifikasi residu
│       │   ├── stability.py        # Matriks Jacobian 5x5, nilai eigen, & kriteria Routh-Hurwitz
│       │   └── sensitivity.py      # Indeks sensitivitas ternormalisasi maju (analitik & numerik)
│       ├── simulation/
│       │   └── numerical_solver.py # Integrator RK45 (solve_ivp) & sweep variasi u_2, A_v
│       ├── visualization/
│       │   ├── style.py            # Palet warna, tipografi, & format angka Indonesia
│       │   ├── diagram_plots.py    # Diagram kompartemen SIRS-SI (Gambar 1)
│       │   ├── population_plots.py # Plot dinamika manusia & nyamuk 2-panel/1-panel (Gambar 7-11)
│       │   ├── sensitivity_plots.py# Diagram tornado & kurva variasi u_2, A_v (Gambar 12-15)
│       │   └── table_plots.py      # Render visual matriks Jacobian & tabel ringkasan
│       └── verification/
│           └── benchmark.py        # Verifikasi otomatis 65+ angka acuan laporan PDF
├── scripts/                        # Entry point modular per tahapan penelitian
│   ├── run_stability_analysis.py   # Analisis R_0, kesetimbangan, & kestabilan lokal
│   ├── run_simulation.py           # Simulasi numerik RK45 bebas penyakit & endemik
│   ├── run_sensitivity_analysis.py # Analisis sensitivitas R_0 & sweep u_2, A_v
│   ├── run_verification.py         # Cek kecocokan numerik terhadap seluruh angka laporan
│   └── run_all.py                  # Menjalankan seluruh pipeline end-to-end
├── tests/                          # Unit & integration test (unittest)
└── requirements.txt
```

## Cara Menjalankan

Semua skrip dapat langsung dijalankan dari direktori root proyek tanpa perlu mengatur `PYTHONPATH`:

```powershell
# Menjalankan seluruh tahapan sekaligus (analisis, simulasi, sensitivitas, grafik, & verifikasi)
python scripts/run_all.py

# Atau menjalankan masing-masing modul secara terpisah:
python scripts/run_stability_analysis.py
python scripts/run_simulation.py
python scripts/run_sensitivity_analysis.py
python scripts/run_verification.py

# Menjalankan rangkaian unit test:
python -m unittest discover -s tests -v
```
