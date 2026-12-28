<div align="center">

# PSE_STUDY_CASE

### Pemodelan Termal Cold Box Pasif & Analisis Risiko Monte Carlo

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![License](https://img.shields.io/badge/License-Academic-blueviolet)](#)

**Analisis ketahanan suhu 2–8 °C pada cold box pasif dalam kondisi yang merepresentasikan Jakarta.**

[📄 Laporan Lengkap](Laporan_Teknis_PSE_Mohamad%20Farid%20Fiansyah.pdf) · [📊 Hasil Utama](results/main_mc.csv) · [🖼️ Gambar](results/figures)

</div>

---

## Ringkasan

Studi ini mengevaluasi risiko penyimpangan suhu produk farmasi pada kotak EPS hipotetis berinsulasi 30 mm. Model menggabungkan **simpul udara–muatan**, **dinding busa satu dimensi**, dan **coolant pack berbasis entalpi**, kemudian dijalankan secara probabilistik dengan Monte Carlo.

| Strategi | Jumlah Pack | Risiko Gagal Dasar | Catatan |
|---|---:|---:|---|
| Pack beku | 8–14 | 97,0–100% | Risiko pembekuan tinggi |
| Pack terkondisi | 10–11 | **22–23%** | Risiko terendah pada skenario dasar |

> [!NOTE]
> Angka tersebut merupakan hasil simulasi bersyarat pada asumsi distribusi input. Hasil ini bukan prediksi kegagalan rute nyata atau validasi kemasan komersial.

### Temuan Utama

- Validasi **cold life** terhadap tiga cold box WHO dapat direproduksi setelah kalibrasi satu faktor kebocoran.
- Prediksi **cool life** masih kurang akurat dan menunjukkan keterbatasan model saat pack tidak berada dalam rezim panas laten.
- Pack beku berisiko terlalu dingin: pada 8 pack atau lebih, lebih dari 92% perjalanan memiliki suhu minimum di bawah 2 °C.
- Pada skenario dasar, pack terkondisi menghasilkan risiko terendah sekitar 22–23% untuk 10–11 pack, masih di atas target ilustratif 5%.
- Kopling pack-ke-kompartemen `g` dan keterlambatan perjalanan berpengaruh besar terhadap hasil.
- MKT dihitung dari profil suhu simulasi dengan energi aktivasi acuan 83,144 kJ/mol, tetapi **bukan pengganti evaluasi suhu aktual atau estimasi umur simpan**.

---

## Hasil Visual

<p align="center">
  <img src="results/figures/fig3_risk_vs_packs.png" width="49%" alt="Risiko terhadap jumlah pack">
  <img src="results/figures/fig5_value_of_g.png" width="49%" alt="Pengaruh kopling g">
</p>

<details>
<summary><b>Tampilkan seluruh gambar hasil</b></summary>

| Gambar | Isi |
|---|---|
| [Figur 1](results/figures/fig1_validation.png) | Validasi terhadap data WHO PQS |
| [Figur 2](results/figures/fig2_trajectories.png) | Contoh lintasan suhu Monte Carlo |
| [Figur 3](results/figures/fig3_risk_vs_packs.png) | Risiko terhadap jumlah pack |
| [Figur 4](results/figures/fig4_decision_maps.png) | Peta keputusan suhu dan keterlambatan |
| [Figur 5](results/figures/fig5_value_of_g.png) | Nilai mengetahui kopling `g` |
| [Figur 6](results/figures/fig6_sensitivity.png) | Sensitivitas parameter |

</details>

---

## Menjalankan Proyek

**Persyaratan:** Python 3, NumPy, SciPy, dan Matplotlib.

```powershell
python -m pip install -r requirements.txt
python 01_validate_who.py                 # Validasi WHO dan pemeriksaan BDF
python 02a_main_mc.py                     # Monte Carlo utama
python 02b_maps.py                        # Peta keputusan dan nilai g
python 02c_sensitivity_verification.py    # Sensitivitas dan verifikasi numerik
python 02d_robustness.py 1
python 02d_robustness.py 2               # Analisis ketahanan
python 03_figures.py                      # Gambar dan CSV hasil
```

Menjalankan kedua bagian analisis ketahanan secara berurutan akan menggabungkan hasilnya ke `results/robustness.json`.

---

## Struktur Proyek

```text
PSE FIX/
├── 01_validate_who.py
├── 02a_main_mc.py
├── 02b_maps.py
├── 02c_sensitivity_verification.py
├── 02d_robustness.py
├── 03_figures.py
├── data/
│   └── who_boxes.csv
├── src/
│   ├── coldbox.py
│   ├── reference_bdf.py
│   └── scenario.py
└── results/
    ├── *.json
    ├── *.csv
    └── figures/
```

---

## Sumber dan Status Data

| Jenis Data | Status | Penggunaan |
|---|---|---|
| Datasheet WHO PQS E004 | Teramati | Validasi cold, cool, dan warm life |
| Konduktivitas EPS dan iklim Jakarta | Rentang literatur/teramati | Kasus aplikasi |
| Kopling `g`, keterlambatan, film, muatan | Asumsi | Analisis ketidakpastian |
| Faktor kebocoran `f` | Kalibrasi | E004-025 sebagai kalibrasi, kotak lain sebagai pengujian hold-out |

> [!NOTES]
> Faktor kebocoran dikalibrasi pada E004-025, sedangkan `g` tidak ditentukan oleh data WHO dan tetap merupakan parameter tidak pasti.

---

## Verifikasi Implementasi

| Pemeriksaan | Hasil |
|---|---|
| Solver BDF vs solver vektor | Selisih cold life sekitar -0,04% sampai -0,05% |
| Penutupan neraca energi | Di bawah 1×10⁻¹² relatif |
| Konvergensi grid — 1.500 sampel | `P(gagal)` sekitar 0,2213 |
| Monte Carlo — 4.000 perjalanan | Setengah lebar ±1,3 poin persentase |
| Plateau analitik | Teori 3,421 °C; simulasi 3,421 °C |

Pemeriksaan ini membuktikan konsistensi implementasi, bukan validasi kinerja kemasan nyata.

---

## Batasan

- Suhu kompartemen-muatan adalah pendekatan lumped, bukan suhu aktual tiap produk.
- Tidak ada koordinat atau tata letak pack; pengaruh posisi belum dihitung.
- Kopling `g` belum divalidasi secara eksperimen.
- Aplikasi EPS 30 mm merupakan ekstrapolasi dari kotak PU 100–110 mm.
- Tidak memodelkan kelembapan, kondensasi, radiasi matahari, getaran, atau sifat panas spesifik produk.
- Probabilitas bersifat bersyarat pada asumsi model, bukan tingkat kegagalan rute nyata.

---

## Dokumentasi

Lihat [Laporan Teknis Cold Box](Laporan_Teknis_PSE_Mohamad%20Farid%20Fiansyah.pdf) untuk:

- metode dan persamaan model;
- tabel parameter serta data WHO;
- hasil validasi, sensitivitas, ketahanan, dan MKT;
- kesimpulan, refleksi proses, serta batasan penelitian.

---

<div align="center">

**PSE_STUDY_CASE** · Mohamad Farid Fiansyah · 2026

</div>
