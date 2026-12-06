# Panduan Progres 3 (Modeling) dan Progres 4 (Aplikasi Web)

## Isi paket

| File | Kegunaan |
|---|---|
| `Progres_3_Modeling_Sawit.ipynb` | Notebook modeling: regresi, klasifikasi, clustering, dan simpan model |
| `aplikasi_sawit/app.py` | Aplikasi web Streamlit |
| `PANDUAN.md` | File ini |

---

## Langkah 1: Jalankan notebook modeling di Colab

Cara paling mudah: **salin semua sel `Progres_3_Modeling_Sawit.ipynb` ke bawah notebook
Progres 1 dan 2**, lalu jalankan **Runtime → Run all**. Semua file hasil preprocessing langsung
tersedia, jadi tidak perlu upload apa-apa lagi.

Kalau mau dijalankan sebagai notebook terpisah, upload dulu file berikut ke panel Files Colab
(semuanya hasil Progres 1 dan 2):

- `sawit_final.csv`
- `sawit_final_scaled.csv`
- `batas_preprocessing.json`
- `sawit_klaster_mentah.csv`
- `sawit_klaster_scaled.csv`
- `sawit_panel_bersih.csv`
- `scaler_prediksi.pkl`

Grid search Random Forest butuh waktu beberapa menit. Di akhir notebook (sel 10.2), file
**`file_aplikasi.zip`** akan otomatis terunduh. Isinya semua file yang dibutuhkan aplikasi, termasuk
`requirements.txt` yang versi library-nya sudah disamakan dengan Colab.

---

## Langkah 2: Siapkan folder aplikasi

Ekstrak `file_aplikasi.zip`, lalu taruh `app.py` di folder yang sama. Susunannya harus seperti ini:

```
aplikasi_sawit/
├── app.py
├── requirements.txt
├── sawit_panel_bersih.csv
├── batas_preprocessing.json
├── scaler_prediksi.pkl
└── model/
    ├── model_regresi.pkl
    ├── model_klasifikasi.pkl
    ├── model_kmeans.pkl
    ├── info_model.json
    ├── hasil_klaster.csv
    ├── profil_klaster.csv
    ├── feature_importance.csv
    ├── hasil_uji_regresi.csv
    └── hasil_uji_klasifikasi.csv
```

Tes di laptop (opsional, perlu Python):

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

---

## Langkah 3: Deploy ke Streamlit Community Cloud (gratis)

1. Buat repository **public** baru di GitHub, misalnya `prediksi-sawit`.
2. Upload seluruh isi folder `aplikasi_sawit/` (Add file → Upload files). Folder `model/` harus ikut.
3. Buka https://share.streamlit.io, login dengan akun GitHub.
4. Klik **Create app → Deploy a public app from GitHub**.
5. Isi Repository = `prediksi-sawit`, Branch = `main`, Main file path = `app.py`.
6. Buka **Advanced settings**, pilih versi Python yang sama dengan Colab
   (cek di Colab dengan `!python --version`, biasanya 3.12).
7. Klik **Deploy**, lalu tunggu beberapa menit. Link aplikasinya berbentuk `https://....streamlit.app`.

Kalau muncul error saat membuka model (`.pkl`), hampir pasti versi scikit-learn berbeda.
Pastikan `requirements.txt` yang dipakai adalah hasil dari Colab, bukan dibuat sendiri.

---

## Fitur aplikasi (sesuai proposal)

| Menu | Fitur di proposal |
|---|---|
| Beranda | Ringkasan data, batas kelas, dan tabel hasil uji model |
| Prediksi per Negara | Grafik produktivitas historis + prediksi tahun berikutnya, kelas, dan peluang kelas |
| Klasifikasi Semua Negara | Kelas Rendah/Sedang/Tinggi dan peluangnya untuk seluruh negara, bisa difilter dan diunduh |
| Input Manual | Formulir produktivitas 3 tahun terakhir, luas panen, dan produksi untuk prediksi dan kelas |
| Upload CSV | Template CSV, prediksi massal, dan unduh hasil |
| Pengelompokan Negara | Profil tiap klaster K-Means, grafik, dan daftar negara per klaster |
| Feature Importance | Grafik kepentingan fitur Random Forest regresi dan klasifikasi |

---

## Langkah 4: Black box testing

Isi kolom **Hasil Pengujian** dan **Status** setelah mencoba aplikasi yang sudah di-deploy.

| No | Fitur | Skenario | Hasil yang Diharapkan | Hasil Pengujian | Status |
|---|---|---|---|---|---|
| 1 | Beranda | Membuka aplikasi | Halaman Beranda tampil dengan jumlah negara, batas kelas, dan tabel hasil uji | | |
| 2 | Prediksi per Negara | Memilih negara Indonesia | Tampil prediksi tahun berikutnya, kelas, benua, grafik historis, dan peluang kelas | | |
| 3 | Prediksi per Negara | Mengganti negara menjadi Nigeria | Angka, kelas, dan grafik berubah sesuai Nigeria | | |
| 4 | Klasifikasi Semua Negara | Membuka menu | Tampil jumlah negara per kelas dan tabel semua negara | | |
| 5 | Klasifikasi Semua Negara | Filter hanya kelas Tinggi | Tabel hanya berisi negara kelas Tinggi | | |
| 6 | Klasifikasi Semua Negara | Klik Unduh hasil (CSV) | File `klasifikasi_semua_negara.csv` terunduh | | |
| 7 | Input Manual | Mengisi formulir dengan nilai valid lalu klik Prediksi | Tampil prediksi produktivitas, kelas, dan grafik peluang | | |
| 8 | Input Manual | Mengisi nilai 0 atau negatif | Input ditolak (nilai minimum 1) | | |
| 9 | Upload CSV | Klik Unduh template CSV | File `template_prediksi.csv` terunduh | | |
| 10 | Upload CSV | Mengunggah template tanpa diubah | Muncul pesan "2 baris berhasil diprediksi" dan tabel hasil | | |
| 11 | Upload CSV | Mengunggah file yang kolomnya tidak dikenali sama sekali | Muncul pesan "Format file tidak dikenali" beserta daftar kolom yang ditemukan | | |
| 12 | Upload CSV | Mengunggah CSV berisi baris dengan Benua "Eropa", nilai kosong, dan nilai negatif (`uji_ringkas_berantakan.csv`) | Baris salah ditampilkan beserta alasannya, baris yang benar tetap diprediksi | | |
| 13 | Upload CSV | Klik Unduh hasil (CSV) setelah prediksi | File `hasil_prediksi_massal.csv` terunduh | | |
| 14 | Pengelompokan Negara | Membuka menu | Tampil tabel profil klaster, grafik, dan daftar negara per klaster | | |
| 15 | Feature Importance | Memilih Regresi lalu Klasifikasi | Grafik dan tabel berganti sesuai model | | |
| 16 | Upload CSV | Nama kolom beda huruf besar/kecil dan spasi, urutan kolom acak, pemisah titik koma, angka format Indonesia (`uji_ringkas_berantakan.csv`) | File tetap terbaca, format terdeteksi "ringkas" | | |
| 17 | Upload CSV | Mengunggah data mentah FAOSTAT (`uji_faostat_mentah.csv`) | Format terdeteksi "data mentah FAOSTAT", semua negara diprediksi untuk tahun berikutnya | | |
| 18 | Upload CSV | Mengunggah data panel per tahun (`sawit_panel_bersih.csv` atau `uji_panel.xlsx`) | Format terdeteksi "data panel per tahun", semua negara diprediksi | | |

---

## Yang ditulis di laporan

**Progres 3 (Modeling)**
- Tabel perbandingan regresi pada data validasi dan data uji (MAE, RMSE, MAPE, R²), termasuk baseline
- Tabel perbandingan klasifikasi (accuracy, precision, recall, F1 macro) dan confusion matrix
- Hyperparameter terbaik setiap model hasil grid search
- Feature importance Random Forest
- Grafik Elbow dan Silhouette, k terbaik, profil klaster, dan daftar negara per klaster

**Progres 4 (Sistem)**
- Screenshot setiap menu aplikasi
- Link aplikasi yang sudah di-deploy
- Tabel black box testing yang sudah diisi
