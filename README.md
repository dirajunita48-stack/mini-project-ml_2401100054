# Prediksi Keselamatan Penumpang Titanic

Mini project **Praktikum 12 — Model dan Framework Machine Learning Berbasis Python**
Mata Kuliah Pembelajaran Mesin (INF10037), Program Studi Pendidikan Informatika,
Universitas PGRI Sumatera Barat.

**Anggota kelompok:** (isi nama dan NIM anggota)

## Tujuan

Membangun aplikasi machine learning sederhana yang memprediksi apakah seorang
penumpang Titanic selamat atau tidak, berdasarkan tujuh fitur: kelas tiket,
jenis kelamin, usia, jumlah saudara/pasangan, jumlah orang tua/anak, harga tiket,
dan pelabuhan keberangkatan. Model dilatih dalam satu `Pipeline` scikit-learn
(praproses + Random Forest), disimpan dengan `joblib`, lalu dipakai oleh antarmuka
web Streamlit yang menampilkan peluang selamat.

## Struktur repositori

```
mini-project-ml/
├── README.md
├── requirements.txt
├── notebook/
│   └── pratikum12.ipynb    # Kegiatan 1-8: eksplorasi dan pelatihan
├── train_model.py          # skrip untuk membuat model_titanic.joblib
├── app_streamlit.py        # aplikasi web
└── model_titanic.joblib    # model terlatih (dibuat oleh train_model.py)
```

## Cara instalasi

```bash
git clone <url-repositori-ini>
cd mini-project-ml
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Cara menjalankan

1. Letakkan `train.csv` (data latih Titanic) di folder ini.
2. Latih dan simpan model (lewati langkah ini jika `model_titanic.joblib` sudah ada):
   ```bash
   python train_model.py
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app_streamlit.py
   ```
   Aplikasi terbuka otomatis di peramban (biasanya `http://localhost:8501`).

Catatan: `model_titanic.joblib` harus dibuat dan dimuat dengan versi scikit-learn
yang sama. Jika muncul peringatan versi, jalankan ulang `python train_model.py`.

## Sumber data

Dataset Titanic (`train.csv`) dari kompetisi Kaggle *Titanic: Machine Learning from
Disaster*, juga tersedia di repositori `handson-ml2` (Aurélien Géron) pada folder
`datasets/titanic/`. Kolom target: `Survived` (1 = selamat, 0 = tidak).

## Metode dan hasil

- Praproses: imputasi median untuk fitur numerik; imputasi nilai terbanyak dan
  One-Hot Encoding untuk fitur kategorik (`Sex`, `Embarked`).
- Model: `RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)`.
- Evaluasi: validasi silang 5-fold. `train_model.py` membandingkan model utama dengan
  baseline (kelas terbanyak) dan Logistic Regression.
- Hasil acuan: akurasi CV 5-fold sekitar 0,82 untuk Random Forest (sesuaikan dengan
  keluaran yang Anda peroleh).

## Keterbatasan

- Model belajar dari pola data historis 891 penumpang, sehingga prediksi hanya
  berupa peluang dan **bukan kepastian**.
- Data berasal dari satu peristiwa dan hanya memuat tujuh fitur; faktor lain
  (lokasi kabin, kondisi saat evakuasi) tidak tercakup.
- Nilai usia yang hilang diisi dengan median sehingga dapat mengurangi ketepatan.
- Aplikasi ini untuk tujuan pembelajaran dan tidak untuk pengambilan keputusan nyata.
