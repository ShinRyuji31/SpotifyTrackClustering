# Spotify Music Clustering Dashboard

Dashboard interaktif berbasis Streamlit untuk memvisualisasikan hasil klasterisasi 10.000 lagu Spotify menggunakan empat algoritma machine learning.

## 📋 Deskripsi Proyek

Proyek ini merupakan bagian dari tugas Data Mining yang menganalisis lagu-lagu Spotify menggunakan 10 fitur audio:
- Danceability, Energy, Loudness, Speechiness, Acousticness
- Instrumentalness, Liveness, Valence, Tempo, Duration

**Empat algoritma clustering digunakan:**
| Algoritma | K Terbaik | Silhouette |
|-----------|-----------|------------|
| 🎯 K-Means | 6 | 0.1430 |
| 🌊 GMM (full) | 10 | 0.0085 |
| 🌿 Hierarchical (ward) | 2 | 0.1748 |
| 🔍 DBSCAN | 2 + noise | 0.1205 |

**Algoritma Terbaik: K-Means** (Peringkat #1 berdasarkan rata-rata peringkat metrik)

---

## 🚀 Menjalankan Secara Lokal

### 1. Prasyarat

- Python 3.10 atau lebih baru
- Dataset: `spotify-tracks-dataset.csv` (tidak disertakan di repo karena ukuran)

### 2. Instalasi

```bash
# Clone repo
git clone https://github.com/<username>/SpotifyTrackClustering.git
cd SpotifyTrackClustering

# Install dependensi
pip install -r requirements.txt

# Enter the project directory (the app and data are nested here)
cd SpotifyTrackClustering
```

### 3. Jalankan Pipeline Data (satu kali)

Sebelum menjalankan dashboard, hasilkan data dan model terlebih dahulu:

```bash
# Letakkan spotify-tracks-dataset.csv di folder data/
mkdir -p data
cp /path/to/spotify-tracks-dataset.csv data/

# Jalankan pipeline preprocessing
python DataPreprocess/pembersihan_dasar.py --input data/spotify-tracks-dataset.csv --output-dir data/
python DataPreprocess/transformasi_scaling.py --input data/dataset_fitur_10.csv --output-dir data/
python DataPreprocess/buat_sampel_10ribu.py --final data/dataset_final_model.csv --bersih data/dataset_bersih_20.csv --output data/dataset_final_10ribu.csv

# Jalankan model (dari direktori Model/)
cd Model
cp ../data/dataset_final_10ribu.csv .
cp ../data/dataset_bersih_20.csv .
python kmeans.py
python gmm.py --input dataset_final_10ribu.csv --output-dir hasil_gmm
python hierarchical.py
python dbscan.py
cd ..

# Salin output model ke data/
cp Model/kmeans_*.csv data/
cp Model/hierarchical_*.csv data/
cp Model/hasil_gmm/gmm_*.csv data/
cp Model/hasil_gmm/gmm_model_terbaik.joblib data/
cp Model/hasil_dbscan/dbscan_*.csv data/

# Jalankan analisis perbandingan
cp data/dataset_final_10ribu.csv Analysis/
cp data/*_evaluasi.csv Analysis/
cp data/*_label.csv Analysis/
cd Analysis && python perbandingan.py && cd ..

# Salin hasil perbandingan
cp Analysis/hasil/perbandingan_*.csv data/
cp Analysis/hasil/algoritma_terbaik_*.csv data/

# Jalankan interpretasi (opsional tapi direkomendasikan)
cp data/dataset_bersih_20.csv Analysis/
cd Analysis && python interpretasi.py && cd ..
cp Analysis/hasil_interpretasi/interpretasi_*.csv data/
mkdir -p data/lagu_per_klaster
cp Analysis/hasil_interpretasi/lagu_per_klaster/*.csv data/lagu_per_klaster/
```

### 4. Jalankan Dashboard

```bash
streamlit run dashboard/app.py
```

Buka browser di `http://localhost:8501`

---

## ☁️ Deploy ke Streamlit Community Cloud

### Prasyarat
- Akun GitHub
- Akun Streamlit Cloud: https://streamlit.io/cloud

### Langkah-langkah

1. **Push ke GitHub**

```bash
git init
git add .
git commit -m "Initial dashboard"
git remote add origin https://github.com/<username>/SpotifyTrackClustering.git
git push -u origin main
```

> ⚠️ **Penting**: Jangan commit file `data/spotify-tracks-dataset.csv` (20MB) ke GitHub. Tambahkan ke `.gitignore`.

2. **Pastikan file `data/` tersedia di repo**

Semua file data berikut berada di `SpotifyTrackClustering/data/` dalam repository:

File yang **harus** ada di GitHub agar dashboard berjalan:
- `data/dataset_final_10ribu.csv` (~1.1 MB)
- `data/dataset_bersih_20.csv` (~12 MB)
- `data/kmeans_label.csv`, `gmm_label.csv`, `hierarchical_label.csv`, `dbscan_label.csv`
- `data/kmeans_evaluasi.csv`, `gmm_evaluasi.csv`, `hierarchical_evaluasi.csv`, `dbscan_evaluasi.csv`
- `data/kmeans_profil_klaster.csv`, `gmm_profil_klaster.csv`, `hierarchical_profil_klaster.csv`, `dbscan_profil_klaster.csv`
- `data/perbandingan_peringkat.csv`, `perbandingan_per_k.csv`, `perbandingan_dbscan.csv`
- `data/interpretasi_klaster.csv`, `interpretasi_daftar_lagu.csv` (opsional, ~6 MB)

3. **Deploy di Streamlit Cloud**

- Buka https://share.streamlit.io
- Klik **"New app"**
- Pilih repo GitHub Anda
- Set **Main file path**: `SpotifyTrackClustering/dashboard/app.py`
- Klik **Deploy**

---

## 📁 Struktur Proyek

```
Repository root/
├── requirements.txt        # Dependencies for Streamlit Community Cloud
└── SpotifyTrackClustering/
    ├── dashboard/
    │   ├── app.py          # Entry point
    │   ├── .streamlit/
    │   │   └── config.toml # Dashboard theme and Streamlit settings
    │   ├── pages/
    │   │   ├── 1_home.py
    │   │   ├── 2_playlist_explorer.py
    │   │   ├── 3_cluster_analytics.py
    │   │   ├── 4_model_comparison.py
    │   │   └── 5_cluster_prediction.py
    │   └── utils/
    │       ├── data_loader.py
    │       ├── cluster_prediction.py
    │       └── visualizations.py
    ├── DataPreprocess/     # Script preprocessing
    ├── Model/              # Script clustering
    ├── Analysis/           # Script perbandingan & interpretasi
    └── data/               # Data dan output (dihasilkan oleh pipeline)
```

---

## 🎨 Fitur Dashboard

| Halaman | Konten |
|---------|--------|
| **Overview** | Statistik dataset, ringkasan algoritma, preview playlist K-Means |
| **Playlist Explorer** | Koleksi playlist per algoritma, tracklist interaktif, ekspor CSV seluruh algoritma atau klaster |
| **Cluster Analytics** | PCA 2D scatter, radar chart, heatmap fitur, distribusi ukuran |
| **Model Comparison** | Peringkat algoritma, metrik per K, bar chart perbandingan |
| **Cluster Prediction** | Prediksi cluster K-Means dari fitur audio mentah dan koleksi sementara |
| **Similar Songs** | Rekomendasi content-based dari lagu di dataset menggunakan jarak Euclidean pada 10 fitur audio |

Similar Songs memilih lagu yang sudah ada di dataset dan membandingkan fitur audio mentahnya setelah ditransformasikan dengan fitted preprocessing pipeline K-Means. Rekomendasi diurutkan berdasarkan Euclidean Distance pada ruang fitur tersebut; model dan pipeline yang sudah dilatih digunakan tanpa fitting ulang.

---

## 📊 Dataset

Dataset asal: [Spotify Tracks Dataset - Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

- **Ukuran awal**: 114.000 lagu
- **Setelah pembersihan**: 89.740 lagu unik
- **Sample untuk clustering**: 10.000 lagu (random seed=42)
