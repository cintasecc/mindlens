# MindLens — Klasifikasi Teks Kesehatan Mental

Aplikasi web AI untuk mengklasifikasikan teks (bahasa Inggris) ke dalam tiga kondisi kesehatan mental: **Normal**, **Depression**, dan **Anxiety**, dengan membandingkan dua model deep learning: **Bi-LSTM** (baseline) dan **DistilBERT** (fine-tuning).

**🔗 Demo langsung:** https://mindlens-idua4u3afuq6mqyv9s8rnk.streamlit.app/

---

## 1. Deskripsi Proyek

**Latar belakang.** Teks yang ditulis seseorang (curhatan, status, pesan) sering memuat sinyal kondisi mentalnya. MindLens mencoba mengenali sinyal tersebut secara otomatis sebagai alat bantu skrining edukatif — bukan diagnosis klinis.

**Tujuan.** Membangun *Smart Text Classifier* berbasis web yang menerima satu input teks lalu mengeluarkan prediksi kelas (Normal / Depression / Anxiety) beserta probabilitasnya, sekaligus membandingkan performa dua pendekatan deep learning yang berbeda.

> **Disclaimer:** Aplikasi ini adalah demo pembelajaran mesin untuk tujuan akademik, **bukan diagnosis medis/psikologis**. Jika Anda atau orang terdekat mengalami kesulitan, hubungi tenaga profesional.

---

## 2. Dataset

- **Sumber:** Kaggle — `haideradnan77/mental-health-condition-classification`
  (https://www.kaggle.com/datasets/haideradnan77/mental-health-condition-classification)
- **Jenis data:** Teks
- **Kelas target (3):** Normal, Depression, Anxiety (kelas lain difilter keluar)
- **Jumlah data setelah pembersihan:** ≥ 20.000 baris (memenuhi syarat minimal 20.000 data; jumlah persisnya dapat dilihat dari output `Ukuran akhir` pada `train_pipeline.ipynb`)
- **Preprocessing:** lowercase, hapus URL/simbol, buang data kosong & duplikat, split 80:20 (stratified).

---

## 3. Deskripsi Model

Dua model dilatih dan dibandingkan:

**a. Bi-LSTM (baseline)**
Embedding → Bidirectional LSTM → GlobalMaxPooling → Dense (softmax 3 kelas). Tokenisasi dibangun manual (word index) lalu padding ke panjang tetap. Ditambah *class weight* untuk menangani ketidakseimbangan kelas.

**b. DistilBERT (transfer learning)**
Fine-tuning `distilbert-base-uncased` dengan tokenizer bawaannya (`max_length=128`). Versi ringan BERT yang lebih cepat namun tetap akurat, memanfaatkan pengetahuan bahasa dari pra-pelatihan di korpus besar.

---

## 4. Hasil dan Analisis

| Metrik | Bi-LSTM | DistilBERT |
|---|---|---|
| Accuracy | 0.9482 | **0.9768** |
| Precision (macro) | 0.9477 | **0.9765** |
| Recall (macro) | 0.9478 | **0.9767** |
| F1-score (macro) | 0.9477 | **0.9765** |
| F1-score (weighted) | 0.9482 | **0.9768** |

**Confusion Matrix**

| Bi-LSTM | DistilBERT |
|---|---|
| ![Confusion Matrix Bi-LSTM](models/cm_bilstm.png) | ![Confusion Matrix DistilBERT](models/cm_distilbert.png) |

**Analisis.** Kedua model berkinerja tinggi, namun **DistilBERT unggul** (akurasi 97.68% vs 94.82% milik Bi-LSTM, selisih ~2.9%). DistilBERT memanfaatkan *transfer learning* — pemahaman konteks bahasa dari pra-pelatihan di korpus besar — sehingga lebih tepat menangkap nuansa teks, sedangkan Bi-LSTM dilatih dari nol sehingga lebih terbatas. Karena itu DistilBERT dijadikan model rekomendasi (default) di aplikasi, dan Bi-LSTM sebagai pembanding baseline.

---

## 5. Struktur Proyek

```
mindlens/
├── app.py                  # aplikasi Streamlit (UI + inferensi)
├── train_pipeline.ipynb    # notebook pelatihan kedua model
├── requirements.txt        # dependency untuk deploy
└── models/
    ├── distilbert/         # model DistilBERT (safetensors + tokenizer)
    ├── bilstm.keras        # model Bi-LSTM
    ├── bilstm_tokenizer.json
    ├── metrics.json        # metrik perbandingan
    ├── cm_bilstm.png
    └── cm_distilbert.png
```

---

## 6. Langkah-langkah Instalasi

Butuh **Python 3.11** (TensorFlow belum mendukung versi yang lebih baru).

```bash
# 1. clone repo
git clone https://github.com/cintasecc/mindlens.git
cd mindlens

# 2. install dependency
pip install -r requirements.txt

# 3. jalankan aplikasi
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

**Cara pakai:**
1. Tab **Analyze** → ketik teks bahasa Inggris → pilih model (DistilBERT / Bi-LSTM) → klik **Analyze Text** → lihat prediksi + bar chart probabilitas.
2. Tab **Model Evaluation** → tabel perbandingan metrik + confusion matrix.

---

## 7. Tautan Demo Langsung

**https://mindlens-idua4u3afuq6mqyv9s8rnk.streamlit.app/**
