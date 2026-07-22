# 📊 Analisis Sentimen Komentar YouTube — Isu Ijazah Joko Widodo

> **Skripsi:** Penilaian Sentimen Publik pada Kolom Komentar YouTube Terkait Isu Ijazah Joko Widodo Menggunakan Support Vector Machine Berbasis Grid Search

**Penulis:** M. Reno Hidayat (220660121005)  
**Program Studi:** Informatika  
**Fakultas:** Teknologi Informasi  
**Universitas:** Universitas Sebelas April Sumedang  
**Tahun:** 2026

---

## 📌 Deskripsi Penelitian

Penelitian ini bertujuan untuk melakukan **penilaian sentimen opini publik** pada kolom komentar YouTube terkait isu kontroversi keaslian ijazah Presiden Joko Widodo menggunakan algoritma **Support Vector Machine (SVM)** yang dioptimasi secara sistematis dengan teknik **GridSearchCV**. Isu tersebut dipilih sebagai studi kasus karena merepresentasikan fenomena polarisasi opini publik yang cukup kuat di ruang digital serta memiliki karakteristik data teks yang dinamis, tidak terstruktur, dan kaya variasi bahasa informal — sehingga relevan untuk pengujian model klasifikasi teks berbahasa Indonesia.

> ⚠️ **Disclaimer:** Penelitian ini bersifat **murni komputasional** dan tidak dimaksudkan untuk membuktikan atau menyangkal keabsahan ijazah secara hukum maupun faktual, serta tidak berpihak pada kepentingan politik manapun. Isu ini dipilih semata-mata sebagai studi kasus dengan karakteristik data yang representatif untuk pengujian model.

### Rumusan Masalah

1. Bagaimana mengimplementasikan algoritma SVM yang dioptimasi menggunakan GridSearchCV untuk penilaian sentimen komentar YouTube terkait isu ijazah Joko Widodo ke dalam kategori **Positif**, **Negatif**, dan **Netral** secara valid dan objektif?
2. Sejauh mana pengaruh pemilihan kernel (RBF dan Linear) serta penerapan teknik penyeimbangan kelas (SMOTE) terhadap performa model klasifikasi SVM?
3. Bagaimana performa model SVM yang dioptimasi GridSearchCV dibandingkan dengan penelitian-penelitian terdahulu yang menggunakan metode serupa?

---

## 🔬 Metodologi Penelitian

### Alur Penelitian

```
Data Mentah (2.783 komentar dari 11 video YouTube)
         │
         ▼
① Text Preprocessing (8 tahap berurutan)
   Cleansing → Case Folding → Filter Bahasa Indonesia →
   Normalisasi Slang (Kamus Alay) → Stopword Removal (Sastrawi) →
   Stemming (Sastrawi) → Hapus Duplikat → Tokenisasi
         │
         ▼
② Pelabelan Semi-Otomatis
   InSet Lexicon (Weighted Scoring + Negation Handling)
   + Validasi Manual oleh 3 Anotator Independen
   (Percentage Agreement ≥ 90%, Fleiss' Kappa ≥ 0,70)
         │
         ▼
③ Dataset Berlabel (2.561 komentar valid)
         │
         ▼
④ Ekstraksi Fitur: TF-IDF Bigram (8.000 fitur, sublinear_tf=True)
         │
         ▼
⑤ Split Data (80:20, Stratified)
         │
         ▼
⑥ Perbandingan 4 Varian Model SVM + GridSearchCV 5-Fold
   [1] SVM-RBF Baseline (tanpa SMOTE)         ← Model terbaik
   [2] SVM-RBF + SMOTE
   [3] LinearSVC Baseline (tanpa SMOTE)
   [4] LinearSVC + SMOTE
         │
         ▼
⑦ Evaluasi (Confusion Matrix: Accuracy, Precision, Recall, F1-Score)
   + Analisis Misklasifikasi
   + Perbandingan dengan Penelitian Terdahulu
         │
         ▼
⑧ Implementasi Aplikasi Web "Sentimenijazah"
   (Backend: FastAPI / Google Cloud Run — Frontend: React / Vercel)
```

### Teknik dan Tools yang Digunakan

| Aspek | Detail |
|-------|--------|
| **Bahasa Pemrograman** | Python (Google Colaboratory) |
| **Pengumpulan Data** | YouTube Data API v3 — Purposive Sampling, Controlled Proportional Sampling |
| **Preprocessing** | 8 tahap: Cleansing, Case Folding, Language Filter (`langdetect`), Normalisasi Slang (Kamus Alay ±4.331 entri), Stopword Removal (`Sastrawi`), Stemming (`Sastrawi`), Hapus Duplikat, Tokenisasi |
| **Pelabelan** | Semi-automatic labelling: InSet Lexicon (Fachrina & Zulkarnain, 2017) + Negation Handling + Validasi 3 Anotator Independen |
| **Uji Reliabilitas** | Percentage Agreement (PA ≥ 90%), Cohen's Kappa, Fleiss' Kappa (κ ≥ 0,70) |
| **Ekstraksi Fitur** | TF-IDF Bigram `(1,2)`, `max_features=8.000`, `sublinear_tf=True` |
| **Klasifikasi** | SVM — kernel RBF (`SVC`) dan Linear (`LinearSVC`) |
| **Optimasi Hyperparameter** | GridSearchCV 5-Fold — C={0.1, 1, 10, 100}, γ={scale, 0.1, 0.01, 0.001} untuk RBF; C={0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0} untuk Linear |
| **Penanganan Imbalanced** | SMOTE (`k_neighbors=3`) — diterapkan hanya pada data latih |
| **Evaluasi** | Confusion Matrix: Accuracy, Precision, Recall, F1-Score (Weighted) |
| **Aplikasi Web** | Backend: FastAPI (Google Cloud Run/Docker) — Frontend: React + Vite + Recharts (Vercel) |

---

## 📊 Dataset

### Statistik Data

| Keterangan | Jumlah |
|------------|--------|
| Total komentar mentah hasil *scraping* | 2.783 |
| Setelah preprocessing (data bersih) | 2.561 |
| Kelas **Negatif** | 1.711 (66,8%) |
| Kelas **Positif** | 576 (22,5%) |
| Kelas **Netral** | 274 (10,7%) |
| Data latih (80%) | 2.048 |
| Data uji (20%) | 513 |

### Sumber Video (11 Video dari 8 Kanal Berita Nasional)

| Kategori | Channel | Video |
|----------|---------|-------|
| **Pro** | Metro TV | Tunjukkan Ijazah Jokowi yang Diteliti Labfor, Andi Azman: Ini Asli |
| **Pro** | Official iNews | FULL Ijazah Asli Jokowi Muncul, Roy Suryo CS Akan Mendekam di Penjara? |
| **Pro** | Official iNews | Membongkar Sosok 'Bohir' di Balik Kasus Ijazah Jokowi |
| **Pro** | Official iNews | Membongkar Uang Besar di Balik Kasus Ijazah Jokowi, Siapa? |
| **Pro** | Kompas TV Jawa Timur | Jawab Polda Metro Jaya Ditanya Ketua Sidang KIP soal Arsip Ijazah Jokowi |
| **Netral** | Indonesia Lawyers Club | IJAZAH JOKOWI: POLEMIK TANPA AKHIR |
| **Kontra** | Forum Keadilan TV | AHMAD KHOZINUDIN: JAKSA AKAN HENTIKAN KASUS IJAZAH JOKOWI |
| **Kontra** | tvOneNews | Advokasi Anti Kriminalisasi: Pro-Kontra Ijazah Asli atau Palsu Hal Wajar |
| **Kontra** | tvOneNews | Ada 'Orang Besar' di Balik Kasus Ijazah Jokowi? |
| **Kontra** | Tribun Jatim | SEMPAT BERSITEGANG! Momen Massa Pro & Kontra DEBAT PANAS Soal Ijazah Palsu Jokowi |
| **Kontra** | KOMPAS TV | [FULL] Ijazah Jokowi Asli atau Palsu: Bagaimana Tanggapan Publik |

### Uji Reliabilitas Pelabelan

| Metrik | Nilai | Keterangan |
|--------|-------|------------|
| Percentage Agreement (rata-rata) | **92,00%** | Melampaui target ≥ 90% |
| PA — Anotator 1 & 2 | 96,00% | |
| PA — Anotator 1 & 3 | 92,00% | |
| PA — Anotator 2 & 3 | 88,00% | |
| Fleiss' Kappa | **0,8635** | Kategori "Almost Perfect Agreement" (Landis & Koch, 1977) |

---

## 🏆 Hasil Eksperimen

### Perbandingan 4 Varian Model SVM

> **Catatan:** Istilah "Baseline" mengacu pada model yang dioptimasi GridSearchCV namun **tanpa** penerapan SMOTE (dilatih pada distribusi data asli). Keempat model sama-sama dioptimasi menggunakan GridSearchCV.

| Model | Akurasi | Presisi | Recall | F1-Score | Best Params |
|-------|---------|---------|--------|----------|-------------|
| **SVM-RBF (Baseline)** ✅ | **75,24%** | **72,58%** | **75,24%** | **73,46%** | `C=10, γ=0.1` |
| SVM-RBF + SMOTE | 73,68% | 72,79% | 73,68% | 68,16% | `C=10, γ=scale` |
| LinearSVC (Baseline) | 75,24% | 72,15% | 75,24% | 72,90% | `C=0.5` |
| LinearSVC + SMOTE | 72,32% | 70,00% | 72,32% | 70,86% | `C=5.0` |

> 🏆 **Model Terbaik:** SVM-RBF (Baseline) — Akurasi **75,24%**, F1-Score **73,46%**

### Classification Report — Model Terbaik (SVM-RBF Baseline)

```
              precision    recall  f1-score   support

     Negatif       0.81      0.91      0.86       343
      Netral       0.29      0.18      0.22        55
     Positif       0.67      0.56      0.61       115

    accuracy                           0.75       513
   macro avg       0.59      0.55      0.56       513
weighted avg       0.73      0.75      0.73       513
```

### Temuan Penting: Dampak SMOTE

Penerapan SMOTE **justru menurunkan** performa model pada data uji, meskipun skor cross-validation (CV F1-Score) pada data latih meningkat drastis:
- SVM-RBF: CV F1 meningkat 68,21% → 95,27%, tetapi F1-Score data uji **turun** 73,46% → 68,16%
- LinearSVC: CV F1 meningkat 69,07% → 93,14%, tetapi F1-Score data uji **turun** 72,90% → 70,86%

Fenomena ini merupakan indikasi kuat terjadinya **overfitting** akibat data sintetis SMOTE.

### Analisis Misklasifikasi

Dari 513 data uji, **127 data (24,76%)** mengalami kesalahan klasifikasi. Tiga faktor utama penyebab misklasifikasi:
1. **Sarkasme dan ironi** — tidak dapat dikenali oleh pendekatan TF-IDF konvensional
2. **Keterbatasan normalisasi slang** — kata informal yang tidak tercakup dalam Kamus Alay
3. **Ambiguitas konteks kalimat pendek** — kehilangan informasi akibat stopword removal dan stemming

---

## 📁 Struktur Repository

```
Bahan_Skripsi/
│
├── 📂 Skreaping Data/                  ← Tahap 1: Pengumpulan Data
│   ├── crawling_youtube_revisi_final.ipynb      # Notebook crawling YouTube API v3
│   ├── kode_data_mentah_statistik.py            # Script statistik deskriptif data
│   ├── dataset_komentar_youtube.csv             # Dataset mentah (2.783 komentar)
│   ├── gambar_4_1_data_mentah.png               # Gambar 4.1 — Contoh data mentah
│   ├── gambar_4_3_histogram_token.png            # Gambar 4.3 — Distribusi jumlah token
│   └── statik deskripsi data.jpg                # Statistik deskriptif
│
├── 📂 Preprosesing Data/               ← Tahap 2: Text Preprocessing (8 tahap)
│   ├── preprocessing_sentimen_ijazah_revisi_final.ipynb  # Notebook preprocessing
│   ├── kode_before_after_preprocessing.py       # Script visualisasi before/after
│   ├── dataset_preprocessed.csv                 # Dataset setelah preprocessing (2.561)
│   └── gambar_4_2_before_after_preprocessing.png # Gambar 4.2 — Hasil preprocessing
│
├── 📂 Pelabelan/                       ← Tahap 3: Pelabelan & Validasi Anotator
│   ├── pelabelan_v1_final.ipynb                 # Notebook 1 — Pelabelan otomatis InSet Lexicon
│   ├── notebook2_percentage_agreement_finalisasi (1).ipynb  # Notebook 2 — Uji Pakar & Finalisasi
│   ├── anotator_1.xlsx                          # Hasil anotasi — Anotator 1 (50 sampel)
│   ├── anotator_2.xlsx                          # Hasil anotasi — Anotator 2 (50 sampel)
│   ├── anotator_3.xlsx                          # Hasil anotasi — Anotator 3 (50 sampel)
│   ├── dataset_berlabel.csv                     # Dataset berlabel final (2.561)
│   ├── dataset_label_otomatis.csv               # Dataset hasil pelabelan otomatis
│   ├── distribusi_label_final_penuh.png         # Gambar 4.4 — Distribusi label sentimen
│   ├── distribusi_label_final_sampel.png        # Distribusi label sampel
│   └── percentage_agreement.png                 # Gambar 4.5 — Hasil uji Percentage Agreement
│
├── 📂 Final/                           ← Tahap 4: Klasifikasi SVM & Evaluasi
│   ├── analisis_sentimen_svm_revisi.ipynb       # Notebook utama — 4 varian SVM + GridSearchCV
│   ├── model_terbaik_final.pkl                  # Model terbaik (SVM-RBF, C=10, γ=0.1)
│   ├── tfidf_vectorizer_final.pkl               # TF-IDF Vectorizer (8.000 fitur bigram)
│   ├── perbandingan_model_svm.csv               # Tabel 4.5 — Perbandingan 4 model
│   ├── ringkasan_semua_model.csv                # Ringkasan lengkap + best params
│   ├── data_misklasifikasi_final.csv            # Data misklasifikasi (127 data)
│   ├── confusion_matrix_final.png               # Gambar 4.10 — Confusion matrix model terbaik
│   ├── perbandingan_varian_svm.png              # Gambar 4.9 — Grafik perbandingan model
│   ├── perbandingan_terdahulu_final.png         # Gambar 4.23 — Perbandingan penelitian terdahulu
│   ├── pola_misklasifikasi.png                  # Gambar 4.22 — Pola misklasifikasi
│   └── HASIL GRID SEARCH 16 KOMBINASI C × γ (Kernel RBF).jpg  # Tabel 4.3 — Heatmap Grid Search
│
└── README.md                           ← File ini
```

---

## ⚙️ Cara Menjalankan

### Prasyarat

- **Python 3.8+**
- **Google Colab** (direkomendasikan — semua notebook dirancang untuk Colab)
- **YouTube Data API Key** (hanya untuk tahap scraping)

### Instalasi Library

```bash
# Library utama
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# Preprocessing
pip install PySastrawi langdetect requests

# Utilitas
pip install openpyxl joblib

# Scraping (jika ingin mengulang pengumpulan data)
pip install google-api-python-client
```

### Urutan Eksekusi Notebook

| Urutan | Notebook | Folder | Keterangan |
|:------:|----------|--------|------------|
| 1 | `crawling_youtube_revisi_final.ipynb` | `Skreaping Data/` | Crawling komentar YouTube (memerlukan API Key) |
| 2 | `preprocessing_sentimen_ijazah_revisi_final.ipynb` | `Preprosesing Data/` | 8 tahap text preprocessing |
| 3 | `pelabelan_v1_final.ipynb` | `Pelabelan/` | Pelabelan otomatis InSet Lexicon + ekspor file anotator |
| 4 | `notebook2_percentage_agreement_finalisasi (1).ipynb` | `Pelabelan/` | Validasi Percentage Agreement + finalisasi label |
| 5 | `analisis_sentimen_svm_revisi.ipynb` | `Final/` | Klasifikasi 4 varian SVM + GridSearchCV + evaluasi |

> **Catatan:** Setiap notebook dirancang untuk berjalan di **Google Colab** dengan file dataset dimuat dari Google Drive. Jika menjalankan secara lokal, sesuaikan path file (`NAMA_FILE`) pada setiap notebook.

---

## ⚠️ Catatan Revisi: Perbaikan Data Leakage

Versi sebelumnya dari model menggunakan fitur numerik InSet Lexicon (`skor_total`, `skor_positif`, `skor_negatif`, `n_kata_pos`, `n_kata_neg`) sebagai fitur tambahan. Hal ini menyebabkan **data leakage** karena `label_final` dibentuk dari aturan berbasis `skor_total` yang sama — aturan sederhana `skor > 0 → Positif` mencapai 99,2% kesesuaian dengan label. Model tidak belajar dari teks, melainkan "membaca ulang" label melalui fitur skor.

**Revisi ini:** seluruh model menggunakan **TF-IDF Bigram saja** sebagai fitur, tanpa fitur InSet. Hasilnya valid, *reproducible*, dan dapat dipertanggungjawabkan secara ilmiah.

---

## 📚 Referensi Utama

| Referensi | Kegunaan |
|-----------|----------|
| Fachrina, W. O., & Zulkarnain (2017). *InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs*. ICACSIS 2017. [GitHub](https://github.com/fajri91/InSet) | Kamus leksikon sentimen bahasa Indonesia untuk pelabelan otomatis |
| Salsabila, N. A., dkk. (2018). *Colloquial Indonesian Lexicon*. IALP 2018. [DOI](https://doi.org/10.1109/IALP.2018.8629151) | Kamus Alay (±4.331 entri) untuk normalisasi slang |
| Chong, K., & Shah, N. (2022). *Comparison of Naive Bayes and SVM Classification in Grid-Search Hyperparameter Tuned...* IJACSA. | Efektivitas Grid Search pada SVM |
| Saputra, R., dkk. (2025). *Normalization of Slang Words Using Levenshtein Distance...* | Urgensi normalisasi slang pada analisis sentimen |
| Purwandari, T., dkk. (2024). *Mapping Public Sentiment on the 2024 Presidential Candidate Debate...* | SVM vs Naive Bayes pada sentimen politik YouTube |
| Nandini, R., & Rahardi, M. (2025). *Sentiment Analysis of Public Policy Using SVM and Grid Search...* | SVM + GridSearchCV mencapai akurasi 96,08% |
| PySastrawi — [GitHub](https://github.com/har07/PySastrawi) | Library stemming & stopword removal bahasa Indonesia |

---

## 🌐 Aplikasi Web

Model terbaik telah diimplementasikan ke dalam aplikasi web interaktif **"Sentimenijazah"** dengan 7 halaman: Overview, Metodologi, Prediksi Real-Time, Sentimen Per Video, Evaluasi Model, Perbandingan Penelitian Terdahulu, dan Tentang Penelitian.

- **Backend:** FastAPI (Python) — deploy via Google Cloud Run (Docker)
- **Frontend:** React + Vite + Recharts — deploy via Vercel

---

## 📄 Lisensi

Repository ini dibuat untuk keperluan akademis (skripsi). Seluruh kode dan dataset dapat digunakan untuk keperluan pendidikan dan penelitian dengan tetap mencantumkan sumber.

---

## 👤 Kontak

**M. Reno Hidayat**  
Program Studi Informatika — Fakultas Teknologi Informasi  
Universitas Sebelas April Sumedang  
NIM: 220660121005
