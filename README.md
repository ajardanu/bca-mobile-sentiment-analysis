# Analisis Sentimen Ulasan Aplikasi BCA Mobile (Google Play Store)

**Author:** Muhammad Ajar Danu Wiratama ([GitHub: @ajardanu](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fajardanu))  
**Domain:** Retail Banking / Indonesian NLP & Sentiment Analytics  
**Pipeline:** Web Scraping (`google-play-scraper`) -> Indonesian NLP Preprocessing -> Lexicon Labeling (3 Kelas) -> TF-IDF -> Logistic Regression, SVM (SMOTE), & Deep Learning MLP

---

## Ringkasan Proyek

Proyek ini membangun alur *end-to-end Natural Language Processing (NLP)* untuk menganalisis sentimen pengguna aplikasi **BCA Mobile** (`com.bca`) di Google Play Store Indonesia:

1. **Pengumpulan Data (`01_scraping_bca_mobile.ipynb`)**: *Scraping* mandiri ulasan berbahasa Indonesia menggunakan `google-play-scraper` (`lang='id'`, `country='id'`, `Sort.MOST_RELEVANT`), menghasilkan `20.000` ulasan mentah (`19.995` ulasan unik setelah deduplikasi).
2. **Preprocessing & Pelabelan (`02_sentiment_modeling_bca_mobile.ipynb`)**: Pembersihan teks (*regex*), *casefolding*, normalisasi *slangwords* Indonesia, tokenisasi NLTK, penghapusan *stopwords*, serta pelabelan otomatis 3 kelas berbasis kamus *lexicon* Bahasa Indonesia (`positive`: `12.169` / `60,9%`, `negative`: `6.786` / `33,9%`, `neutral`: `1.040` / `5,2%`).
3. **Pemodelan & Evaluasi**: Ekstraksi fitur TF-IDF (`1.640` fitur dengan `min_df=17`, `max_df=0.8`) dan perbandingan 3 algoritma klasifikasi pada rasio *train-test split* `80:20`.

## Struktur Repositori yang Direkomendasikan

```text
bca-mobile-sentiment-analysis/
├── notebooks/
│   ├── 01_scraping_bca_mobile.ipynb
│   └── 02_sentiment_modeling_bca_mobile.ipynb
├── data/
│   └── ulasan_bca_mobile.csv
├── requirements.txt
└── README.md
```

## Ringkasan Performa Model

| Model | Penanganan Imbalance | Accuracy Training | Accuracy Testing | Catatan |
| :--- | :--- | :---: | :---: | :--- |
| **Logistic Regression (Terpilih)** | Default | `91,00%` | **`88,90%`** | Akurasi uji tertinggi & gap *overfitting* paling kecil (`2,10%`) |
| Deep Learning MLP (256-128-64) | `class_weight='balanced'` | `96,69%` | `86,70%` | *EarlyStopping* berhenti di epoch 28 (`val_loss` terbaik) |
| SVM (Kernel RBF, `C=0.5`) | SMOTE (`9.743` / kelas) | `95,25%` | `85,25%` | Selisih latih–uji terbesar (`10,00%`) |

## Limitations & Future Work (Audit Metodologi)

Sebagai bentuk dokumentasi *data science* yang transparan, beberapa keterbatasan teknis pada baseline *v1* dicatat untuk iterasi *v2*:

1. **Minor *Data Leakage* pada TF-IDF**: `TfidfVectorizer.fit_transform()` diterapkan pada seluruh `19.995` baris sebelum pembagian data latih dan uji. Pada *v2*, `fit_transform` akan dibatasi hanya pada `X_train` (di dalam scikit-learn `Pipeline`).
2. **Penghapusan Kata Negasi saat *Stopword Removal***: Daftar *stopwords* menghapus kata negasi penting (`tidak`, `gak`, `ga`, `bukan`), yang berpotensi mengubah makna ulasan komplain saat dinilai oleh kamus *lexicon*. Pada *v2*, kata negasi akan dipertahankan (*whitelist*).
3. **Metrik Evaluasi & Percabangan Inferensi 3 Kelas**: Evaluasi baseline baru menggunakan *Accuracy* (belum menyertakan *Macro F1-Score* dan *Confusion Matrix* untuk kelas minoritas `neutral` sebesar `5,2%`), serta blok `if/else` inferensi perlu dilengkapi cabang `elif == 'neutral'`.
4. **Efisiensi Kode & Dependensi**: Menghapus kode tidak terpakai (`Word2Vec`, `stemmingText` tak terpanggil, `scikit-optimize`) dan meringkas `requirements.txt` dari hasil *dump* Colab (`500+` paket) ke daftar library inti.

## Cara Menjalankan

```bash
pip install -r requirements.txt
```

1. *(Opsional)* Jalankan `notebooks/01_scraping_bca_mobile.ipynb` untuk mengambil ulang ulasan terbaru BCA Mobile dari Google Play Store.
2. Jalankan `notebooks/02_sentiment_modeling_bca_mobile.ipynb` untuk menjalankan *preprocessing*, pelabelan *lexicon*, pelatihan 3 model, serta uji inferensi kalimat baru.
