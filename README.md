# Satria Data 2026 — Case 1: Klasifikasi Wacana MBG di Platform X

## Deskripsi Singkat

Source code ini merupakan solusi untuk Case 1 Satria Data 2026, yaitu membangun model **multiclass text classification** untuk mengklasifikasikan tweet tentang program **Makan Bergizi Gratis (MBG)** ke dalam 8 kelas: Anggaran, Distribusi, Ekonomi, Kualitas Pangan, Lainnya, Politik, Sasaran Penerima, dan Tata Kelola.

**Model**: IndoBERT-Large (indobenchmark/indobert-large-p2) dengan fine-tuning  
**Metrik**: Balanced Accuracy = **0.7317** (validasi)  
**Teknik**: Multi-seed Ensemble + Stochastic Weight Averaging (SWA) + Greedy Threshold Tuning

---

## Struktur File

```
.
├── gagitumainnyakocak.ipynb   # Notebook utama (pipeline lengkap)
├── case_1_labeled_data.xlsx   # Data latih (5.000 tweet berlabel) — dari panitia
├── case_1_text_to_predict.xlsx# Data uji (1.500 tweet) — dari panitia
├── case_1_template_sheet.xlsx # Template jawaban — dari panitia
└── README.md                  # Dokumentasi ini
```

---

## Kebutuhan Pustaka

```
torch>=2.0
transformers>=4.35
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
wordcloud>=1.9
openpyxl>=3.1
```

Install semua sekaligus:
```bash
pip install torch transformers scikit-learn pandas numpy matplotlib seaborn wordcloud openpyxl
```

Atau jika di Kaggle, jalankan di cell pertama:
```python
!pip install wordcloud openpyxl -q
```
*(torch, transformers, sklearn sudah tersedia di Kaggle)*

---

## Cara Menjalankan

### Di Kaggle (Direkomendasikan)

1. Buka Kaggle Notebook
2. Upload dataset ke Kaggle:
   - `case_1_labeled_data.xlsx`
   - `case_1_text_to_predict.xlsx`
   - `case_1_template_sheet.xlsx`
3. Upload `gagitumainnyakocak.ipynb`
4. Pastikan **GPU P100 aktif** (Settings → Accelerator → GPU P100)
5. Klik **Run All**
6. Tunggu ±50 menit hingga selesai
7. Download output `GaGituMainnyaKocak.xlsx`

### Urutan Eksekusi Notebook

| Cell | Tahap | Keterangan |
|------|-------|------------|
| 1 | Install & Import | Install library, import semua modul |
| 2 | Config | Hyperparameter dan setting model |
| 3 | Pembacaan Dataset | Load data latih & uji dari xlsx |
| 4 | Prapemrosesan | Cleaning teks, normalisasi slang, label encoding |
| 5 | EDA & Visualisasi | Distribusi kelas, panjang teks, word cloud |
| 6 | Dataset & Loss | MBGDataset, FocalLoss, definisi model |
| 7 | Training (Multi-seed) | Fine-tuning 3 seed + SWA per seed |
| 8 | Threshold Tuning | Greedy per-class threshold optimization |
| 9 | Evaluasi | Confusion matrix, classification report, BA |
| 10 | Inferensi & Ekspor | Ensemble prediksi → export `GaGituMainnyaKocak.xlsx` |

---

## Metodologi

### 1. Prapemrosesan Teks
- Case folding (lowercase)
- Hapus URL, mention (@), retweet (RT), tanda baca
- Normalisasi slang menggunakan **kamus manual** (disusun tanpa AI generatif)
- Contoh: `"gak"` → `"tidak"`, `"mbg"` → `"makan bergizi gratis"`

### 2. Ekstraksi Fitur — IndoBERT-Large
- Model: `indobenchmark/indobert-large-p2`
- Tokenisasi dengan `BertTokenizer`, max_length = 64 token
- Fine-tuning penuh dengan layer klasifikasi 8 kelas
- 4 layer pertama di-freeze untuk stabilitas

### 3. Pelatihan — Multi-seed Ensemble + SWA
- **3 seed berbeda** (42, 123, 2026) → masing-masing melatih model independen
- **Stochastic Weight Averaging (SWA)**: rata-rata weight dari epoch 3-5 untuk generalisasi lebih baik
- **Focal Loss** + label smoothing untuk menangani class imbalance
- **Early stopping** (patience=3) untuk mencegah overfitting
- **Cosine LR scheduler** dengan warmup

### 4. Post-hoc Threshold Tuning
- Tuning threshold per-kelas menggunakan validation set dari seed terbaik
- Optimasi greedy: cari threshold optimal tiap kelas pada rentang [0.3, 2.5]
- Meningkatkan BA sekitar +1% dibanding argmax biasa

### 5. Ensemble & Inferensi
- Logits dari 3 model di-rata-rata (mean ensemble)
- Apply threshold → argmax → decode label

---

## Hyperparameter

| Parameter | Nilai |
|-----------|-------|
| Model | indobenchmark/indobert-large-p2 |
| Max length | 64 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Epochs | 5 |
| Weight decay | 0.05 |
| Dropout | 0.3 |
| Warmup ratio | 0.15 |
| Frozen layers | 4 |
| SWA start epoch | 3 |
| Seeds | [42, 123, 2026] |

---

## Hasil

| Seed | Balanced Accuracy |
|------|------------------|
| 42   | 0.7075 |
| 123  | ~0.69  |
| 2026 | ~0.69  |
| **Setelah threshold tuning** | **0.7317** |

---

## Kepatuhan Terhadap Aturan Kompetisi

- ✅ Hanya menggunakan dataset yang disediakan panitia
- ✅ Label dihasilkan dari output model (bukan anotasi manual)
- ✅ Tidak menggunakan Generative AI / LLM untuk prediksi atau anotasi
- ✅ IndoBERT digunakan untuk fine-tuning (diperbolehkan sesuai rule e)
- ✅ Kamus slang disusun secara manual tanpa AI generatif
- ✅ Format output sesuai template panitia (.xlsx)
