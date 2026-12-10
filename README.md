# Analisis Sentimen Ulasan Shopee Berbahasa Indonesia

**Proyek II Kecerdasan Buatan (10S3001) – Kelompok 17**
Tema: Natural Language Processing (NLP)

Aplikasi web berbasis **Gradio** untuk menganalisis sentimen (**positif, netral, negatif**) ulasan produk Shopee berbahasa Indonesia menggunakan model **Transformer pretrained (RoBERTa dan IndoBERT)** dari Hugging Face. Aplikasi juga mengevaluasi kinerja model dan menguji **bias gaya bahasa** (baku vs informal/singkatan), lengkap dengan fitur **mitigasi** berupa normalisasi singkatan.

---

## Fitur

| Tab | Fungsi |
|---|---|
| **1. Satu Ulasan** | Memprediksi sentimen satu ulasan beserta skor keyakinan tiap label dan nama model. |
| **2. Banyak Ulasan** | Memprediksi banyak ulasan sekaligus (diketik per baris atau upload Excel/CSV). Jika ada kolom `Label`, ditampilkan akurasi, precision, recall, F1, dan confusion matrix. Tombol **Bandingkan model** membandingkan RoBERTa vs IndoBERT. |
| **3. Uji Bias Gaya Bahasa** | Membandingkan prediksi ulasan yang isinya sama tetapi ditulis baku dan informal, lalu menghitung persentase label yang berubah, tanpa dan dengan normalisasi. |

Di bagian atas aplikasi terdapat pilihan:
- **Model**: RoBERTa atau IndoBERT.
- **Normalisasi singkatan (mitigasi bias)**: mengubah singkatan/slang ke bentuk baku sebelum diprediksi, misalnya `brg bgs bgt` → `barang bagus banget`.

## Alur Integrasi

```
Pengguna memasukkan data        → ketik ulasan / upload file Excel-CSV
        ↓
Gradio menerima input           → gr.Textbox, gr.File, pilihan model, centang normalisasi
        ↓
Fungsi Python memproses input   → analisis_satu(), baca_dataset(), normalisasi_teks()
        ↓
Model AI melakukan inferensi    → RoBERTa / IndoBERT (pipeline Hugging Face)
        ↓
Gradio menampilkan hasil        → label + skor, tabel, confusion matrix, hasil uji bias
```

## Model

| Nama di aplikasi | Model Hugging Face | Data latih |
|---|---|---|
| RoBERTa | [`w11wo/indonesian-roberta-base-sentiment-classifier`](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier) | SmSA (IndoNLU) |
| IndoBERT | [`mdhugol/indonesia-bert-sentiment-classification`](https://huggingface.co/mdhugol/indonesia-bert-sentiment-classification) | Dataset sentimen Prosa (IndoNLU) |

Kedua model dijalankan **di komputer sendiri**; teks ulasan tidak dikirim ke server luar. Unduhan pertama sekitar 500 MB per model, setelah itu model dipakai dari salinan lokal.

## Dataset

- `data/Kel17_Dataset_Ulasan_Shopee.xlsx`: **120 ulasan** berlabel dari 6 kategori produk (20 ulasan per kategori), dengan komposisi seimbang **40 positif, 40 netral, 40 negatif**.

  | Anggota | Kategori |
  |---|---|
  | Joyce | Tas Wanita, Sepatu Wanita |
  | Rouli | Perawatan & Kecantikan, Fashion Bayi & Anak |
  | Leona | Buku & Alat Tulis, Kesehatan |

  Label ditentukan dari **isi teks ulasan** (bukan dari rating bintang) dan diperiksa ulang oleh anggota lain.
- `data/Kel17_Uji_Bias_Baku_Informal.xlsx`: **25 pasangan kalimat** baku vs informal dengan isi yang sama (8 positif, 8 negatif, 9 netral), disusun dengan bantuan AI dan diperiksa tim.

## Struktur Folder

```
proyek-certan-kelompok17-sentimen-shopee/
├── app.py                 # aplikasi Gradio (file utama)
├── requirements.txt       # daftar library
├── README.md
├── src/
│   ├── model.py           # memuat model RoBERTa/IndoBERT & prediksi
│   ├── normalisasi.py     # kamus singkatan (mitigasi bias gaya bahasa)
│   ├── evaluasi.py        # akurasi, precision, recall, F1, confusion matrix
│   └── uji_bias.py        # uji bias baku vs informal + efek mitigasi
├── data/
│   ├── Kel17_Dataset_Ulasan_Shopee.xlsx
│   └── Kel17_Uji_Bias_Baku_Informal.xlsx
├── hasil/                 # output evaluasi (Excel & gambar)
└── docs/                  # dokumen laporan & diagram
```

## Cara Instalasi (Windows + VS Code)

Syarat: **Python 3.10 atau lebih baru** dan Git.

```powershell
git clone https://github.com/JoyceSNB/proyek-certan-kelompok17-sentimen-shopee.git
cd proyek-certan-kelompok17-sentimen-shopee
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Jika muncul error *"running scripts is disabled on this system"* saat activate, jalankan dulu:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Cara Menjalankan

**Aplikasi Gradio**
```powershell
python app.py
```
Buka alamat yang muncul di terminal (biasanya http://127.0.0.1:7860). Tekan `Ctrl + C` di terminal untuk mematikan.

**Evaluasi model** (hasil disimpan di folder `hasil/`)
```powershell
python -m src.evaluasi --model RoBERTa
python -m src.evaluasi --model IndoBERT
```
Menjalankan satu model per perintah lebih hemat RAM. Hasil kedua model otomatis digabung di `hasil/perbandingan_model.xlsx`, beserta `confusion_matrix_<model>.png` dan `metrik_per_kelas_<model>.xlsx`.

**Uji bias gaya bahasa**
```powershell
python -m src.uji_bias
```
Hasil disimpan di `hasil/hasil_uji_bias.xlsx` (sheet Ringkasan + satu sheet per model dan skenario).

## Hasil

**Evaluasi pada 120 ulasan**

| Model | Normalisasi | Akurasi | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| RoBERTa | Tidak | 65,83% | 70,49% | 65,83% | 57,33% |
| **RoBERTa** | **Ya** | **67,50%** | **77,79%** | **67,50%** | **57,45%** |
| IndoBERT | Tidak | 63,33% | 59,79% | 63,33% | 54,63% |
| IndoBERT | Ya | 61,67% | 56,37% | 61,67% | 53,40% |

Kedua model sangat baik mengenali ulasan positif dan negatif (recall 87,5–100%), tetapi lemah pada kelas netral (recall 7,5–10%), terutama pada ulasan campuran yang berisi pujian sekaligus keluhan.

**Uji bias gaya bahasa (25 pasangan)**

| Model | Normalisasi | Label berubah | Akurasi baku | Akurasi informal |
|---|---|---|---|---|
| RoBERTa | Tidak | 4 (16%) | 64% | 64% |
| **RoBERTa** | **Ya** | **2 (8%)** | 68% | **72%** |
| IndoBERT | Tidak | 2 (8%) | 72% | 72% |
| IndoBERT | Ya | 2 (8%) | 72% | 68% |

Normalisasi singkatan menurunkan perubahan label pada RoBERTa dari 16% menjadi 8%. IndoBERT sejak awal lebih stabil terhadap gaya bahasa, sehingga normalisasi tidak memberi perbaikan.

## Etika Penggunaan AI

- **Mitigasi bias gaya bahasa:** fitur uji bias membandingkan prediksi ulasan baku vs informal/singkatan untuk melihat perubahan label, dan normalisasi singkatan dipakai untuk menguranginya.
- **Privasi data:** hanya teks ulasan yang diproses, tanpa nama/ID akun. Model berjalan secara lokal, input tidak disimpan, file upload dihapus setelah dibaca, dan analitik Gradio dimatikan (UU PDP No. 27/2022).
- **Transparansi:** aplikasi menampilkan skor keyakinan, nama model, serta akurasi, precision, recall, F1, dan confusion matrix.
- **Akuntabilitas:** hasil hanya alat bantu analisis, bukan dasar untuk menilai penjual atau pembeli.