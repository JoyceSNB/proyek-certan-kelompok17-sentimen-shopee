# Analisis Sentimen Ulasan Shopee Berbahasa Indonesia

**Proyek II Kecerdasan Buatan (10S3001) – Kelompok 17**
Tema: Natural Language Processing (NLP)

Aplikasi web berbasis **Gradio** untuk menganalisis sentimen (**positif, netral, negatif**) ulasan produk Shopee berbahasa Indonesia menggunakan model **Transformer pretrained (RoBERTa dan IndoBERT)** dari Hugging Face. Aplikasi juga mengevaluasi kinerja model dan menguji **bias gaya bahasa** (baku vs informal/singkatan), dilengkapi fitur normalisasi singkatan sebagai mitigasi.

---

## Fitur

| Tab | Fungsi |
|---|---|
| **Satu Ulasan** | Memprediksi sentimen satu ulasan beserta skor keyakinan dan nama model. |
| **Banyak Ulasan** | Memprediksi banyak ulasan sekaligus (diketik per baris atau upload Excel/CSV). Jika ada kolom `Label`, ditampilkan akurasi, precision, recall, F1, dan confusion matrix. Tersedia juga perbandingan RoBERTa vs IndoBERT. |
| **Uji Bias Gaya Bahasa** | Membandingkan prediksi ulasan yang isinya sama tetapi ditulis baku dan informal, lalu menghitung persentase label yang berubah, tanpa dan dengan normalisasi. |

Di bagian atas aplikasi terdapat pilihan **model** (RoBERTa / IndoBERT) dan **normalisasi singkatan**, misalnya `brg bgs bgt` → `barang bagus banget`.

## Alur Integrasi

```
Pengguna memasukkan data        → ketik ulasan / upload file Excel-CSV
        ↓
Gradio menerima input           → textbox, upload file, pilihan model, centang normalisasi
        ↓
Fungsi Python memproses input   → baca data, normalisasi singkatan (opsional)
        ↓
Model AI melakukan inferensi    → RoBERTa / IndoBERT (Hugging Face Transformers)
        ↓
Gradio menampilkan hasil        → label + skor, tabel, confusion matrix, hasil uji bias
```

## Model

| Nama di aplikasi | Model Hugging Face |
|---|---|
| RoBERTa | [`w11wo/indonesian-roberta-base-sentiment-classifier`](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier) |
| IndoBERT | [`mdhugol/indonesia-bert-sentiment-classification`](https://huggingface.co/mdhugol/indonesia-bert-sentiment-classification) |

Kedua model dijalankan di komputer sendiri, sehingga teks ulasan tidak dikirim ke server luar.

## Dataset

- `data/Kel17_Dataset_Ulasan_Shopee.xlsx`: **120 ulasan** Shopee berlabel dari 6 kategori produk, dengan komposisi seimbang **40 positif, 40 netral, 40 negatif**.
- `data/Kel17_Uji_Bias_Baku_Informal.xlsx`: **25 pasangan kalimat** baku vs informal dengan isi yang sama, untuk uji bias gaya bahasa.

## Struktur Folder

```
proyek-certan-kelompok17-sentimen-shopee/
├── app.py                 # aplikasi Gradio (file utama)
├── requirements.txt       # daftar library
├── README.md
├── src/
│   ├── model.py           # memuat model & prediksi
│   ├── normalisasi.py     # kamus singkatan (mitigasi bias gaya bahasa)
│   ├── evaluasi.py        # akurasi, precision, recall, F1, confusion matrix
│   └── uji_bias.py        # uji bias baku vs informal
├── data/                  # dataset ulasan & pasangan uji bias
├── hasil/                 # output evaluasi (Excel & gambar)
└── docs/                  # dokumen laporan & diagram
```

## Cara Menjalankan

### 1. Persiapan
- Python **3.10 atau lebih baru** ([python.org](https://www.python.org/downloads/)). Saat instalasi di Windows, centang **Add Python to PATH**.
- Git ([git-scm.com](https://git-scm.com/downloads)).
- Koneksi internet saat pertama kali menjalankan (untuk mengunduh library dan model).

### 2. Unduh proyek
```powershell
git clone https://github.com/JoyceSNB/proyek-certan-kelompok17-sentimen-shopee.git
cd proyek-certan-kelompok17-sentimen-shopee
```

### 3. Buat dan aktifkan virtual environment
**Windows (PowerShell / terminal VS Code)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
Jika muncul error *"running scripts is disabled on this system"*, jalankan sekali perintah berikut lalu ulangi activate:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Jika berhasil, muncul tulisan `(.venv)` di awal baris terminal.

### 4. Instal library
```powershell
python -m pip install -r requirements.txt
```
Proses ini memakan waktu beberapa menit karena mengunduh PyTorch dan Transformers.

### 5. Jalankan aplikasi
```powershell
python app.py
```
Buka alamat yang muncul di terminal (biasanya **http://127.0.0.1:7860**) di browser.

> Saat pertama kali menganalisis, model diunduh otomatis dari Hugging Face (sekitar 500 MB per model). Setelah itu model disimpan di komputer dan tidak perlu diunduh lagi.

Untuk mematikan aplikasi, tekan `Ctrl + C` di terminal.

### 6. Menjalankan evaluasi dan uji bias (opsional)
Hasil disimpan otomatis di folder `hasil/`.
```powershell
python -m src.evaluasi --model RoBERTa
python -m src.evaluasi --model IndoBERT
python -m src.uji_bias
```

### Cara memakai aplikasi
1. Pilih **model** dan centang **normalisasi singkatan** jika ingin.
2. **Satu Ulasan**: ketik ulasan, klik **Analisis**.
3. **Banyak Ulasan**: ketik beberapa ulasan (satu per baris) atau upload file `.xlsx`/`.csv` berkolom `Teks Ulasan`, atau klik **Evaluasi dataset kelompok**.
4. **Uji Bias Gaya Bahasa**: isi versi baku dan informal, klik **Bandingkan**, atau klik **Jalankan uji bias** untuk menguji semua pasangan sekaligus.

## Hasil

**Evaluasi pada 120 ulasan**

| Model | Normalisasi | Akurasi | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| RoBERTa | Tidak | 65,83% | 70,49% | 65,83% | 57,33% |
| RoBERTa | Ya | 67,50% | 77,79% | 67,50% | 57,45% |
| IndoBERT | Tidak | 63,33% | 59,79% | 63,33% | 54,63% |
| IndoBERT | Ya | 61,67% | 56,37% | 61,67% | 53,40% |

**Uji bias gaya bahasa (25 pasangan)**

| Model | Normalisasi | Label berubah | Akurasi baku | Akurasi informal |
|---|---|---|---|---|
| RoBERTa | Tidak | 4 (16%) | 64% | 64% |
| RoBERTa | Ya | 2 (8%) | 68% | 72% |
| IndoBERT | Tidak | 2 (8%) | 72% | 72% |
| IndoBERT | Ya | 2 (8%) | 72% | 68% |

## Etika Penggunaan AI

- **Bias gaya bahasa:** diuji dengan membandingkan ulasan baku vs informal, dan dikurangi dengan normalisasi singkatan.
- **Privasi:** hanya teks ulasan yang diproses, tanpa nama/ID akun; input tidak disimpan (UU PDP No. 27/2022).
- **Transparansi:** menampilkan skor keyakinan, nama model, dan metrik evaluasi.
- **Akuntabilitas:** hasil hanya alat bantu analisis, bukan dasar menilai penjual atau pembeli.r