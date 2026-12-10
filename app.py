import os

import gradio as gr
import pandas as pd

from src.evaluasi import (
    PATH_DATASET,
    baca_dataset,
    gambar_confusion_matrix,
    hitung_metrik,
    prediksi_dataframe,
    ringkasan_teks,
)
from src.model import LABEL_VALID, MODEL_DEFAULT, MODEL_TERSEDIA, nama_hf, prediksi
from src.uji_bias import PATH_UJI_BIAS, baca_pasangan, bandingkan, jalankan_semua

PILIHAN_MODEL = list(MODEL_TERSEDIA)
CATATAN_ETIKA = (
    "**Catatan penggunaan:** hasil ini hanya alat bantu analisis, bukan dasar untuk menilai "
    "penjual atau pembeli. Aplikasi hanya memproses teks ulasan, tidak meminta nama atau ID akun, "
    "dan tidak menyimpan input: teks diproses di komputer ini, dan file yang diupload dihapus "
    "setelah dibaca (UU PDP No. 27/2022). Model bisa keliru, terutama pada bahasa informal, "
    "singkatan, atau sarkasme."
)


def _hapus_upload(path_file):
    """Privasi: hapus salinan file upload dari folder sementara Gradio setelah dibaca."""
    if path_file and os.path.exists(path_file) and str(path_file) != str(PATH_DATASET) \
            and str(path_file) != str(PATH_UJI_BIAS):
        try:
            os.remove(path_file)
        except OSError:
            pass


# ---------- Tab 1: satu ulasan ----------
def analisis_satu(teks, model, normalisasi):
    if not teks or not teks.strip():
        raise gr.Error("Masukkan teks ulasan terlebih dahulu.")
    h = prediksi(teks, model=model, normalisasi=normalisasi)
    info = (
        f"**Sentimen:** {h['label'].upper()}  \n"
        f"**Skor keyakinan:** {h['keyakinan']:.2%}  \n"
        f"**Model:** {model} (`{nama_hf(model)}`)"
    )
    if normalisasi:
        info += f"  \n**Teks setelah normalisasi:** {h['teks_diproses']}"
    return h["skor"], info


# ---------- Tab 2: banyak ulasan ----------
def _hasil_banyak(df, model, normalisasi):
    df = prediksi_dataframe(df, model=model, normalisasi=normalisasi)
    kolom = [k for k in ["Teks Ulasan", "Label", "Prediksi", "Keyakinan", "Benar?"] if k in df.columns]
    tabel = df[kolom]

    jumlah = df["Prediksi"].value_counts().reindex(LABEL_VALID, fill_value=0)
    teks = "**Jumlah prediksi:** " + ", ".join(f"{k} {v}" for k, v in jumlah.items())

    gambar, tabel_kelas = None, None
    if "Label" in df.columns:
        berlabel = df[df["Label"].isin(LABEL_VALID)]
        if not berlabel.empty:
            m = hitung_metrik(berlabel["Label"], berlabel["Prediksi"])
            teks = ringkasan_teks(m, len(berlabel), model, normalisasi) + "  \n" + teks
            gambar = gambar_confusion_matrix(m["confusion_matrix"], f"Confusion Matrix - {model}")
            tabel_kelas = m["tabel_per_kelas"]
    return teks, tabel, tabel_kelas, gambar


def analisis_teks_banyak(teks, model, normalisasi):
    baris = [b.strip() for b in (teks or "").splitlines() if b.strip()]
    if not baris:
        raise gr.Error("Masukkan minimal satu ulasan (satu ulasan per baris).")
    return _hasil_banyak(pd.DataFrame({"Teks Ulasan": baris}), model, normalisasi)


def analisis_file(path_file, model, normalisasi):
    if not path_file:
        raise gr.Error("Upload file .xlsx atau .csv terlebih dahulu.")
    try:
        df = baca_dataset(path_file)
    except ValueError as e:
        raise gr.Error(str(e))
    finally:
        _hapus_upload(path_file)
    if df.empty:
        raise gr.Error("File tidak berisi ulasan.")
    return _hasil_banyak(df, model, normalisasi)


def evaluasi_dataset_kelompok(model, normalisasi):
    return _hasil_banyak(baca_dataset(PATH_DATASET), model, normalisasi)


def bandingkan_model():
    """Tabel perbandingan RoBERTa vs IndoBERT, tanpa dan dengan normalisasi."""
    df = baca_dataset(PATH_DATASET)
    df = df[df["Label"].isin(LABEL_VALID)]
    baris = []
    for model in PILIHAN_MODEL:
        for normalisasi in (False, True):
            h = prediksi_dataframe(df, model=model, normalisasi=normalisasi)
            m = hitung_metrik(h["Label"], h["Prediksi"])
            baris.append({
                "Model": model, "Normalisasi": "Ya" if normalisasi else "Tidak",
                "Akurasi": f"{m['akurasi']:.2%}", "Precision": f"{m['precision_macro']:.2%}",
                "Recall": f"{m['recall_macro']:.2%}", "F1": f"{m['f1_macro']:.2%}",
            })
    return pd.DataFrame(baris)


# ---------- Tab 3: uji bias gaya bahasa ----------
def uji_satu_pasang(baku, informal, model, normalisasi):
    if not (baku and baku.strip() and informal and informal.strip()):
        raise gr.Error("Isi kedua kolom: versi baku dan versi informal.")
    r = bandingkan([baku], [informal], model=model, normalisasi=normalisasi).iloc[0]
    status = "BERUBAH ⚠️" if r["Label Berubah?"] == "Ya" else "TETAP ✅"
    teks = (
        f"**Baku:** {r['Prediksi Baku']} ({r['Keyakinan Baku']:.2%})  \n"
        f"**Informal:** {r['Prediksi Informal']} ({r['Keyakinan Informal']:.2%})  \n"
        f"**Label:** {status}"
    )
    if normalisasi:
        teks += f"  \n**Informal setelah normalisasi:** {r['Informal setelah Normalisasi']}"
    return teks


def uji_file_bias(path_file, model):
    path = path_file or str(PATH_UJI_BIAS)
    try:
        df = baca_pasangan(path)
    except (ValueError, FileNotFoundError) as e:
        raise gr.Error(str(e))
    finally:
        if path_file:
            _hapus_upload(path_file)
    if df.empty:
        raise gr.Error("File tidak berisi pasangan kalimat.")

    tabel, skenario = jalankan_semua(df, [model])
    tanpa = tabel.iloc[0]
    dengan = tabel.iloc[1]
    teks = (
        f"**Model:** {model}  \n"
        f"**Tanpa normalisasi:** label berubah {tanpa['Label Berubah']} dari "
        f"{tanpa['Jumlah Pasangan']} ({tanpa['Persen Berubah']:.1%})  \n"
        f"**Dengan normalisasi (mitigasi):** label berubah {dengan['Label Berubah']} dari "
        f"{dengan['Jumlah Pasangan']} ({dengan['Persen Berubah']:.1%})"
    )
    selisih = tanpa["Persen Berubah"] - dengan["Persen Berubah"]
    if selisih > 0:
        teks += f"  \n➡️ Mitigasi menurunkan perubahan label sebesar {selisih * 100:.1f} poin persen."
    elif selisih < 0:
        teks += f"  \n➡️ Normalisasi justru menaikkan perubahan label sebesar {-selisih * 100:.1f} poin persen."
    else:
        teks += "  \n➡️ Normalisasi tidak mengubah persentase perubahan label."
    nama = list(skenario)
    return teks, skenario[nama[0]], skenario[nama[1]]


# ---------- Tampilan ----------
with gr.Blocks(title="Sentimen Ulasan Shopee - Kel 17", analytics_enabled=False,
               delete_cache=(600, 600)) as demo:
    gr.Markdown(
        "# Analisis Sentimen Ulasan Shopee Berbahasa Indonesia\n"
        "Klasifikasi **positif / netral / negatif** dengan model Transformer pretrained "
        "**RoBERTa** dan **IndoBERT** (Hugging Face)."
    )
    with gr.Row():
        pilih_model = gr.Dropdown(PILIHAN_MODEL, value=MODEL_DEFAULT, label="Model")
        pakai_normalisasi = gr.Checkbox(
            value=False, label="Normalisasi singkatan (mitigasi bias gaya bahasa)",
            info="Ubah singkatan/slang ke bentuk baku sebelum diprediksi, misalnya 'bgs bgt' → 'bagus banget'",
        )

    with gr.Tab("1. Satu Ulasan"):
        inp = gr.Textbox(label="Teks ulasan", lines=4,
                         placeholder="contoh: barangnya bagus bgt, pengiriman cepat")
        gr.Examples(
            ["Barangnya bagus banget, packing rapi, pengiriman cepat. Recommended!",
             "sptunya empuk bgt, dipake seharian ga lecet 😍",
             "Barang sesuai pesanan.",
             "bagus sih tp pengirimannya lama bgt",
             "brg rusak, chat ga dibales, kecewa bgt",
             "Saya kecewa, ukuran yang dikirim tidak sesuai dengan pesanan."],
            inp, label="Contoh ulasan (klik untuk mengisi)",
        )
        btn = gr.Button("Analisis", variant="primary")
        out_skor = gr.Label(label="Skor tiap label", num_top_classes=3)
        out_info = gr.Markdown()
        btn.click(analisis_satu, [inp, pilih_model, pakai_normalisasi], [out_skor, out_info])

    with gr.Tab("2. Banyak Ulasan"):
        gr.Markdown(
            "Ketik beberapa ulasan (satu per baris) **atau** upload file Excel/CSV dengan kolom "
            "`Teks Ulasan`. Jika ada kolom `Label`, akurasi, precision, recall, F1, dan confusion "
            "matrix akan dihitung."
        )
        with gr.Row():
            with gr.Column():
                inp_banyak = gr.Textbox(label="Ulasan (satu per baris)", lines=6)
                gr.Examples(
                    ["tasnya cantik, muat banyak barang\nsesuai pesanan\ntalinya putus baru 3 hari dipake\n"
                     "bagus tp pengirimannya lama\nserumnya cocok di kulitku, jerawat kempes\nmaskernya bau dan tipis bgt"],
                    inp_banyak, label="Contoh beberapa ulasan (klik untuk mengisi)",
                )
                btn_teks = gr.Button("Analisis teks", variant="primary")
            with gr.Column():
                inp_file = gr.File(label="Upload .xlsx / .csv", file_types=[".xlsx", ".csv"],
                                   type="filepath")
                btn_file = gr.Button("Analisis file", variant="primary")
                btn_dataset = gr.Button("Evaluasi dataset kelompok")
        out_ringkas = gr.Markdown()
        with gr.Row():
            out_kelas = gr.Dataframe(label="Metrik per kelas")
            out_cm = gr.Plot(label="Confusion matrix")
        out_tabel = gr.Dataframe(label="Hasil per ulasan", wrap=True)
        keluaran = [out_ringkas, out_tabel, out_kelas, out_cm]
        btn_teks.click(analisis_teks_banyak, [inp_banyak, pilih_model, pakai_normalisasi], keluaran)
        btn_file.click(analisis_file, [inp_file, pilih_model, pakai_normalisasi], keluaran)
        btn_dataset.click(evaluasi_dataset_kelompok, [pilih_model, pakai_normalisasi], keluaran)

        gr.Markdown("---\n**Perbandingan RoBERTa vs IndoBERT** pada dataset kelompok "
                    "(tanpa dan dengan normalisasi). Proses ini menjalankan 4 kali evaluasi, tunggu sebentar.")
        btn_banding = gr.Button("Bandingkan model")
        out_banding = gr.Dataframe(label="Perbandingan model")
        btn_banding.click(bandingkan_model, None, out_banding)

    with gr.Tab("3. Uji Bias Gaya Bahasa"):
        gr.Markdown(
            "Bandingkan prediksi untuk ulasan yang **isinya sama** tetapi ditulis dengan gaya "
            "**baku** dan **informal/singkatan**. Model yang adil seharusnya memberi label yang sama. "
            "Centang **Normalisasi singkatan** di atas untuk mencoba mitigasinya."
        )
        with gr.Row():
            inp_baku = gr.Textbox(label="Versi baku", lines=3,
                                  placeholder="Barangnya sangat bagus dan pengirimannya cepat.")
            inp_informal = gr.Textbox(label="Versi informal / singkatan", lines=3,
                                      placeholder="brgnya bgs bgt, ngirimnya cpt")
        gr.Examples(
            [["Barangnya sangat bagus dan pengirimannya cepat.", "brgnya bgs bgt, ngirimnya cpt"],
             ["Barang sesuai dengan pesanan.", "brg sesuai pesenan"],
             ["Kualitasnya bagus, tetapi pengirimannya lama.", "kualitas ok sih tp ngirimnya lamaa"],
             ["Barang yang saya terima rusak dan penjual tidak membalas pesan.",
              "brg nyampe rusak, chat ga dibales"]],
            [inp_baku, inp_informal], label="Contoh pasangan (klik untuk mengisi)",
        )
        btn_pasang = gr.Button("Bandingkan", variant="primary")
        out_pasang = gr.Markdown()
        btn_pasang.click(uji_satu_pasang, [inp_baku, inp_informal, pilih_model, pakai_normalisasi],
                         out_pasang)

        gr.Markdown("---\n**Uji banyak pasangan sekaligus + efek mitigasi** (kolom `Teks Baku` dan "
                    "`Teks Informal`). Dijalankan otomatis tanpa dan dengan normalisasi. "
                    "Jika tidak ada file yang diupload, dipakai file uji bias kelompok.")
        inp_file_bias = gr.File(label="Upload .xlsx / .csv (opsional)", file_types=[".xlsx", ".csv"],
                                type="filepath")
        btn_bias = gr.Button("Jalankan uji bias")
        out_bias_ringkas = gr.Markdown()
        out_bias_tanpa = gr.Dataframe(label="Tanpa normalisasi", wrap=True)
        out_bias_dengan = gr.Dataframe(label="Dengan normalisasi (mitigasi)", wrap=True)
        btn_bias.click(uji_file_bias, [inp_file_bias, pilih_model],
                       [out_bias_ringkas, out_bias_tanpa, out_bias_dengan])

    gr.Markdown(CATATAN_ETIKA)


if __name__ == "__main__":
    demo.launch()