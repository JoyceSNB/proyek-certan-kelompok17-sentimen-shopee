from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.model import LABEL_VALID, MODEL_DEFAULT, MODEL_TERSEDIA, nama_hf, prediksi_banyak

FOLDER_UTAMA = Path(__file__).resolve().parent.parent
PATH_DATASET = FOLDER_UTAMA / "data" / "Kel17_Dataset_Ulasan_Shopee.xlsx"
FOLDER_HASIL = FOLDER_UTAMA / "hasil"


def baca_dataset(path=PATH_DATASET) -> pd.DataFrame:
    """Baca file Excel/CSV ulasan.

    - File Excel template kelompok: dibaca dari sheet Data_Ulasan.
    - Baris contoh (No = CONTOH) dan baris tanpa teks dilewati.
    - Kolom yang dipakai: Teks Ulasan (wajib), Label (opsional).
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        sheets = pd.ExcelFile(path).sheet_names
        sheet = "Data_Ulasan" if "Data_Ulasan" in sheets else sheets[0]
        df = pd.read_excel(path, sheet_name=sheet)

    df.columns = [str(c).strip() for c in df.columns]
    if "Teks Ulasan" not in df.columns:
        raise ValueError("Kolom 'Teks Ulasan' tidak ditemukan di file.")

    if "No" in df.columns:
        df = df[df["No"].astype(str).str.upper() != "CONTOH"]
    df = df[df["Teks Ulasan"].notna() & (df["Teks Ulasan"].astype(str).str.strip() != "")].copy()
    if "Label" in df.columns:
        df["Label"] = df["Label"].astype(str).str.strip().str.lower().replace({"nan": pd.NA, "": pd.NA})
    return df.reset_index(drop=True)


def prediksi_dataframe(df: pd.DataFrame, model: str = MODEL_DEFAULT,
                       normalisasi: bool = False) -> pd.DataFrame:
    """Tambahkan kolom Prediksi dan Keyakinan ke dataframe."""
    hasil = prediksi_banyak(df["Teks Ulasan"].astype(str).tolist(), model=model,
                            normalisasi=normalisasi)
    df = df.copy()
    df["Prediksi"] = [h["label"] for h in hasil]
    df["Keyakinan"] = [round(h["keyakinan"], 4) for h in hasil]
    if "Label" in df.columns:
        df["Benar?"] = df["Label"] == df["Prediksi"]
    return df


def hitung_metrik(label_asli, label_prediksi) -> dict:
    """Akurasi + precision, recall, F1 (macro dan per kelas) + confusion matrix."""
    akurasi = accuracy_score(label_asli, label_prediksi)
    p, r, f1, _ = precision_recall_fscore_support(
        label_asli, label_prediksi, labels=LABEL_VALID, average="macro", zero_division=0
    )
    laporan = classification_report(
        label_asli, label_prediksi, labels=LABEL_VALID, output_dict=True, zero_division=0
    )
    tabel_per_kelas = pd.DataFrame(
        [
            {
                "Kelas": k,
                "Precision": round(laporan[k]["precision"], 4),
                "Recall": round(laporan[k]["recall"], 4),
                "F1": round(laporan[k]["f1-score"], 4),
                "Jumlah Data": int(laporan[k]["support"]),
            }
            for k in LABEL_VALID
        ]
    )
    cm = confusion_matrix(label_asli, label_prediksi, labels=LABEL_VALID)
    return {
        "akurasi": akurasi,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "tabel_per_kelas": tabel_per_kelas,
        "confusion_matrix": cm,
    }


def gambar_confusion_matrix(cm, judul="Confusion Matrix"):
    """Buat gambar confusion matrix (baris = label asli, kolom = prediksi)."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABEL_VALID)), LABEL_VALID)
    ax.set_yticks(range(len(LABEL_VALID)), LABEL_VALID)
    ax.set_xlabel("Prediksi model")
    ax.set_ylabel("Label asli")
    ax.set_title(judul)
    batas = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > batas else "black", fontsize=12)
    fig.tight_layout()
    return fig


def simpan_tabel_rapi(df: pd.DataFrame, path, judul: str, kolom_persen=(), sorot_terbaik=None):
    """Simpan tabel ke Excel dengan format rapi (header biru, persen, lebar kolom).

    sorot_terbaik: nama kolom; baris dengan nilai tertinggi diberi warna hijau.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    biru = PatternFill("solid", fgColor="1F4E78")
    hijau = PatternFill("solid", fgColor="C6EFCE")
    garis = Side(style="thin", color="BFBFBF")
    kotak = Border(left=garis, right=garis, top=garis, bottom=garis)

    wb = Workbook()
    ws = wb.active
    ws.title = "Hasil"
    ws["A1"] = judul
    ws["A1"].font = Font(name="Arial", size=13, bold=True)
    kolom = list(df.columns)
    for j, nama in enumerate(kolom, start=1):
        c = ws.cell(3, j, nama)
        c.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        c.fill, c.border = biru, kotak
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[c.column_letter].width = max(12, min(len(str(nama)) + 4, 30))
    baris_terbaik = None
    if sorot_terbaik and sorot_terbaik in df.columns and len(df):
        baris_terbaik = int(df[sorot_terbaik].astype(float).values.argmax())
    for i, rec in enumerate(df.itertuples(index=False)):
        for j, v in enumerate(rec, start=1):
            c = ws.cell(4 + i, j, v)
            c.font = Font(name="Arial", size=10, bold=(i == baris_terbaik))
            c.border = kotak
            c.alignment = Alignment(horizontal="center" if j > 1 else "left")
            if kolom[j - 1] in kolom_persen:
                c.number_format = "0.00%"
            if i == baris_terbaik:
                c.fill = hijau
    ws.row_dimensions[3].height = 30
    if baris_terbaik is not None:
        ws.cell(5 + len(df), 1, f"Baris hijau = {sorot_terbaik} tertinggi.").font = Font(
            name="Arial", size=9, italic=True)
    wb.save(path)


def ringkasan_teks(m: dict, jumlah: int, model: str = MODEL_DEFAULT,
                   normalisasi: bool = False) -> str:
    return (
        f"**Model:** {model} (`{nama_hf(model)}`)  \n"
        f"**Normalisasi singkatan:** {'aktif' if normalisasi else 'tidak aktif'}  \n"
        f"**Jumlah ulasan berlabel:** {jumlah}  \n"
        f"**Akurasi:** {m['akurasi']:.2%}  \n"
        f"**Precision (macro):** {m['precision_macro']:.2%}  \n"
        f"**Recall (macro):** {m['recall_macro']:.2%}  \n"
        f"**F1 (macro):** {m['f1_macro']:.2%}"
    )


def main():
    """Evaluasi model (tanpa dan dengan normalisasi) lalu simpan ke folder hasil/."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_TERSEDIA), help="evaluasi satu model saja")
    args = parser.parse_args()
    daftar_model = [args.model] if args.model else list(MODEL_TERSEDIA)

    df = baca_dataset()
    print(f"Jumlah ulasan terbaca: {len(df)}")
    FOLDER_HASIL.mkdir(exist_ok=True)
    berlabel_mask = df["Label"].isin(LABEL_VALID) if "Label" in df.columns else None
    if berlabel_mask is None or not berlabel_mask.any():
        print("Belum ada ulasan berlabel, metrik tidak dihitung.")
        return

    ringkasan = []
    path_prediksi = FOLDER_HASIL / "prediksi_dataset.xlsx"
    semua_prediksi = df.copy()
    if path_prediksi.exists():  # gabungkan dengan hasil model lain yang sudah ada
        lama = pd.read_excel(path_prediksi)
        if len(lama) == len(df) and "Teks Ulasan" in lama.columns and \
                (lama["Teks Ulasan"].astype(str).values == df["Teks Ulasan"].astype(str).values).all():
            for k in lama.columns:
                if k.startswith(("Prediksi ", "Keyakinan ")):
                    semua_prediksi[k] = lama[k]
    for model in daftar_model:
        for normalisasi in (False, True):
            akhiran = f"{model}{'_normalisasi' if normalisasi else ''}"
            print(f"\n=== {model} | normalisasi {'aktif' if normalisasi else 'tidak aktif'} ===")
            hasil = prediksi_dataframe(df, model=model, normalisasi=normalisasi)
            semua_prediksi[f"Prediksi {akhiran}"] = hasil["Prediksi"]
            semua_prediksi[f"Keyakinan {akhiran}"] = hasil["Keyakinan"]
            b = hasil[berlabel_mask]
            m = hitung_metrik(b["Label"], b["Prediksi"])
            print(ringkasan_teks(m, len(b), model, normalisasi)
                  .replace("**", "").replace("`", "").replace("  \n", "\n"))
            print(m["tabel_per_kelas"].to_string(index=False), flush=True)
            ringkasan.append({
                "Model": model, "Normalisasi": "Ya" if normalisasi else "Tidak",
                "Akurasi": round(m["akurasi"], 4), "Precision (macro)": round(m["precision_macro"], 4),
                "Recall (macro)": round(m["recall_macro"], 4), "F1 (macro)": round(m["f1_macro"], 4),
            })
            simpan_tabel_rapi(
                m["tabel_per_kelas"], FOLDER_HASIL / f"metrik_per_kelas_{akhiran}.xlsx",
                f"Metrik per Kelas - {model} ({'dengan' if normalisasi else 'tanpa'} normalisasi)",
                kolom_persen=("Precision", "Recall", "F1"))
            gambar_confusion_matrix(m["confusion_matrix"], f"Confusion Matrix - {akhiran}").savefig(
                FOLDER_HASIL / f"confusion_matrix_{akhiran}.png", dpi=150)
            plt.close("all")

    tabel = pd.DataFrame(ringkasan)
    path_banding = FOLDER_HASIL / "perbandingan_model.xlsx"
    if path_banding.exists():  # pertahankan hasil model lain
        lama = pd.read_excel(path_banding)
        if "Model" not in lama.columns:  # file versi rapi: judul di baris 1, header di baris 3
            lama = pd.read_excel(path_banding, header=2)
        lama = lama.dropna(subset=["Model"])
        lama = lama[lama["Model"].isin(MODEL_TERSEDIA) & ~lama["Model"].isin(daftar_model)]
        tabel = pd.concat([lama, tabel], ignore_index=True)
        urutan = {m: i for i, m in enumerate(MODEL_TERSEDIA)}
        tabel = tabel.sort_values(["Model", "Normalisasi"], key=lambda c: c.map(urutan) if c.name == "Model" else c,
                                  ascending=[True, True]).reset_index(drop=True)
    simpan_tabel_rapi(
        tabel, path_banding, "Perbandingan Model: RoBERTa vs IndoBERT (tanpa dan dengan normalisasi)",
        kolom_persen=("Akurasi", "Precision (macro)", "Recall (macro)", "F1 (macro)"),
        sorot_terbaik="F1 (macro)")
    semua_prediksi.to_excel(path_prediksi, index=False)
    print("\n=== Perbandingan ===")
    print(tabel.to_string(index=False))
    print(f"Hasil disimpan di folder: {FOLDER_HASIL}")


if __name__ == "__main__":
    main()