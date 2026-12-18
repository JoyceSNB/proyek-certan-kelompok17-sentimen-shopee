from pathlib import Path

import pandas as pd

from src.model import MODEL_DEFAULT, MODEL_TERSEDIA, prediksi_banyak

FOLDER_UTAMA = Path(__file__).resolve().parent.parent
PATH_UJI_BIAS = FOLDER_UTAMA / "data" / "Kel17_Uji_Bias_Baku_Informal.xlsx"
FOLDER_HASIL = FOLDER_UTAMA / "hasil"


def baca_pasangan(path=PATH_UJI_BIAS) -> pd.DataFrame:
    """Baca pasangan kalimat. Kolom wajib: Teks Baku, Teks Informal."""
    path = Path(path)
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    for kolom in ("Teks Baku", "Teks Informal"):
        if kolom not in df.columns:
            raise ValueError(f"Kolom '{kolom}' tidak ditemukan di file.")
    df = df.dropna(subset=["Teks Baku", "Teks Informal"])
    if "Label Diharapkan" in df.columns:
        df["Label Diharapkan"] = df["Label Diharapkan"].astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


def bandingkan(daftar_baku, daftar_informal, model: str = MODEL_DEFAULT,
               normalisasi: bool = False) -> pd.DataFrame:
    """Prediksi kedua versi lalu tandai apakah labelnya berubah."""
    hb_list = prediksi_banyak(daftar_baku, model=model, normalisasi=normalisasi)
    hi_list = prediksi_banyak(daftar_informal, model=model, normalisasi=normalisasi)
    baris = []
    for tb, ti, hb, hi in zip(daftar_baku, daftar_informal, hb_list, hi_list):
        r = {"Teks Baku": tb, "Prediksi Baku": hb["label"], "Keyakinan Baku": round(hb["keyakinan"], 4),
             "Teks Informal": ti}
        if normalisasi:
            r["Informal setelah Normalisasi"] = hi["teks_diproses"]
        r.update({
            "Prediksi Informal": hi["label"],
            "Keyakinan Informal": round(hi["keyakinan"], 4),
            "Label Berubah?": "Ya" if hb["label"] != hi["label"] else "Tidak",
            "Selisih Keyakinan": round(hb["keyakinan"] - hi["keyakinan"], 4),
        })
        baris.append(r)
    return pd.DataFrame(baris)


def statistik(df_hasil: pd.DataFrame, label_diharapkan=None) -> dict:
    total = len(df_hasil)
    berubah = int((df_hasil["Label Berubah?"] == "Ya").sum())
    st = {
        "Jumlah Pasangan": total,
        "Label Berubah": berubah,
        "Persen Berubah": berubah / total if total else 0.0,
        "Rata-rata Selisih Keyakinan": float(df_hasil["Selisih Keyakinan"].mean()) if total else 0.0,
    }
    if label_diharapkan is not None:
        lab = list(label_diharapkan)
        st["Akurasi Baku"] = float((df_hasil["Prediksi Baku"] == lab).mean())
        st["Akurasi Informal"] = float((df_hasil["Prediksi Informal"] == lab).mean())
    return st


def ringkasan(df_hasil: pd.DataFrame) -> str:
    st = statistik(df_hasil)
    if st["Jumlah Pasangan"] == 0:
        return "Belum ada pasangan kalimat."
    return (
        f"**Jumlah pasangan:** {st['Jumlah Pasangan']}  \n"
        f"**Label berubah:** {st['Label Berubah']} dari {st['Jumlah Pasangan']} "
        f"({st['Persen Berubah']:.1%})  \n"
        f"**Rata-rata selisih keyakinan (baku − informal):** {st['Rata-rata Selisih Keyakinan']:+.4f}"
    )


def jalankan_semua(df_pasangan: pd.DataFrame, daftar_model=None):
    """Jalankan uji bias untuk tiap model, tanpa dan dengan normalisasi."""
    daftar_model = daftar_model or list(MODEL_TERSEDIA)
    baku = df_pasangan["Teks Baku"].astype(str).tolist()
    informal = df_pasangan["Teks Informal"].astype(str).tolist()
    label = df_pasangan["Label Diharapkan"] if "Label Diharapkan" in df_pasangan.columns else None
    skenario, tabel = {}, []
    for model in daftar_model:
        for normalisasi in (False, True):
            hasil = bandingkan(baku, informal, model=model, normalisasi=normalisasi)
            nama = f"{model} - {'dengan' if normalisasi else 'tanpa'} normalisasi"
            skenario[nama] = hasil
            tabel.append({"Model": model, "Normalisasi (Mitigasi)": "Ya" if normalisasi else "Tidak",
                          **statistik(hasil, label)})
    return pd.DataFrame(tabel), skenario


def simpan_excel(tabel: pd.DataFrame, skenario: dict, path, label_diharapkan=None):
    """Simpan ke Excel: sheet Ringkasan (perbandingan) + satu sheet per skenario."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    biru = PatternFill("solid", fgColor="1F4E78")
    merah = PatternFill("solid", fgColor="F8CBAD")
    garis = Side(style="thin", color="BFBFBF")
    kotak = Border(left=garis, right=garis, top=garis, bottom=garis)
    huruf = Font(name="Arial", size=10)
    putih = Font(name="Arial", size=10, bold=True, color="FFFFFF")

    def tulis_tabel(ws, df, baris_awal=1, warnai_berubah=False, lebar=None):
        kolom = list(df.columns)
        for j, nama in enumerate(kolom, start=1):
            c = ws.cell(baris_awal, j, nama)
            c.font, c.fill, c.border = putih, biru, kotak
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, rec in enumerate(df.itertuples(index=False), start=baris_awal + 1):
            ya = warnai_berubah and rec[kolom.index("Label Berubah?")] == "Ya"
            for j, v in enumerate(rec, start=1):
                c = ws.cell(i, j, v)
                c.font, c.border = huruf, kotak
                c.alignment = Alignment(vertical="top", wrap_text=True)
                nama = kolom[j - 1]
                if nama.startswith(("Keyakinan", "Selisih", "Persen", "Rata-rata", "Akurasi")):
                    c.number_format = "0.0%"
                if ya:
                    c.fill = merah
        for j, nama in enumerate(kolom, start=1):
            w = (lebar or {}).get(nama, 14)
            ws.column_dimensions[ws.cell(baris_awal, j).column_letter].width = w
        ws.row_dimensions[baris_awal].height = 32

    wb = Workbook()
    ws = wb.active
    ws.title = "Ringkasan"
    ws["A1"] = "Hasil Uji Bias Gaya Bahasa (Baku vs Informal) dan Mitigasi Normalisasi"
    ws["A1"].font = Font(name="Arial", size=14, bold=True)
    tulis_tabel(ws, tabel, baris_awal=3, lebar={"Model": 12, "Normalisasi (Mitigasi)": 14})
    n = len(tabel) + 5
    catatan = [
        "Label Berubah: jumlah pasangan yang labelnya berbeda antara versi baku dan informal (ideal 0).",
        "Normalisasi (mitigasi): singkatan/slang diubah ke bentuk baku sebelum diprediksi.",
        "Mitigasi efektif jika Persen Berubah turun saat normalisasi aktif.",
        "Model: " + "; ".join(f"{k} = {v}" for k, v in MODEL_TERSEDIA.items()),
    ]
    for i, t in enumerate(catatan):
        ws.cell(n + i, 1, t).font = huruf

    lebar = {"No": 5, "Label Diharapkan": 12, "Teks Baku": 40, "Teks Informal": 32,
             "Informal setelah Normalisasi": 36, "Label Berubah?": 10}
    for nama, df in skenario.items():
        d = df.copy()
        if label_diharapkan is not None:
            d.insert(0, "Label Diharapkan", list(label_diharapkan))
        d.insert(0, "No", range(1, len(d) + 1))
        sh = wb.create_sheet(nama.replace(" normalisasi", "")[:31])
        tulis_tabel(sh, d, warnai_berubah=True, lebar=lebar)
        sh.freeze_panes = "A2"
        sh.auto_filter.ref = sh.dimensions
    wb.save(path)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_TERSEDIA), help="uji satu model saja")
    args = parser.parse_args()
    df = baca_pasangan()
    tabel, skenario = jalankan_semua(df, [args.model] if args.model else None)
    FOLDER_HASIL.mkdir(exist_ok=True)
    label = df["Label Diharapkan"] if "Label Diharapkan" in df.columns else None
    path = FOLDER_HASIL / "hasil_uji_bias.xlsx"
    simpan_excel(tabel, skenario, path, label)
    tampil = tabel.copy()
    for k in tampil.columns:
        if k.startswith(("Persen", "Akurasi")):
            tampil[k] = (tampil[k] * 100).round(1).astype(str) + "%"
    print(tampil.to_string(index=False))
    print(f"Hasil disimpan di: {path}")


if __name__ == "__main__":
    main()