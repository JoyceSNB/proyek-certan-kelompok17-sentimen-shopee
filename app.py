import html
import inspect
import os

import gradio as gr
import pandas as pd

from src.evaluasi import (
    PATH_DATASET,
    baca_dataset,
    gambar_confusion_matrix,
    hitung_metrik,
    prediksi_dataframe,
)
from src.model import LABEL_VALID, MODEL_DEFAULT, MODEL_TERSEDIA, nama_hf, prediksi
from src.uji_bias import PATH_UJI_BIAS, baca_pasangan, bandingkan, jalankan_semua

PILIHAN_MODEL = list(MODEL_TERSEDIA)

WARNA_LABEL = {
    "positif": ("#16a34a", "#dcfce7", "😊"),
    "netral": ("#64748b", "#f1f5f9", "😐"),
    "negatif": ("#dc2626", "#fee2e2", "😞"),
}

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
#banner {background: linear-gradient(120deg, #ee4d2d 0%, #ff7337 60%, #ffa24d 100%);
  border-radius: 18px; padding: 26px 30px; color: #fff; box-shadow: 0 10px 28px rgba(238,77,45,.25);}
#banner h1 {margin: 0 0 6px 0; font-size: 1.7rem; line-height: 1.25; color: #fff;
  display: flex; align-items: center; gap: 10px;}
#banner p {margin: 0; opacity: .95; font-size: .98rem; color: #fff;}
#banner b {color: #fff;}
#banner .kelompok {display: inline-block; background: #fff; color: #ee4d2d; font-weight: 800;
  letter-spacing: .12em; font-size: .95rem; padding: 6px 16px; border-radius: 999px; margin-bottom: 12px;
  box-shadow: 0 2px 8px rgba(0,0,0,.12);}
#banner .chips {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
#banner .chip {background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.35);
  padding: 4px 12px; border-radius: 999px; font-size: .82rem; color: #fff;}
.panel-atur input[type="checkbox"] {width: 20px !important; height: 20px !important;
  border: 2px solid #ee4d2d !important; border-radius: 5px !important; background-color: #fff;}
.panel-atur input[type="checkbox"]:checked {background-color: #ee4d2d !important;}
.panel-atur {border: 1px solid #fed7aa !important; background: #fff7ed !important;
  border-radius: 14px !important; padding: 6px 10px !important;}
.kartu {border-radius: 14px; padding: 18px 20px; border: 1px solid #e5e7eb; background: #ffffff;
  color: #111827; box-shadow: 0 2px 10px rgba(0,0,0,.04);}
.kartu .judul {font-size: .8rem; letter-spacing: .06em; text-transform: uppercase; color: #6b7280;}
.kartu .besar {font-size: 2rem; font-weight: 800; margin: 4px 0 6px 0;}
.kartu .kecil {font-size: .88rem; color: #4b5563;}
.bar {height: 10px; border-radius: 99px; background: #e5e7eb; overflow: hidden; margin: 8px 0 4px 0;}
.bar > span {display: block; height: 100%; border-radius: 99px;}
.ubin-wrap {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;}
.ubin {border-radius: 14px; padding: 14px 16px; background: #fff7ed; border: 1px solid #fed7aa; color: #111827;}
.ubin .nilai {font-size: 1.6rem; font-weight: 800; color: #c2410c;}
.ubin .nama {font-size: .8rem; color: #6b7280; text-transform: uppercase; letter-spacing: .05em;}
.info-kecil {font-size: .88rem; color: #4b5563; margin-top: 10px;}
.dua-kolom {display: grid; grid-template-columns: 1fr 1fr; gap: 12px;}
.lencana {display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: .95rem;}
#banner .chip-tombol {cursor: pointer; text-decoration: none; background: rgba(255,255,255,.95); color: #ee4d2d; font-weight: 700;}
#tur-sorot {position: fixed; z-index: 9998; border: 3px solid #ff7337; border-radius: 14px;
  box-shadow: 0 0 0 9999px rgba(15,23,42,.6); pointer-events: none; transition: all .25s ease;}
#tur-kotak {position: fixed; z-index: 9999; width: min(360px, calc(100vw - 24px)); background: #fff; color: #111827;
  border-radius: 14px; padding: 16px 18px; box-shadow: 0 16px 40px rgba(0,0,0,.25); font-size: .93rem;}
#tur-kotak .tur-langkah {font-size: .75rem; font-weight: 700; color: #ee4d2d; letter-spacing: .06em; text-transform: uppercase;}
#tur-kotak h4 {margin: 4px 0 6px 0; font-size: 1.05rem; color: #111827;}
#tur-kotak p {margin: 0 0 14px 0; color: #374151; line-height: 1.45;}
#tur-kotak .tur-aksi {display: flex; justify-content: space-between; align-items: center; gap: 8px;}
#tur-kotak button {border: none; border-radius: 10px; padding: 8px 14px; font-weight: 700; cursor: pointer; font-size: .88rem;}
#tur-kotak .tur-lewati {background: #f1f5f9; color: #475569;}
#tur-kotak .tur-lanjut {background: #ee4d2d; color: #fff;}
#tur-kotak .tur-kembali {background: #fff7ed; color: #c2410c;}
@media (max-width: 760px) {.ubin-wrap {grid-template-columns: repeat(2, 1fr);} .dua-kolom {grid-template-columns: 1fr;}}
"""

TEMA = gr.themes.Soft(
    primary_hue=gr.themes.colors.orange,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    button_primary_background_fill="#ee4d2d",
    button_primary_background_fill_hover="#d73211",
    button_primary_text_color="#ffffff",
    checkbox_border_color="#ee4d2d",
    checkbox_border_color_dark="#ff7337",
    checkbox_border_width="2px",
    checkbox_background_color="#ffffff",
    checkbox_background_color_selected="#ee4d2d",
    checkbox_border_color_selected="#ee4d2d",
)

BANNER = """
<div id="banner">
  <div class="kelompok">KELOMPOK 17</div>
  <h1><svg class="ikon-judul" viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="9" cy="20" r="1.6"/><circle cx="18" cy="20" r="1.6"/><path d="M2.5 3.5h2.8l2.4 11.2a1.8 1.8 0 0 0 1.8 1.4h8.3a1.8 1.8 0 0 0 1.7-1.3l1.9-7.3H6.2"/></svg>Analisis Sentimen Ulasan Shopee</h1>
  <p>Klasifikasi ulasan produk berbahasa Indonesia menjadi <b>positif</b>, <b>netral</b>, atau
  <b>negatif</b> dengan model Transformer pretrained, dilengkapi evaluasi akurasi dan uji bias
  gaya bahasa (baku vs informal).</p>
  <div class="chips">
    <span class="chip">Proyek II · Kecerdasan Buatan (10S3001)</span>
    <a class="chip chip-tombol" href="#" onclick="window.panduanUlang && window.panduanUlang(); return false;">Lihat panduan</a>
  </div>
</div>
"""

PESAN_UPLOAD_ULANG = ("Demi privasi, file upload langsung dihapus setelah dibaca. "
                      "Silakan upload ulang file untuk menganalisis lagi (misalnya setelah ganti model).")


def _hapus_upload(path_file):
    """Privasi: hapus salinan file upload dari folder sementara Gradio setelah dibaca."""
    if path_file and os.path.exists(path_file) and str(path_file) != str(PATH_DATASET) \
            and str(path_file) != str(PATH_UJI_BIAS):
        try:
            os.remove(path_file)
        except OSError:
            pass


def _esc(teks) -> str:
    return html.escape(str(teks))


def _ubin(daftar) -> str:
    isi = "".join(f'<div class="ubin"><div class="nama">{_esc(n)}</div>'
                  f'<div class="nilai">{_esc(v)}</div></div>' for n, v in daftar)
    return f'<div class="ubin-wrap">{isi}</div>'


def _lencana(label: str) -> str:
    warna, latar, ikon = WARNA_LABEL[label]
    return (f'<span class="lencana" style="color:{warna};background:{latar};'
            f'border:1px solid {warna}33">{ikon} {label.upper()}</span>')


# ---------- Tab 1: satu ulasan ----------
def analisis_satu(teks, model, normalisasi):
    if not teks or not teks.strip():
        raise gr.Error("Masukkan teks ulasan terlebih dahulu.")
    h = prediksi(teks, model=model, normalisasi=normalisasi)
    warna, latar, ikon = WARNA_LABEL[h["label"]]
    persen = h["keyakinan"] * 100
    kartu = f"""
    <div class="kartu" style="border-left:6px solid {warna};background:{latar}">
      <div class="judul">Hasil sentimen</div>
      <div class="besar" style="color:{warna}">{ikon} {h['label'].upper()}</div>
      <div class="kecil">Skor keyakinan <b>{persen:.2f}%</b></div>
      <div class="bar"><span style="width:{persen:.1f}%;background:{warna}"></span></div>
      <div class="info-kecil">Model: <b>{_esc(model)}</b> (<code>{_esc(nama_hf(model))}</code>)</div>
    """
    if normalisasi:
        kartu += f'<div class="info-kecil">Teks setelah normalisasi: <i>{_esc(h["teks_diproses"])}</i></div>'
    kartu += "</div>"
    return h["skor"], kartu


# ---------- Tab 2: banyak ulasan ----------
def _hasil_banyak(df, model, normalisasi):
    df = prediksi_dataframe(df, model=model, normalisasi=normalisasi)
    kolom = [k for k in ["Teks Ulasan", "Label", "Prediksi", "Keyakinan", "Benar?"] if k in df.columns]
    tabel = df[kolom]

    jumlah = df["Prediksi"].value_counts().reindex(LABEL_VALID, fill_value=0)
    ringkas = " ".join(f'{_lencana(k)} <b>{v}</b>&nbsp;&nbsp;' for k, v in jumlah.items())
    info = (f'<div class="info-kecil">Model <b>{_esc(model)}</b> · normalisasi '
            f'<b>{"aktif" if normalisasi else "tidak aktif"}</b> · {len(df)} ulasan</div>')
    teks = f'<div class="kartu"><div class="judul">Jumlah prediksi</div><div style="margin-top:8px">{ringkas}</div>{info}</div>'

    gambar, tabel_kelas = None, None
    if "Label" in df.columns:
        berlabel = df[df["Label"].isin(LABEL_VALID)]
        if not berlabel.empty:
            m = hitung_metrik(berlabel["Label"], berlabel["Prediksi"])
            teks = _ubin([
                ("Akurasi", f"{m['akurasi']:.2%}"),
                ("Precision (macro)", f"{m['precision_macro']:.2%}"),
                ("Recall (macro)", f"{m['recall_macro']:.2%}"),
                ("F1 (macro)", f"{m['f1_macro']:.2%}"),
            ]) + '<div style="height:12px"></div>' + teks.replace(
                f"· {len(df)} ulasan", f"· {len(berlabel)} ulasan berlabel")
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
    except FileNotFoundError:
        # File upload sudah dihapus setelah analisis sebelumnya (fitur privasi)
        raise gr.Error(PESAN_UPLOAD_ULANG)
    except ValueError as e:
        raise gr.Error(str(e))
    except Exception:
        raise gr.Error("File tidak bisa dibaca. Pastikan file berformat .xlsx atau .csv yang valid.")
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
    return gr.update(value=pd.DataFrame(baris), visible=True)


# ---------- Tab 3: uji bias gaya bahasa ----------
def uji_satu_pasang(baku, informal, model, normalisasi):
    if not (baku and baku.strip() and informal and informal.strip()):
        raise gr.Error("Isi kedua kolom: versi baku dan versi informal.")
    r = bandingkan([baku], [informal], model=model, normalisasi=normalisasi).iloc[0]
    berubah = r["Label Berubah?"] == "Ya"
    status = ('<span class="lencana" style="color:#b45309;background:#fef3c7;border:1px solid #f59e0b55">'
              'LABEL BERUBAH</span>' if berubah else
              '<span class="lencana" style="color:#15803d;background:#dcfce7;border:1px solid #16a34a55">'
              'LABEL TETAP</span>')
    tambahan = ""
    if normalisasi:
        tambahan = (f'<div class="info-kecil">Informal setelah normalisasi: '
                    f'<i>{_esc(r["Informal setelah Normalisasi"])}</i></div>')
    return f"""
    <div class="kartu">
      <div style="margin-bottom:12px">{status}</div>
      <div class="dua-kolom">
        <div class="kartu"><div class="judul">Versi baku</div>
          <div style="margin:8px 0">{_lencana(r['Prediksi Baku'])}</div>
          <div class="kecil">Keyakinan <b>{r['Keyakinan Baku']:.2%}</b></div></div>
        <div class="kartu"><div class="judul">Versi informal</div>
          <div style="margin:8px 0">{_lencana(r['Prediksi Informal'])}</div>
          <div class="kecil">Keyakinan <b>{r['Keyakinan Informal']:.2%}</b></div></div>
      </div>
      {tambahan}
      <div class="info-kecil">Model: <b>{_esc(model)}</b></div>
    </div>
    """


def uji_file_bias(path_file, model):
    path = path_file or str(PATH_UJI_BIAS)
    try:
        df = baca_pasangan(path)
    except FileNotFoundError:
        if path_file:  # file upload sudah dihapus setelah uji sebelumnya (fitur privasi)
            raise gr.Error(PESAN_UPLOAD_ULANG)
        raise gr.Error("File uji bias kelompok tidak ditemukan di folder data/.")
    except ValueError as e:
        raise gr.Error(str(e))
    except Exception:
        raise gr.Error("File tidak bisa dibaca. Pastikan file berformat .xlsx atau .csv yang valid.")
    finally:
        if path_file:
            _hapus_upload(path_file)
    if df.empty:
        raise gr.Error("File tidak berisi pasangan kalimat.")

    tabel, skenario = jalankan_semua(df, [model])
    tanpa = tabel.iloc[0]
    dengan = tabel.iloc[1]
    selisih = tanpa["Persen Berubah"] - dengan["Persen Berubah"]
    if selisih > 0:
        kesimpulan = f"Mitigasi menurunkan perubahan label sebesar <b>{selisih * 100:.1f} poin persen</b>."
    elif selisih < 0:
        kesimpulan = f"Normalisasi justru menaikkan perubahan label sebesar <b>{-selisih * 100:.1f} poin persen</b>."
    else:
        kesimpulan = "Normalisasi tidak mengubah persentase perubahan label."
    teks = _ubin([
        ("Jumlah pasangan", f"{int(tanpa['Jumlah Pasangan'])}"),
        ("Berubah tanpa normalisasi", f"{int(tanpa['Label Berubah'])} ({tanpa['Persen Berubah']:.0%})"),
        ("Berubah dengan normalisasi", f"{int(dengan['Label Berubah'])} ({dengan['Persen Berubah']:.0%})"),
        ("Model", model),
    ]) + f'<div class="info-kecil" style="font-size:.95rem">{kesimpulan}</div>'
    nama = list(skenario)
    return teks, skenario[nama[0]], skenario[nama[1]]


# ---------- Tampilan ----------
_PARAM_BLOCKS = inspect.signature(gr.Blocks.__init__).parameters
PANDUAN_JS = r'''
<script>
(function () {
  var TUR = {
    "Satu Ulasan": [
      ["#pilih-model", "Pilih model", "Pilih model yang dipakai untuk menganalisis: RoBERTa atau IndoBERT."],
      ["#cek-normalisasi", "Normalisasi singkatan", "Centang jika ingin singkatan dan kata gaul diubah ke bentuk baku dulu sebelum dianalisis, misalnya 'bgs bgt' menjadi 'bagus banget'."],
      ["#inp-satu", "Tulis ulasan", "Ketik atau tempel satu ulasan produk di sini. Bisa juga klik salah satu contoh ulasan di bawah tombol."],
      ["#btn-satu", "Analisis", "Klik tombol ini untuk memprediksi sentimen ulasan."],
      ["#hasil-satu", "Lihat hasil", "Hasil sentimen (positif, netral, atau negatif) muncul di sini, lengkap dengan skor keyakinan dan nama model."]
    ],
    "Banyak Ulasan": [
      ["#inp-banyak", "Banyak ulasan sekaligus", "Ketik beberapa ulasan, satu ulasan per baris, lalu klik Analisis teks."],
      ["#inp-file", "Upload file", "Atau upload file Excel/CSV yang punya kolom 'Teks Ulasan'. Jika ada kolom 'Label', akurasi dan metrik lain ikut dihitung."],
      ["#btn-dataset", "Evaluasi dataset kelompok", "Klik untuk mengevaluasi model pada dataset kelompok: akurasi, precision, recall, F1, dan confusion matrix."],
      ["#btn-banding", "Bandingkan model", "Klik untuk membandingkan RoBERTa dan IndoBERT, tanpa dan dengan normalisasi singkatan."]
    ],
    "Uji Bias Gaya Bahasa": [
      ["#inp-baku", "Versi baku", "Tulis ulasan dengan bahasa baku."],
      ["#inp-informal", "Versi informal", "Tulis ulasan yang sama dengan gaya informal atau singkatan."],
      ["#btn-pasang", "Bandingkan", "Klik untuk melihat apakah label model berubah hanya karena gaya bahasanya berbeda."],
      ["#btn-bias", "Uji banyak pasangan", "Klik untuk menguji semua pasangan kalimat sekaligus, tanpa dan dengan normalisasi, sehingga efek mitigasinya terlihat."]
    ]
  };

  function sudah(tab) { try { return localStorage.getItem("panduan_kel17_" + tab) === "1"; } catch (e) { return false; } }
  function tandai(tab) { try { localStorage.setItem("panduan_kel17_" + tab, "1"); } catch (e) {} }

  var aktif = null;

  function tutup() {
    ["tur-sorot", "tur-kotak"].forEach(function (id) { var el = document.getElementById(id); if (el) el.remove(); });
    window.removeEventListener("resize", posisikan); window.removeEventListener("scroll", posisikan, true);
    if (aktif) tandai(aktif.tab);
    aktif = null;
  }

  function posisikan() {
    if (!aktif) return;
    var target = document.querySelector(aktif.langkah[aktif.i][0]);
    var sorot = document.getElementById("tur-sorot"), kotak = document.getElementById("tur-kotak");
    if (!target || !sorot || !kotak) return;
    var r = target.getBoundingClientRect(), pad = 6;
    sorot.style.top = (r.top - pad) + "px"; sorot.style.left = (r.left - pad) + "px";
    sorot.style.width = (r.width + pad * 2) + "px"; sorot.style.height = (r.height + pad * 2) + "px";
    var kh = kotak.offsetHeight, kw = kotak.offsetWidth;
    var top = r.bottom + 14;
    if (top + kh > window.innerHeight - 10) top = Math.max(10, r.top - kh - 14);
    var left = Math.min(Math.max(10, r.left), window.innerWidth - kw - 10);
    kotak.style.top = top + "px"; kotak.style.left = left + "px";
  }

  function tampil() {
    var l = aktif.langkah[aktif.i];
    var target = document.querySelector(l[0]);
    if (!target) { if (aktif.i < aktif.langkah.length - 1) { aktif.i++; return tampil(); } return tutup(); }
    target.scrollIntoView({ block: "center", behavior: "smooth" });
    var kotak = document.getElementById("tur-kotak");
    var akhir = aktif.i === aktif.langkah.length - 1;
    kotak.innerHTML =
      '<div class="tur-langkah">Langkah ' + (aktif.i + 1) + " dari " + aktif.langkah.length + "</div>" +
      "<h4>" + l[1] + "</h4><p>" + l[2] + "</p>" +
      '<div class="tur-aksi"><button class="tur-lewati">Lewati</button><span>' +
      (aktif.i > 0 ? '<button class="tur-kembali">Kembali</button> ' : "") +
      '<button class="tur-lanjut">' + (akhir ? "Selesai" : "Lanjut") + "</button></span></div>";
    kotak.querySelector(".tur-lewati").onclick = tutup;
    kotak.querySelector(".tur-lanjut").onclick = function () { if (akhir) tutup(); else { aktif.i++; tampil(); } };
    var kembali = kotak.querySelector(".tur-kembali");
    if (kembali) kembali.onclick = function () { aktif.i--; tampil(); };
    setTimeout(posisikan, 350); posisikan();
  }

  function mulai(tab, paksa) {
    if (!TUR[tab] || (!paksa && sudah(tab)) || aktif) return;
    aktif = { tab: tab, langkah: TUR[tab], i: 0 };
    var sorot = document.createElement("div"); sorot.id = "tur-sorot";
    var kotak = document.createElement("div"); kotak.id = "tur-kotak";
    document.body.appendChild(sorot); document.body.appendChild(kotak);
    window.addEventListener("resize", posisikan); window.addEventListener("scroll", posisikan, true);
    tampil();
  }

  function tabAktif() {
    var t = document.querySelector('button[role="tab"][aria-selected="true"]');
    return t ? t.textContent.trim() : "Satu Ulasan";
  }

  window.panduanUlang = function () { tutup(); mulai(tabAktif(), true); };

  document.addEventListener("click", function (e) {
    var t = e.target.closest && e.target.closest('button[role="tab"]');
    if (!t) return;
    var nama = t.textContent.trim();
    if (aktif && aktif.tab !== nama) tutup();
    setTimeout(function () { mulai(nama, false); }, 500);
  }, true);

  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && aktif) tutup(); });

  var tunggu = setInterval(function () {
    if (document.querySelector("#pilih-model") && document.querySelector('button[role="tab"]')) {
      clearInterval(tunggu);
      setTimeout(function () { mulai(tabAktif(), false); }, 600);
    }
  }, 300);
})();
</script>
'''

_GAYA = {"theme": TEMA, "css": CSS, "head": PANDUAN_JS}
_GAYA_DI_BLOCKS = {k: v for k, v in _GAYA.items() if k in _PARAM_BLOCKS}
_GAYA_DI_LAUNCH = {k: v for k, v in _GAYA.items() if k not in _PARAM_BLOCKS}

with gr.Blocks(title="Sentimen Ulasan Shopee - Kel 17", analytics_enabled=False,
               delete_cache=(600, 600), **_GAYA_DI_BLOCKS) as demo:
    gr.HTML(BANNER)

    with gr.Row(elem_classes="panel-atur"):
        pilih_model = gr.Dropdown(PILIHAN_MODEL, value=MODEL_DEFAULT, label="Model", scale=1, elem_id="pilih-model")
        pakai_normalisasi = gr.Checkbox(
            elem_id="cek-normalisasi",
            value=False, label="Normalisasi singkatan (mitigasi bias gaya bahasa)", scale=2,
            info="Ubah singkatan/slang ke bentuk baku sebelum diprediksi, misalnya 'bgs bgt' → 'bagus banget'",
        )

    with gr.Tab("Satu Ulasan"):
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="Teks ulasan", lines=5, elem_id="inp-satu",
                                 placeholder="contoh: barangnya bagus bgt, pengiriman cepat")
                btn = gr.Button("Analisis", variant="primary", elem_id="btn-satu")
                gr.Examples(
                    ["Barangnya bagus banget, packing rapi, pengiriman cepat. Recommended!",
                     "sptunya empuk bgt, dipake seharian ga lecet 😍",
                     "Barang sesuai pesanan.",
                     "bagus sih tp pengirimannya lama bgt",
                     "brg rusak, chat ga dibales, kecewa bgt",
                     "Saya kecewa, ukuran yang dikirim tidak sesuai dengan pesanan."],
                    inp, label="Contoh ulasan (klik untuk mengisi)",
                )
            with gr.Column(scale=2):
                out_info = gr.HTML(elem_id="hasil-satu", value='<div class="kartu"><div class="judul">Hasil sentimen</div>'
                                   '<div class="kecil" style="margin-top:6px">Hasil akan muncul di sini.</div></div>')
                out_skor = gr.Label(label="Skor tiap label", num_top_classes=3)
        btn.click(analisis_satu, [inp, pilih_model, pakai_normalisasi], [out_skor, out_info])

    with gr.Tab("Banyak Ulasan"):
        gr.Markdown(
            "Ketik beberapa ulasan (satu per baris) **atau** upload file Excel/CSV dengan kolom "
            "`Teks Ulasan`. Jika ada kolom `Label`, akurasi, precision, recall, F1, dan confusion "
            "matrix akan dihitung."
        )
        with gr.Row():
            with gr.Column():
                inp_banyak = gr.Textbox(label="Ulasan (satu per baris)", lines=6, elem_id="inp-banyak")
                btn_teks = gr.Button("Analisis teks", variant="primary")
                gr.Examples(
                    ["tasnya cantik, muat banyak barang\nsesuai pesanan\ntalinya putus baru 3 hari dipake\n"
                     "bagus tp pengirimannya lama\nserumnya cocok di kulitku, jerawat kempes\nmaskernya bau dan tipis bgt"],
                    inp_banyak, label="Contoh beberapa ulasan (klik untuk mengisi)",
                )
            with gr.Column():
                inp_file = gr.File(label="Upload .xlsx / .csv", file_types=[".xlsx", ".csv"], elem_id="inp-file",
                                   type="filepath")
                btn_file = gr.Button("Analisis file", variant="primary")
                btn_dataset = gr.Button("Evaluasi dataset kelompok", variant="primary", elem_id="btn-dataset")
        out_ringkas = gr.HTML()
        with gr.Row():
            out_kelas = gr.Dataframe(label="Metrik per kelas")
            out_cm = gr.Plot(label="Confusion matrix")
        out_tabel = gr.Dataframe(label="Hasil per ulasan", wrap=True)
        keluaran = [out_ringkas, out_tabel, out_kelas, out_cm]
        btn_teks.click(analisis_teks_banyak, [inp_banyak, pilih_model, pakai_normalisasi], keluaran)
        btn_file.click(analisis_file, [inp_file, pilih_model, pakai_normalisasi], keluaran)
        btn_dataset.click(evaluasi_dataset_kelompok, [pilih_model, pakai_normalisasi], keluaran)

        gr.Markdown("### Perbandingan RoBERTa vs IndoBERT\n"
                    "Membandingkan kedua model pada dataset kelompok, tanpa dan dengan normalisasi. "
                    "Proses ini menjalankan 4 kali evaluasi, tunggu sebentar.")
        btn_banding = gr.Button("Perbandingan RoBERTa vs IndoBERT", variant="primary", elem_id="btn-banding")
        out_banding = gr.Dataframe(label="Perbandingan model", visible=False)
        btn_banding.click(bandingkan_model, None, out_banding)

    with gr.Tab("Uji Bias Gaya Bahasa"):
        gr.Markdown(
            "Bandingkan prediksi untuk ulasan yang **isinya sama** tetapi ditulis dengan gaya "
            "**baku** dan **informal/singkatan**. Model yang adil seharusnya memberi label yang sama. "
            "Centang **Normalisasi singkatan** di atas untuk mencoba mitigasinya."
        )
        with gr.Row():
            inp_baku = gr.Textbox(label="Versi baku", lines=3, elem_id="inp-baku",
                                  placeholder="Barangnya sangat bagus dan pengirimannya cepat.")
            inp_informal = gr.Textbox(label="Versi informal / singkatan", lines=3, elem_id="inp-informal",
                                      placeholder="brgnya bgs bgt, ngirimnya cpt")
        btn_pasang = gr.Button("Bandingkan", variant="primary", elem_id="btn-pasang")
        gr.Examples(
            [["Barangnya sangat bagus dan pengirimannya cepat.", "brgnya bgs bgt, ngirimnya cpt"],
             ["Barang sesuai dengan pesanan.", "brg sesuai pesenan"],
             ["Kualitasnya bagus, tetapi pengirimannya lama.", "kualitas ok sih tp ngirimnya lamaa"],
             ["Barang yang saya terima rusak dan penjual tidak membalas pesan.",
              "brg nyampe rusak, chat ga dibales"]],
            [inp_baku, inp_informal], label="Contoh pasangan (klik untuk mengisi)",
        )
        out_pasang = gr.HTML()
        btn_pasang.click(uji_satu_pasang, [inp_baku, inp_informal, pilih_model, pakai_normalisasi],
                         out_pasang)

        gr.Markdown("### Uji banyak pasangan sekaligus dan efek mitigasi\n"
                    "Kolom file: `Teks Baku` dan `Teks Informal`. Dijalankan otomatis tanpa dan "
                    "dengan normalisasi. Jika tidak ada file yang diupload, dipakai file uji bias kelompok.")
        inp_file_bias = gr.File(label="Upload .xlsx / .csv (opsional)", file_types=[".xlsx", ".csv"],
                                type="filepath")
        btn_bias = gr.Button("Jalankan uji bias", variant="primary", elem_id="btn-bias")
        out_bias_ringkas = gr.HTML()
        out_bias_tanpa = gr.Dataframe(label="Tanpa normalisasi", wrap=True)
        out_bias_dengan = gr.Dataframe(label="Dengan normalisasi (mitigasi)", wrap=True)
        btn_bias.click(uji_file_bias, [inp_file_bias, pilih_model],
                       [out_bias_ringkas, out_bias_tanpa, out_bias_dengan])


if __name__ == "__main__":
    demo.launch(**_GAYA_DI_LAUNCH)