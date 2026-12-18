from src.normalisasi import normalisasi_teks

# Nama tampilan -> nama model di Hugging Face
MODEL_TERSEDIA = {
    "RoBERTa": "w11wo/indonesian-roberta-base-sentiment-classifier",
    "IndoBERT": "mdhugol/indonesia-bert-sentiment-classification",
}
MODEL_DEFAULT = "RoBERTa"

LABEL_VALID = ["positif", "netral", "negatif"]

# Urutan label sesuai contoh kode pada kartu model di Hugging Face.
PETA_LABEL_ANGKA = {
    "mdhugol/indonesia-bert-sentiment-classification": {
        "LABEL_0": "positif",
        "LABEL_1": "netral",
        "LABEL_2": "negatif",
    },
}


def nama_hf(model: str) -> str:
    """Terima nama tampilan ('RoBERTa') atau nama Hugging Face, kembalikan nama Hugging Face."""
    return MODEL_TERSEDIA.get(model, model)


def seragamkan_label(label: str, model: str = MODEL_DEFAULT) -> str:
    """Ubah label bawaan model ke positif/netral/negatif."""
    peta = PETA_LABEL_ANGKA.get(nama_hf(model), {})
    if label in peta:
        return peta[label]
    teks = label.lower()
    if teks.startswith("pos"):
        return "positif"
    if teks.startswith("neu") or teks.startswith("net"):
        return "netral"
    if teks.startswith("neg"):
        return "negatif"
    raise ValueError(
        f"Label model '{label}' tidak dikenali. Tambahkan ke PETA_LABEL_ANGKA di src/model.py."
    )


_MODEL_AKTIF = {}


def muat_model(model: str = MODEL_DEFAULT):
    """Memuat pipeline model (unduhan pertama sekitar 500 MB per model).

    Hanya satu model disimpan di memori: saat berganti model, model lama dilepas
    dulu supaya RAM laptop tidak penuh.
    """
    nama = nama_hf(model)
    if nama in _MODEL_AKTIF:
        return _MODEL_AKTIF[nama]
    if _MODEL_AKTIF:
        import gc

        _MODEL_AKTIF.clear()
        gc.collect()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    try:
        # Model sudah pernah diunduh: pakai salinan lokal tanpa menghubungi internet
        tok = AutoTokenizer.from_pretrained(nama, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(nama, local_files_only=True)
    except Exception:
        # Belum ada di komputer: unduh dari Hugging Face (sekali saja)
        tok = AutoTokenizer.from_pretrained(nama)
        mdl = AutoModelForSequenceClassification.from_pretrained(nama)
    _MODEL_AKTIF[nama] = pipeline("text-classification", model=mdl, tokenizer=tok, top_k=None)
    return _MODEL_AKTIF[nama]


def prediksi_banyak(daftar_teks, model: str = MODEL_DEFAULT, normalisasi: bool = False,
                    batch_size: int = 8) -> list[dict]:
    """Prediksi banyak teks sekaligus.

    normalisasi=True: singkatan/slang diubah dulu ke bentuk baku (fitur mitigasi bias).
    Mengembalikan list dict: {"label", "keyakinan", "skor", "teks_diproses"}.
    """
    daftar_teks = [str(t) for t in daftar_teks]
    if not daftar_teks:
        return []
    teks_masuk = [normalisasi_teks(t) for t in daftar_teks] if normalisasi else daftar_teks
    clf = muat_model(model)
    keluaran = clf(teks_masuk, batch_size=batch_size, truncation=True, max_length=512)
    hasil = []
    for teks, item in zip(teks_masuk, keluaran):
        if isinstance(item, dict):  # sebagian versi transformers mengembalikan dict tunggal
            item = [item]
        skor_mentah = {seragamkan_label(h["label"], model): float(h["score"]) for h in item}
        skor = {lab: skor_mentah.get(lab, 0.0) for lab in LABEL_VALID}
        label = max(skor, key=skor.get)
        hasil.append({"label": label, "keyakinan": skor[label], "skor": skor,
                      "teks_diproses": teks})
    return hasil


def prediksi(teks: str, model: str = MODEL_DEFAULT, normalisasi: bool = False) -> dict:
    """Prediksi satu teks."""
    return prediksi_banyak([teks], model=model, normalisasi=normalisasi)[0]