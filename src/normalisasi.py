import re

KAMUS = {
    # kata umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "ngga": "tidak", "enggak": "tidak", "g": "tidak", "kagak": "tidak", "ndak": "tidak",
    "tp": "tapi", "tpi": "tapi", "tapii": "tapi", "krn": "karena", "karna": "karena",
    "kalo": "kalau", "klo": "kalau", "kl": "kalau", "jd": "jadi", "jdi": "jadi",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah", "dah": "sudah", "blm": "belum",
    "belom": "belum", "lg": "lagi", "lgi": "lagi", "aja": "saja", "aj": "saja",
    "ajah": "saja", "sm": "sama", "ama": "sama", "dr": "dari", "dri": "dari",
    "pd": "pada", "jg": "juga", "jga": "juga", "bs": "bisa", "bsa": "bisa",
    "hrs": "harus", "msh": "masih", "masi": "masih", "bnyk": "banyak", "byk": "banyak",
    "bnyak": "banyak", "sy": "saya", "aq": "aku", "ak": "aku", "gw": "saya",
    "gue": "saya", "km": "kamu", "kak": "kakak", "ka": "kakak", "min": "admin",
    "gan": "juragan", "sih": "", "sihh": "", "deh": "", "dong": "", "donk": "",
    "kok": "", "nih": "ini", "tuh": "itu", "gitu": "begitu", "gini": "begini",
    "emg": "memang", "emang": "memang", "smg": "semoga", "moga": "semoga",
    "semuga": "semoga", "trs": "terus", "trus": "terus", "skrg": "sekarang",
    "skrng": "sekarang", "td": "tadi", "bln": "bulan", "hr": "hari", "thn": "tahun",
    "cm": "cuma", "cmn": "cuma", "cuman": "cuma", "doang": "saja", "pdhl": "padahal",
    "kyk": "seperti", "kek": "seperti", "kayak": "seperti", "ky": "seperti",
    "spt": "seperti", "gmn": "bagaimana", "gimana": "bagaimana", "knp": "kenapa",
    "napa": "kenapa", "ap": "apa", "ad": "ada", "adlh": "adalah", "org": "orang",
    "tau": "tahu", "liat": "lihat", "pake": "pakai", "pakek": "pakai", "make": "pakai",
    "dipake": "dipakai", "dipakek": "dipakai", "makenya": "memakainya",
    "trima": "terima", "makasih": "terima kasih", "mksh": "terima kasih",
    "thx": "terima kasih", "thanks": "terima kasih", "tq": "terima kasih",
    # belanja / ulasan
    "brg": "barang", "brng": "barang", "barng": "barang", "bgs": "bagus",
    "bgus": "bagus", "bgt": "banget", "bngt": "banget", "bget": "banget",
    "bangett": "banget", "bangeet": "banget", "mantul": "mantap betul",
    "mantep": "mantap", "cpt": "cepat", "cepet": "cepat", "cpet": "cepat",
    "lmbt": "lambat", "lama": "lama", "lamaa": "lama", "lmyn": "lumayan",
    "lumyan": "lumayan", "ok": "oke", "okey": "oke", "okee": "oke", "oky": "oke",
    "sesuai": "sesuai", "ssuai": "sesuai", "pesenan": "pesanan", "psnan": "pesanan",
    "pesen": "pesan", "dipesen": "dipesan", "ngirim": "mengirim",
    "ngirimnya": "pengirimannya", "dikirimin": "dikirimkan", "nyampe": "sampai",
    "nyampenya": "sampainya", "sampe": "sampai", "dtg": "datang", "dateng": "datang",
    "dtng": "datang", "pengiriman": "pengiriman", "pngiriman": "pengiriman",
    "packing": "pengemasan", "pakingan": "kemasan", "packingnya": "pengemasannya",
    "seller": "penjual", "sellernya": "penjualnya", "kurir": "kurir",
    "ori": "asli", "original": "asli", "kw": "palsu", "rekomen": "direkomendasikan",
    "recommended": "direkomendasikan", "rekomended": "direkomendasikan",
    "recomended": "direkomendasikan", "worth": "sepadan", "worthit": "sepadan",
    "jelek": "jelek", "jlek": "jelek", "jeleg": "jelek", "rusak": "rusak",
    "rsk": "rusak", "kecil": "kecil", "kcil": "kecil", "kekecilan": "terlalu kecil",
    "kegedean": "terlalu besar", "kebesaran": "terlalu besar", "murce": "murah",
    "murmer": "murah meriah", "mahal": "mahal", "mhl": "mahal", "ongkir": "ongkos kirim",
    "chat": "pesan", "cht": "pesan", "dibales": "dibalas", "bales": "balas",
    "respon": "respons", "fast": "cepat", "slow": "lambat", "size": "ukuran",
    "sz": "ukuran", "uk": "ukuran", "warnanya": "warnanya", "wrn": "warna",
    "sptu": "sepatu", "sptunya": "sepatunya", "bju": "baju", "tas": "tas",
    "suka": "suka", "skaa": "suka", "kecewa": "kecewa", "kcewa": "kecewa",
    "nyesel": "menyesal", "nyesal": "menyesal", "gpp": "tidak apa-apa",
    "gapapa": "tidak apa-apa", "biasa": "biasa",
    "standar": "standar", "parah": "parah", "keren": "keren", "kece": "keren",
    "cakep": "cantik", "lucuu": "lucu", "adem": "sejuk",
    "lbh": "lebih", "smsk": "sama sekali", "jmlh": "jumlah", "gmbr": "gambar",
    "gbr": "gambar", "hrg": "harga", "hrga": "harga", "rapih": "rapi",
    "jaitan": "jahitan", "rada": "agak", "bikin": "membuat", "lipen": "lipstik",
    "dikit": "sedikit", "dkit": "sedikit", "gede": "besar", "bener": "benar",
    "beneran": "benar-benar", "bnr": "benar", "ngecewain": "mengecewakan",
    "nunggu": "menunggu", "dibenerin": "diperbaiki", "dicek": "diperiksa",
    "dlu": "dulu", "dl": "dulu", "mo": "mau", "mw": "mau", "pengen": "ingin",
}

FRASA = {
    r"\bb aja\b": "biasa saja",
    r"\bbiasa aja\b": "biasa saja",
    r"\bsize chart\b": "tabel ukuran",
    r"\bworth it to buy\b": "layak dibeli",  # harus sebelum "worth it"
    r"\bworth it\b": "sepadan",
}

# Kata (huruf/angka, boleh bersambung "-") atau kumpulan tanda baca/emoji
_POLA_KATA = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[^\sA-Za-z0-9]+")


def _ganti_kata(kata: str) -> str:
    """Ganti satu kata jika ada di kamus. Kata yang tidak diganti dibiarkan
    persis seperti aslinya (termasuk huruf besar), supaya normalisasi hanya
    mengubah singkatan/slang dan tidak mengubah hal lain."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", kata):
        return kata  # tanda baca / emoji dibiarkan
    kecil = kata.lower()
    # kata ulang dengan angka 2: "sobek2" -> "sobek-sobek"
    m = re.fullmatch(r"([a-z]+)2", kecil)
    if m:
        dasar = _ganti_kata(m.group(1))
        return f"{dasar}-{dasar}"
    if kecil in KAMUS:
        # entri yang sudah baku (mis. "kecewa": "kecewa") tidak mengubah huruf besar
        return kata if KAMUS[kecil] == kecil else KAMUS[kecil]
    # akhiran -nya / -ny: "brgnya" -> "barangnya"
    for akhiran in ("nya", "ny"):
        if kecil.endswith(akhiran) and kecil[: -len(akhiran)] in KAMUS:
            dasar = KAMUS[kecil[: -len(akhiran)]]
            return f"{dasar}nya" if dasar else kata
    return kata


def normalisasi_teks(teks: str) -> str:
    """Kembalikan teks yang singkatan/slang-nya sudah diubah ke bentuk baku.

    Catatan:
    - Huruf besar/kecil TIDAK diubah untuk kata yang bukan singkatan, karena
      model RoBERTa membedakan huruf besar dan kecil. Dengan begitu, perubahan
      hasil prediksi benar-benar karena singkatan yang dinormalisasi.
    - Huruf berulang hanya dipendekkan untuk huruf (bukan angka), supaya
      "baguuus" -> "bagus" tetapi "150000" tetap "150000".
    """
    teks = str(teks)
    teks = re.sub(r"([A-Za-z])\1{2,}", r"\1", teks)  # huruf berulang >2 kali
    for pola, ganti in FRASA.items():
        teks = re.sub(pola, ganti, teks, flags=re.IGNORECASE)
    potongan = [_ganti_kata(k) for k in _POLA_KATA.findall(teks)]
    hasil = ""
    for p in potongan:
        if not p:
            continue  # kata pengisi yang dihapus (sih, deh, dong, ...)
        # spasi sebelum token, kecuali tanda baca penutup atau setelah kurung buka
        if hasil and not re.match(r"[,.!?;:)\]]", p) and not hasil.endswith(("(", "[")):
            hasil += " "
        hasil += p
    return re.sub(r"\s+", " ", hasil).strip()