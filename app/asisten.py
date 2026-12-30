"""Asisten tanya jawab untuk halaman AI Studio.

Ada dua mode:
1. Mode LLM, bila kunci API diisi di Streamlit Secrets. Pertanyaan dikirim ke layanan LLM bersama
   ringkasan hasil penelitian, sehingga jawabannya berpijak pada angka yang sebenarnya.
2. Mode ringkasan, bila kunci belum diisi atau layanan LLM sedang gagal. Jawaban disusun langsung
   dari berkas hasil eksperimen, tanpa LLM.

Isi Streamlit Secrets (atau .streamlit/secrets.toml di komputer sendiri, jangan di-commit):
    LLM_API_KEY = "..."
    LLM_MODEL = "gemini-3.5-flash-lite"       # opsional
    LLM_API_BASE = "https://..."              # opsional, layanan lain dengan format chat/completions
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from common import CLASS_LABEL_ID, FEATURES, MODEL_CODES, MODEL_LABEL, angka, angka_ringkas, feature_label, load_metadata, load_results

API_BASE_BAWAAN = "https://generativelanguage.googleapis.com/v1beta/openai"
MODEL_BAWAAN = "gemini-3.5-flash-lite"
MAKS_RIWAYAT = 6

PERINTAH = """Kamu adalah asisten di aplikasi skrining risiko ibu hamil, hasil penelitian mata kuliah Penambangan Data.
Jawab dalam bahasa Indonesia yang sederhana, paling banyak 150 kata.
Aturan:
- Angka tentang dataset, model, dan prediksi hanya boleh diambil dari KONTEKS. Bila tidak ada di KONTEKS, katakan tidak tahu.
- Konsep umum data mining boleh dijelaskan dengan pengetahuanmu sendiri.
- Jangan memberi diagnosis, dosis obat, atau saran pengobatan. Untuk keluhan kesehatan, sarankan menghubungi bidan atau dokter.
- Tolak dengan sopan pertanyaan yang tidak berkaitan dengan penelitian ini, data mining, atau skrining kehamilan."""


class LayananGagal(Exception):
    """Layanan LLM tidak bisa menjawab. Pesannya aman ditampilkan ke pengguna."""


# ----------------------------------------------------------------------------- jawaban dari hasil penelitian
def persen(x: float, d: int = 1) -> str:
    return angka(100 * x, d) + "%"


@st.cache_data
def jawaban_siap() -> dict[str, dict]:
    """Jawaban per topik. Semua angka dibaca dari berkas hasil, tidak ada yang ditulis manual."""
    res, meta = load_results(), load_metadata()
    kode = meta["model_rekomendasi"]
    nama = MODEL_LABEL[kode]
    ci = res["interval"].set_index(["model", "metrik"])
    prof, seg, acuan = res["profil"], res["segmen"], res["meta_uas"]
    ringkas = res["ringkasan"]
    b = ringkas[(ringkas.skenario == "B") & (ringkas.konfigurasi == "tuned")].set_index("model")
    a = ringkas[(ringkas.skenario == "A") & (ringkas.konfigurasi == "tuned")].set_index("model")
    dasar = ringkas[(ringkas.skenario == "B") & (ringkas.model == "BASELINE")].iloc[0]
    naik = (a.f1_macro_mean - b.f1_macro_mean).sort_values(ascending=False)
    penting = res["kepentingan"][res["kepentingan"].model == kode].sort_values("penurunan_f1", ascending=False)
    amb = res["ambang"][(res["ambang"].model == kode)].set_index("kapasitas").loc[acuan["kapasitas_acuan"]]
    kel = res["kelompok"]
    kel = kel[(kel.model == kode) & (kel.aturan == "Kelas paling mungkin") & (kel.ukuran == "alarm_keliru")].set_index("kelompok")
    salinan = res["meta"]["baris_uji_dengan_salinan_di_data_latih"]["A"]["rata2_persen"]
    top = seg.sort_values("persen_high").iloc[-1]

    uji = res["uji"][(res["uji"].skenario == "B") & (res["uji"].metrik == "f1_macro") & ~res["uji"]["signifikan_0.05"]]
    setara = [m for m in MODEL_CODES if ((uji.model_1 == kode) & (uji.model_2 == m) | (uji.model_1 == m) & (uji.model_2 == kode)).any()]
    urut = b.loc[MODEL_CODES].sort_values("f1_macro_mean", ascending=False)
    return {
        "Model mana yang terbaik?": {
            "kunci": "model algoritma terbaik rekomendasi akurasi f1 recall skor kinerja bagus banding random forest tree bayes knn regression",
            "isi": f"Model yang direkomendasikan adalah **{nama}** dengan macro-F1 {angka(ci.loc[(kode, 'f1_macro'), 'rata2'])} dan recall "
                   f"Risiko Tinggi {angka(ci.loc[(kode, 'recall_high'), 'rata2'])} pada data tanpa duplikat.\n\n"
                   + "\n".join(f"- {MODEL_LABEL[m]}: macro-F1 {angka(r.f1_macro_mean)}, recall Risiko Tinggi {angka(r.recall_high_mean)}"
                               for m, r in urut.iterrows())
                   + f"\n- Baseline (kelas mayoritas): macro-F1 {angka(dasar.f1_macro_mean)}, recall Risiko Tinggi "
                     f"{angka(dasar.recall_high_mean)}\n\nAturan pemilihannya: ambil macro-F1 tertinggi beserta model lain yang selisihnya "
                     "tidak signifikan, lalu pilih yang recall Risiko Tingginya paling tinggi."
                   + (f" Selisih macro-F1 {nama} dengan {' dan '.join(MODEL_LABEL[m] for m in setara)} belum signifikan." if setara else ""),
        },
        "Mengapa duplikat dihapus?": {
            "kunci": "duplikat duplikasi salinan bocor kebocoran leakage hapus skenario mentah dataset kualitas mutu data uji latih",
            "isi": f"Dari {angka(prof['n_baris_mentah'], 0)} baris, {prof['n_duplikat_eksak']} baris ({angka(prof['persen_duplikat'], 1)}%) adalah "
                   f"salinan persis. Bila tidak dihapus, rata-rata {angka(salinan, 1)}% baris uji punya salinan di data latih, "
                   "sehingga model cukup menghafal. Akibatnya macro-F1 "
                   f"{MODEL_LABEL[naik.index[0]]} terlihat {angka(naik.iloc[0])} lebih tinggi daripada kemampuan sebenarnya.",
        },
        "Atribut apa yang paling berpengaruh?": {
            "kunci": "atribut fitur faktor penting pengaruh berpengaruh penentu gula tekanan darah usia suhu denyut global",
            "isi": f"Pada model {nama}, pengaruh atribut diukur dari turunnya macro-F1 saat nilainya diacak:\n\n"
                   + "\n".join(f"{i}. {feature_label(r.atribut)}: {angka(r.penurunan_f1, 3, True)}" for i, r in enumerate(penting.itertuples(), 1))
                   + "\n\nAngka positif berarti kinerja model turun bila atribut itu dirusak.",
        },
        "Bagaimana ambangnya ditentukan?": {
            "kunci": "ambang threshold kapasitas batas bidan tindak lanjut prioritas didahulukan roc kurva presisi biaya",
            "isi": f"Ambang dipilih supaya jumlah ibu yang ditandai sesuai kapasitas bidan. Untuk kapasitas {acuan['kapasitas_acuan']} dari 100 ibu, "
                   f"ambang peluangnya {angka(amb.ambang_final, 2)}. Pada data uji, {persen(amb.ditandai_rata2)} ibu ditandai, "
                   f"{persen(amb.recall_rata2)} ibu berisiko tinggi ditemukan, dan {persen(amb.presisi_rata2)} dari yang ditandai memang berisiko tinggi.",
        },
        "Apakah alarm kelirunya merata?": {
            "kunci": "alarm keliru salah adil merata kelompok usia bias tua muda 35 false positive",
            "isi": f"Pada model {nama}, alarm keliru untuk ibu 35 tahun ke atas {persen(kel.nilai['35_ke_atas'])}, sedangkan untuk "
                   f"ibu di bawah 35 tahun {persen(kel.nilai['di_bawah_35'])}. Selisihnya {angka(100 * kel.nilai['selisih'], 1, True)} poin persen "
                   f"(rentang 95% {angka(100 * kel.bawah['selisih'], 1, True)} sampai {angka(100 * kel.atas['selisih'], 1, True)}). "
                   + ("Rentangnya tidak melewati nol, jadi alarm kelirunya memang tidak merata."
                      if kel.bawah["selisih"] > 0 or kel.atas["selisih"] < 0 else
                      "Rentangnya masih melewati nol, jadi belum bisa dipastikan apakah perbedaan itu nyata atau kebetulan."),
        },
        "Apa saja segmen pasiennya?": {
            "kunci": "segmen segmentasi kelompok klaster cluster kmeans k-means tak terawasi unsupervised",
            "isi": f"K-Means membentuk {len(seg)} segmen tanpa melihat label risiko:\n\n"
                   + "\n".join(f"- Segmen {r.segmen}: {r.jumlah_baris} baris, median usia {angka_ringkas(r.Age)} tahun, tekanan darah "
                               f"{angka_ringkas(r.SystolicBP)}/{angka_ringkas(r.DiastolicBP)} mmHg, gula darah {angka_ringkas(r.BS)} mmol/L, "
                               f"suhu {angka_ringkas(r.BodyTemp)} °F, {angka(r.persen_high, 1)}% Risiko Tinggi" for r in seg.itertuples())
                   + f"\n\nSegmen {top.segmen} paling perlu diperhatikan.",
        },
        "Bagaimana model dipantau?": {
            "kunci": "psi pantau pemantauan geser pergeseran drift stabil monitoring perbarui latih ulang",
            "isi": "Setiap bulan, sebaran data baru dibandingkan dengan data latih memakai PSI. Nilai di bawah 0,10 berarti stabil, 0,10 sampai 0,25 "
                   "perlu diperhatikan, dan di atas 0,25 berarti bergeser sehingga alat ukur, satuan, serta kelompok pasien harus diperiksa. "
                   "Pemeriksaan sebaiknya memakai minimal 100 baris. Alatnya ada di halaman Prediksi, tab Pemantauan data.",
        },
        "Apa batasan model ini?": {
            "kunci": "batas batasan keterbatasan kelemahan kurang indonesia bangladesh validasi diagnosis percaya",
            "isi": f"Data berasal dari pedesaan Bangladesh dan hanya {prof['n_baris_unik']} baris unik, sehingga model belum tentu cocok untuk ibu hamil di "
                   f"Indonesia. Ada {prof['n_vektor_konflik']} kombinasi atribut yang labelnya berbeda, artinya pelabelan sumbernya tidak selalu "
                   f"konsisten. Recall Risiko Sedang juga rendah ({angka(b.loc[kode, 'recall_mid_mean'])}). Hasilnya hanya alat bantu skrining, "
                   "bukan diagnosis.",
        },
    }


TOPIK_PREDIKSI = "Mengapa prediksi terakhir seperti itu?"
KUNCI_PREDIKSI = "prediksi terakhir mengapa kenapa alasan hasil pasien ini tadi seperti itu lokal penjelasan"


def jelaskan_prediksi(p: dict | None) -> str:
    if not p:
        return "Belum ada prediksi di sesi ini. Buka halaman **Prediksi**, isi data pemeriksaan, lalu kembali ke sini."
    urut = sorted(p["kontribusi"].items(), key=lambda kv: -abs(kv[1]))
    baris = [f"- {feature_label(f)} = {angka_ringkas(round(p['atribut'][f], 2))}: {angka(100 * k, 1, True)} poin persen" for f, k in urut]
    teks = (f"{p['model']} memprediksi **{p['prediksi']}**. Peluang Risiko Tinggi {persen(p['peluang'][CLASS_LABEL_ID['high risk']])}, "
            f"sedangkan rata-rata data latih {persen(p['rata2_latar'])}. Pergeserannya berasal dari:\n\n" + "\n".join(baris))
    if p["di_luar_data_latih"]:
        teks += "\n\nPrediksi ini kurang dapat diandalkan karena ada nilai di luar rentang data latih."
    return teks


def _kata(teks: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\-]{3,}", teks.lower()))


def jawab_dari_hasil(tanya: str, prediksi: dict | None) -> str:
    """Memilih topik yang kata kuncinya paling banyak cocok dengan pertanyaan."""
    siap = jawaban_siap()
    if tanya == TOPIK_PREDIKSI:
        return jelaskan_prediksi(prediksi)
    if tanya in siap:
        return siap[tanya]["isi"]
    kata = _kata(tanya) - {"apa", "yang", "dan", "ini", "itu", "saja", "bagaimana", "apakah", "untuk", "dari", "pada", "model"}
    skor = {j: len(kata & _kata(v["kunci"])) for j, v in siap.items()}
    skor[TOPIK_PREDIKSI] = len(kata & _kata(KUNCI_PREDIKSI))
    terbaik = max(skor, key=skor.get)
    if skor[terbaik] == 0:
        return ("Pertanyaan itu belum bisa dijawab dalam mode ringkasan. Topik yang tersedia:\n\n"
                + "\n".join(f"- {j}" for j in [*siap, TOPIK_PREDIKSI]))
    return jelaskan_prediksi(prediksi) if terbaik == TOPIK_PREDIKSI else siap[terbaik]["isi"]


# ----------------------------------------------------------------------------- mode LLM
def konfigurasi_llm() -> dict | None:
    try:
        kunci = st.secrets.get("LLM_API_KEY", "")
    except StreamlitSecretNotFoundError:
        return None
    if not kunci:
        return None
    return {"kunci": kunci, "model": st.secrets.get("LLM_MODEL", MODEL_BAWAAN),
            "base": st.secrets.get("LLM_API_BASE", API_BASE_BAWAAN).rstrip("/")}


def konteks(prediksi: dict | None) -> str:
    bagian = [f"## {judul}\n{v['isi']}" for judul, v in jawaban_siap().items()]
    bagian.append("## Atribut\n" + ", ".join(feature_label(f) for f in FEATURES))
    bagian.append(f"## {TOPIK_PREDIKSI}\n{jelaskan_prediksi(prediksi)}")
    return "\n\n".join(bagian)


def tanya_llm(riwayat: list[dict], prediksi: dict | None, konfigurasi: dict) -> Iterator[str]:
    """Mengalirkan jawaban LLM potongan demi potongan."""
    pesan = [{"role": "system", "content": f"{PERINTAH}\n\nKONTEKS\n{konteks(prediksi)}"}]
    pesan += [{"role": m["role"], "content": m["content"]} for m in riwayat[-MAKS_RIWAYAT:]]
    try:
        with requests.post(
            f"{konfigurasi['base']}/chat/completions",
            headers={"Authorization": f"Bearer {konfigurasi['kunci']}"},
            json={"model": konfigurasi["model"], "messages": pesan, "stream": True, "temperature": 0.2},
            stream=True, timeout=(10, 60),
        ) as r:
            if r.status_code == 429:
                raise LayananGagal("Kuota layanan AI sedang habis.")
            if r.status_code in (400, 401, 403, 404):
                raise LayananGagal(f"Layanan AI menolak permintaan (kode {r.status_code}). Periksa kunci dan nama model di Secrets.")
            if not r.ok:
                raise LayananGagal(f"Layanan AI sedang bermasalah (kode {r.status_code}).")
            ada = False
            for baris in r.iter_lines():
                if not baris.startswith(b"data:"):
                    continue
                isi = baris[5:].strip()
                if isi == b"[DONE]":
                    break
                pilihan = json.loads(isi.decode("utf-8")).get("choices") or [{}]
                potongan = (pilihan[0].get("delta") or {}).get("content")
                if potongan:
                    ada = True
                    yield potongan
            if not ada:
                raise LayananGagal("Layanan AI tidak mengirim jawaban.")
    except (requests.RequestException, ValueError) as e:
        raise LayananGagal("Layanan AI tidak bisa dihubungi.") from e
