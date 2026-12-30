"""Pengujian fungsional (black-box) aplikasi Streamlit memakai streamlit.testing.

Setiap kasus uji mensimulasikan input pengguna lalu memeriksa keluaran yang tampil.
Hasil ditulis ke reports/results/uji_aplikasi.csv sebagai bukti pengujian (kriteria
keberhasilan no. 3 pada proposal).

Jalankan dari folder proyek:  python tests/uji_aplikasi.py
"""
import json
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import uvicorn
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

results = []


def record(tc, skenario, harapan, ok, catatan=""):
    results.append({"ID": tc, "Skenario": skenario, "Hasil yang diharapkan": harapan,
                    "Status": "LULUS" if ok else "GAGAL", "Catatan": catatan})
    print(f"[{'LULUS' if ok else 'GAGAL'}] {tc} {skenario} {catatan}")


def fresh(halaman="views/prediksi.py", secrets=None):
    at = AppTest.from_file(str(APP), default_timeout=120)
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    at.run()
    return at.switch_page(halaman).run()


def tombol(at, label):
    return next(b for b in at.button if b.label == label)


def balasan_terakhir(at):
    return " ".join(m.value for m in at.chat_message[-1].markdown)


def unggah(at, isi: str):
    at.file_uploader[0].upload("uji.csv", isi.encode("utf-8"), "text/csv")
    return at.run()


def tabel_hasil(at):
    """Tabel hasil batch = tabel yang memuat kolom input (Age) sekaligus kolom Prediksi."""
    dfs = [d.value for d in at.dataframe if {"Age", "Prediksi"} <= set(getattr(d.value, "columns", []))]
    return dfs[0] if dfs else None


def ni(at, label):
    return next(w for w in at.number_input if w.label == label)


def html(at):
    return [str(h.proto.body) for h in at.get("html")]


def prediction_text(at):
    """Kelas dan keyakinan di kartu hasil, misalnya 'Risiko Tinggi, keyakinan 93,6%'."""
    kartu = next((h for h in html(at) if "data-prediksi=" in h), None)
    if kartu is None:
        return None
    return f'{re.search(r'data-prediksi="([^"]+)"', kartu)[1]}, {re.search(r"keyakinan [0-9,]+%", kartu)[0]}'


def set_patient(at, age, sbp, dbp, bs, temp_c, hr):
    ni(at, "Usia (tahun)").set_value(age)
    ni(at, "Tekanan darah sistolik (mmHg)").set_value(sbp)
    ni(at, "Tekanan darah diastolik (mmHg)").set_value(dbp)
    ni(at, "Gula darah (mmol/L)").set_value(bs)
    ni(at, "Suhu tubuh (°C)").set_value(temp_c)
    ni(at, "Denyut jantung (bpm)").set_value(hr)
    return at.run()


# ---------------------------------------------------------------------------- TC01
at = fresh()
ok = not at.exception
pages_ok = []
for page in ["views/beranda.py", "views/dataset.py", "views/model.py", "views/prediksi.py", "views/ai_studio.py", "views/tentang.py"]:
    at.switch_page(page).run()
    pages_ok.append((page, not at.exception))
ok = ok and all(p[1] for p in pages_ok)
record("TC01", "Membuka keenam halaman aplikasi", "Semua halaman tampil tanpa error", ok,
       "; ".join(f"{p}: {'ok' if s else 'error'}" for p, s in pages_ok))

# ---------------------------------------------------------------------------- TC02
at = fresh()
for code in ["DT", "NB-G", "NB-K", "KNN", "RF", "LR"]:
    at.selectbox[0].set_value(code).run()
    pred = prediction_text(at)
    exp_ok = len(at.expander) >= 2 and not at.exception and any("Menaikkan" in m.value for m in at.markdown)
    record("TC02-" + code, f"Input bawaan dengan algoritma {code}",
           "Prediksi, probabilitas, dan penjelasan tampil", bool(pred) and exp_ok, pred or "tidak ada prediksi")

# ---------------------------------------------------------------------------- TC03
at = fresh()
at = set_patient(at, 35, 140, 90, 13.0, 36.7, 76)
pred = prediction_text(at) or ""
flags = [i.value for i in at.info]
record("TC03", "Pasien berisiko tinggi (35 th, 140/90, gula 13 mmol/L)",
       "Prediksi Risiko Tinggi + catatan hipertensi", "Risiko Tinggi" in pred and any("140/90" in f for f in flags), pred)

# ---------------------------------------------------------------------------- TC04
at = fresh()
ni(at, "Tekanan darah sistolik (mmHg)").set_value(80)
ni(at, "Tekanan darah diastolik (mmHg)").set_value(90)
at.run()
err = [e.value for e in at.error]
record("TC04", "Sistolik (80) ≤ diastolik (90)", "Pesan validasi muncul, prediksi tidak dibuat",
       any("lebih besar" in e for e in err) and prediction_text(at) is None, "; ".join(err))

# ---------------------------------------------------------------------------- TC05
at = fresh()
at = set_patient(at, 35, 140, 90, 13.0, 37.0, 76)
p_mmol = prediction_text(at)
at.button_group[0].set_value("mg/dL").run()
at.button_group[1].set_value("°F").run()
ni(at, "Gula darah (mg/dL)").set_value(234.0)
ni(at, "Suhu tubuh (°F)").set_value(98.6)
at.run()
p_mgdl = prediction_text(at)
cap = " ".join(c.value for c in at.caption)
record("TC05", "Konversi satuan: 234 mg/dL = 13 mmol/L dan 98,6 °F = 37 °C",
       "Prediksi sama dan nilai terkirim 13,00 mmol/L", p_mmol == p_mgdl and "13,00 mmol/L" in cap, f"{p_mmol} | {p_mgdl}")

# ---------------------------------------------------------------------------- TC06
at = fresh()
ni(at, "Gula darah (mmol/L)").set_value(25.0)
at.run()
warn = [w.value for w in at.warning]
record("TC06", "Gula darah 25 mmol/L (di atas data latih, maks 19)", "Peringatan di luar rentang data latih",
       any("di luar rentang data latih" in w for w in warn))

# ---------------------------------------------------------------------------- TC07
at = unggah(fresh(), (
    "Age,SystolicBP,DiastolicBP,BS,BodyTemp,HeartRate\n"
    "25,120,80,7.5,98,76\n"
    "35,140,90,13,98,70\n"
    "40,80,90,7,98,70\n"
    "abc,120,80,7,98,70\n"
))
hasil = tabel_hasil(at)
ok = hasil is not None and len(hasil) == 2 and any("2 baris dilewati" in w.value for w in at.warning)
record("TC07", "Unggah CSV 4 baris (2 valid, 2 tidak valid)", "2 baris diprediksi, 2 baris dilewati dengan peringatan", ok,
       f"baris hasil = {0 if hasil is None else len(hasil)}")

# ---------------------------------------------------------------------------- TC08
from common import FEATURES, load_models, load_training_df, predict_one  # noqa: E402
from src.penjelasan import shapley_eksak  # noqa: E402

models = load_models()
x = np.array([35, 140, 90, 13.0, 98.6, 76], dtype=float)
times = {}
for code, m in models.items():
    t0 = time.perf_counter()
    for _ in range(20):
        predict_one(m, x)
    times[code] = (time.perf_counter() - t0) / 20
record("TC08", "Waktu respons prediksi satu pasien", "< 1 detik untuk setiap algoritma",
       max(times.values()) < 1.0, ", ".join(f"{k}: {1000 * v:.1f} ms" for k, v in times.items()))

# ---------------------------------------------------------------------------- TC09
at = fresh()
next(r for r in at.radio if r.label == "Satuan suhu di file").set_value("°C")
next(r for r in at.radio if r.label == "Satuan gula darah di file").set_value("mg/dL")
at = unggah(at.run(), "Usia;Sistolik;Diastolik;Gula darah;Suhu;Denyut jantung\n35;140;90;234;36,5;70\n25;120;80;135;36,5;76\n")
hasil = tabel_hasil(at)
ok = hasil is not None and hasil.BS.tolist() == [13.0, 7.5] and np.allclose(hasil.BodyTemp, 97.7) and hasil.Didahulukan.iloc[0] == "Ya"
record("TC09", "CSV dari Excel berbahasa Indonesia (titik koma, desimal koma, °C, mg/dL)",
       "Kolom, desimal, dan satuan dibaca benar; pasien berisiko tinggi berada di urutan pertama", ok,
       "tidak ada hasil" if hasil is None else f"gula {hasil.BS.tolist()} mmol/L, suhu {hasil.BodyTemp.round(1).tolist()} °F")

# ---------------------------------------------------------------------------- TC10
at = unggah(fresh(), "Age,SystolicBP,DiastolicBP,BS,BodyTemp,HeartRate\n35,140,90,13,36.7,70\n")
ok = tabel_hasil(at) is None and any("Tidak ada baris yang valid" in e.value for e in at.error)
record("TC10", "Suhu 36,7 diunggah dengan satuan °F", "Baris ditolak, tidak diam-diam diganti median", ok)

# ---------------------------------------------------------------------------- TC11
at = fresh()
kotak = next(b for b in at.selectbox if b.label == "Data yang diperiksa")
status = {}
for contoh in kotak.options[1:]:
    next(b for b in at.selectbox if b.label == "Data yang diperiksa").set_value(contoh).run()
    psi = next(d.value for d in at.dataframe if "PSI" in getattr(d.value, "columns", []))
    status[contoh] = psi[psi.Status == "Bergeser"].Variabel.tolist()
nilai = list(status.values())
ok = nilai[0] == [] and any("Usia" in v for v in nilai[1]) and any("gula" in v.lower() for v in nilai[2])
record("TC11", "Pemantauan PSI pada satu contoh stabil dan dua contoh bergeser",
       "Contoh stabil tidak ditandai, usia dan gula darah yang digeser ditandai", ok, f"jumlah bergeser: {[len(v) for v in nilai]}")

# ---------------------------------------------------------------------------- TC12
at = fresh("views/model.py")
ditandai = []
for kap in (20, 40):
    next(w for w in at.select_slider if w.label == "Kapasitas per 100 ibu").set_value(kap).run()
    ditandai.append(float(next(m for m in at.metric if m.label == "Ibu yang ditandai per 100").value.replace(",", ".")))
record("TC12", "Mengubah kapasitas bidan dari 20 menjadi 40 per 100 ibu", "Jumlah ibu yang ditandai bertambah",
       not at.exception and ditandai[0] < ditandai[1], f"ditandai {ditandai[0]} lalu {ditandai[1]} per 100")

# ---------------------------------------------------------------------------- TC13
at = fresh("views/ai_studio.py")
ok = True
label = [b.label for b in at.button]
for judul in label:
    tombol(at, judul).click().run()
    ok = ok and not at.exception and len(balasan_terakhir(at)) > 40
at.chat_input[0].set_value("kenapa datanya banyak salinan?").run()
ok = ok and "salinan persis" in balasan_terakhir(at)
at.chat_input[0].set_value("siapa juara piala dunia?").run()
ok = ok and "belum bisa dijawab" in balasan_terakhir(at)
record("TC13", "AI Studio tanpa kunci API: semua pertanyaan cepat, satu pertanyaan bebas, satu di luar topik",
       "Dijawab dari hasil penelitian; di luar topik diberi daftar topik", ok, f"{len(label)} pertanyaan cepat")

# ---------------------------------------------------------------------------- TC14
at = set_patient(fresh(), 35, 140, 90, 13.0, 36.7, 76)
at.switch_page("views/ai_studio.py").run()
tombol(at, "Mengapa prediksi terakhir seperti itu?").click().run()
jawaban = balasan_terakhir(at)
record("TC14", "Bertanya tentang prediksi terakhir di AI Studio", "Jawaban memakai data pasien yang baru diprediksi",
       "Risiko Tinggi" in jawaban and "Kadar gula darah (mmol/L) = 13" in jawaban, jawaban.split(".")[0])

# ---------------------------------------------------------------------------- TC15
class LayananTiruan(BaseHTTPRequestHandler):
    """Meniru layanan LLM: menjawab bertahap, atau menolak dengan kode 429."""

    permintaan = []

    def do_POST(self):
        isi = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.permintaan.append(isi)
        habis = isi["model"] == "kuota-habis"
        self.send_response(429 if habis else 200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if not habis:
            for teks in ["Suhu normal ", "sekitar 37 °C."]:
                data = json.dumps({"choices": [{"delta": {"content": teks}}]}, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


tiruan = HTTPServer(("127.0.0.1", 0), LayananTiruan)
threading.Thread(target=tiruan.serve_forever, daemon=True).start()
hasil = {}
for model_llm in ("uji", "kuota-habis"):
    at = fresh("views/ai_studio.py", {"LLM_API_KEY": "kunci-uji", "LLM_MODEL": model_llm,
                                      "LLM_API_BASE": f"http://127.0.0.1:{tiruan.server_port}"})
    at.chat_input[0].set_value("Mengapa duplikat dihapus?").run()
    hasil[model_llm] = balasan_terakhir(at) + " " + " ".join(c.value for c in at.chat_message[-1].caption)
sistem = LayananTiruan.permintaan[0]["messages"][0]["content"]
ok = "Suhu normal sekitar 37 °C." in hasil["uji"] and "562 baris" in sistem
ok = ok and "Kuota" in hasil["kuota-habis"] and "salinan persis" in hasil["kuota-habis"]
record("TC15", "AI Studio dengan layanan LLM tiruan: berhasil, lalu kuota habis",
       "Jawaban LLM tampil; saat gagal, jawaban diganti ringkasan hasil beserta keterangannya", ok)

# ---------------------------------------------------------------------------- TC16
from api import app as aplikasi_api  # noqa: E402

with socket.socket() as sok:
    sok.bind(("127.0.0.1", 0))
    port = sok.getsockname()[1]
server = uvicorn.Server(uvicorn.Config(aplikasi_api, host="127.0.0.1", port=port, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.05)
url = f"http://127.0.0.1:{port}/api"
pasien = dict(zip(FEATURES, [35, 140, 90, 13, 98, 70]))
kirim = lambda isi: requests.post(f"{url}/prediksi", json=isi, timeout=60)  # noqa: E731
latih = load_training_df()
contoh = latih[(latih.SystolicBP > latih.DiastolicBP) & (latih.HeartRate >= 40)].head(50)
sama = True
for kode, m in models.items():
    r = kirim({"model": kode, "data": contoh[FEATURES].to_dict("records")}).json()["hasil"]
    p = m.predict_proba(contoh[FEATURES].to_numpy(dtype=float))[:, list(m.classes_).index("high risk")]
    sama = sama and np.allclose([h["probabilitas"]["Risiko Tinggi"] for h in r], p, atol=5e-5)
kode_status = [requests.get(f"{url}/kesehatan", timeout=60).status_code, requests.get(f"{url}/model", timeout=60).status_code,
               kirim({"data": pasien}).status_code, kirim({"data": pasien | {"BodyTemp": 36.7}}).status_code,
               kirim({"data": pasien | {"SystolicBP": 80}}).status_code, kirim({"model": "XX", "data": pasien}).status_code,
               requests.post(f"{url}/prediksi", data=b"bukan json", timeout=60).status_code, requests.get(f"{url}/prediksi", timeout=60).status_code]
record("TC16", "API prediksi: 50 data pada enam model, lalu lima permintaan yang salah",
       "Peluang sama dengan model di aplikasi; permintaan salah ditolak dengan kode yang sesuai",
       sama and kode_status == [200, 200, 200, 400, 400, 400, 400, 405], f"kode {kode_status}")

# ---------------------------------------------------------------------------- TC17
latar = latih[FEATURES].to_numpy(dtype=float)
galat = []
for m in models.values():
    dasar, kontribusi = shapley_eksak(m, x, latar, "high risk")
    galat.append(abs(dasar + kontribusi.sum() - predict_one(m, x)[1]["high risk"]))
record("TC17", "Jumlah kontribusi atribut pada enam model", "Rata-rata data latih + kontribusi = peluang Risiko Tinggi",
       max(galat) < 1e-9, f"selisih terbesar {max(galat):.1e}")

# ---------------------------------------------------------------------------- TC18
at = fresh()
hasil = {}
for judul in ("Profil rendah", "Profil sedang", "Profil tinggi"):
    tombol(at, judul).click().run()
    hasil[judul] = prediction_text(at) or ""
acak_ok = True
for _ in range(10):
    tombol(at, "Acak dari dataset").click().run()
    baris = [ni(at, k).value for k in ("Usia (tahun)", "Tekanan darah sistolik (mmHg)", "Tekanan darah diastolik (mmHg)", "Denyut jantung (bpm)")]
    ada = (latih[["Age", "SystolicBP", "DiastolicBP", "HeartRate"]] == baris).all(axis=1).any()
    acak_ok = acak_ok and not at.exception and bool(prediction_text(at)) and bool(ada)
record("TC18", "Tombol profil cepat, lalu 10 kali Acak dari dataset", "Tiap profil memberi tingkat risiko yang sesuai; data acak berasal dari dataset",
       all(judul.split()[1].capitalize() in teks for judul, teks in hasil.items()) and acak_ok, "; ".join(hasil.values()))

# ---------------------------------------------------------------------------- TC19
at = set_patient(fresh(), 35, 140, 90, 13.0, 36.7, 76)
sebelum = prediction_text(at)
at.button_group[0].set_value("mg/dL").run()
gula_mg = ni(at, "Gula darah (mg/dL)").value
at.button_group[0].set_value("mmol/L").run()
gula_mmol = ni(at, "Gula darah (mmol/L)").value
at.switch_page("views/model.py").run()
at.switch_page("views/prediksi.py").run()
record("TC19", "Mengganti satuan, lalu pindah halaman dan kembali", "Nilai ikut dikonversi dan data pasien tidak hilang",
       (gula_mg, gula_mmol) == (234.0, 13.0) and prediction_text(at) == sebelum, f"{gula_mg:g} mg/dL, {gula_mmol:g} mmol/L")

# ---------------------------------------------------------------------------- TC20
at = fresh("views/model.py")
skor = {}
for kode in ("RF", "DT", "KNN"):
    next(b for b in at.selectbox if b.label == "Algoritma").set_value(kode).run()
    tombol(at, "Latih dan uji ulang").click().run()
    skor[kode] = next((m.value for m in at.metric if m.label == "Macro-F1"), None) if not at.exception else None
record("TC20", "Laboratorium parameter pada tiga algoritma", "Model dilatih ulang dan skornya tampil tanpa error",
       all(v and 0.4 < float(v.replace(",", ".")) < 0.8 for v in skor.values()), ", ".join(f"{k}: {v}" for k, v in skor.items()))

out = pd.DataFrame(results)
out.to_csv(ROOT / "reports" / "results" / "uji_aplikasi.csv", index=False)
print(f"\n{(out.Status == 'LULUS').sum()}/{len(out)} kasus uji lulus")
sys.exit(0 if (out.Status == "LULUS").all() else 1)
