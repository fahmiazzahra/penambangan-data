import json

import numpy as np
import streamlit as st

from common import (
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURE_INFO,
    MODEL_LABEL,
    NAMA_PENDEK,
    angka,
    load_metadata,
    load_models,
    load_raw_df,
    load_results,
    load_training_df,
    predict_one,
)
from gaya import KUNCI, batang_peluang, judul_kartu, kartu_angka, pil, simbol

meta = load_metadata()
res = load_results()
raw, unik = load_raw_df(), load_training_df()
kode = meta["model_rekomendasi"]
ci = res["interval"].set_index(["model", "metrik"])
f1, recall, auc = (ci.loc[(kode, k)] for k in ("f1_macro", "recall_high", "auc"))
ringkas = res["ringkasan"]
baseline = ringkas[(ringkas.skenario == "B") & (ringkas.model == "BASELINE")].iloc[0]
penting = res["kepentingan"][res["kepentingan"].model == kode].sort_values("penurunan_f1", ascending=False)
ambang30 = res["ambang"][(res["ambang"].model == kode) & (res["ambang"].kapasitas == 30)].iloc[0]


def contoh_hasil() -> str:
    """Tiga kartu contoh di sisi kanan halaman depan. Semua angkanya hasil hitungan model."""
    pasien = np.array([35, 140, 90, 13, 98.06, 76], dtype=float)
    kelas, peluang = predict_one(load_models()[kode], pasien)
    folds = res["per_fold"]
    cm = sum(np.array(json.loads(c)) for c in folds[(folds.skenario == "B") & (folds.model == kode) & (folds.konfigurasi == "tuned")].cm)
    cm = cm / cm.sum(axis=1, keepdims=True)
    sel = "".join(
        f'<span style="background:var(--{KUNCI[CLASS_ORDER[i]] if i == j else "halus"});color:var(--{"di-atas" if i == j else "redup"})">{angka(100 * cm[i, j], 0)}%</span>'
        for i in range(3) for j in range(3))
    faktor = "".join(
        f'<li><span>{NAMA_PENDEK[r.atribut].replace(" (°F)", " tubuh")}</span><span>{angka(r.penurunan_f1, 3)}</span>'
        f'<i><em style="width:{100 * r.penurunan_f1 / penting.penurunan_f1.max():.0f}%"></em></i></li>' for r in penting.head(3).itertuples())
    return (
        f'<div class="contoh"><div class="c1"><h4>Contoh prediksi</h4><div class="besar" style="color:var(--tinggi)">{CLASS_LABEL_ID[kelas]}</div>'
        f'<div class="kecil">35 tahun, 140/90 mmHg, gula darah 13 mmol/L</div>{batang_peluang(peluang)}</div>'
        f'<div class="c2"><h4>Atribut paling berpengaruh</h4><ol>{faktor}</ol></div>'
        f'<div class="c3"><h4>Ketepatan {MODEL_LABEL[kode]}</h4><div class="matriks">{sel}</div>'
        '<div class="kecil" style="margin:.6rem 0 0">Baris: kelas sebenarnya. Kolom: prediksi.</div></div></div>'
    )


kiri, kanan = st.columns([1.12, 1], gap="large", vertical_alignment="center")
with kiri:
    pil(["UAS Penambangan Data", f"{angka(len(unik), 0)} data unik", "Enam model"])
    st.html(
        '<div class="depan"><h1>Mengenali <em>risiko kehamilan</em> lebih awal dari enam pemeriksaan</h1>'
        "<p>Aplikasi ini memperkirakan tingkat risiko ibu hamil dari <b>usia, tekanan darah, gula darah, suhu tubuh, dan denyut jantung</b>, "
        "lalu menunjukkan alasan di balik setiap prediksi. Tujuannya membantu bidan menentukan siapa yang perlu didahulukan "
        "untuk pemeriksaan lanjutan.</p></div>"
    )
    with st.container(horizontal=True):
        if st.button("Coba prediksi", type="primary", icon=":material/monitor_heart:"):
            st.switch_page("views/prediksi.py")
        if st.button("Lihat dataset", icon=":material/database:"):
            st.switch_page("views/dataset.py")
with kanan:
    st.html(contoh_hasil())

kartu_angka([
    (angka(len(unik), 0), f"baris unik dari {angka(len(raw), 0)} baris data", "database", "utama"),
    (angka(f1.rata2), f"macro-F1 {MODEL_LABEL[kode]} (rentang 95%: {angka(f1.bawah)}–{angka(f1.atas)})", "target", "utama"),
    (angka(recall.rata2), f"recall Risiko Tinggi (rentang 95%: {angka(recall.bawah)}–{angka(recall.atas)})", "monitor_heart", "tinggi"),
    (angka(auc.rata2), "ROC-AUC Risiko Tinggi, dari 100 pengujian", "show_chart", "sedang"),
])

st.html('<div class="alur">' + "".join(f'<div>{simbol(i, "bulat")}<span><b>{j}</b><small>{t}</small></span></div>' for i, j, t in (
    ("database", "Dataset UCI", "Maternal Health Risk, 3 kelas risiko"),
    ("account_tree", f"{len(meta['model'])} model dan baseline", "nested cross-validation 10×10"),
    ("api", "API prediksi", "3 alamat, format JSON"),
    ("forum", "AI Studio", "tanya jawab dari hasil penelitian"),
)) + "</div>")

KARTU = [
    ("dataset", ":material/bar_chart:", "Dataset", "Komposisi risiko, sebaran usia, mutu data, dan empat segmen pasien."),
    ("model", ":material/emoji_events:", "Model", "Peringkat enam model, kurva, ambang sesuai kapasitas bidan, dan laboratorium parameter."),
    ("prediksi", ":material/monitor_heart:", "Prediksi", "Isi data satu ibu atau unggah CSV, lalu lihat hasil beserta alasannya."),
    ("ai_studio", ":material/forum:", "AI Studio", "Tanyakan apa saja tentang data, model, dan prediksi terakhir."),
]
for kolom, (halaman, ikon, judul, teks) in zip(st.columns(4), KARTU):
    with kolom.container(key=f"kartu_menu_{halaman}", height="stretch"):
        st.markdown(f"#### {ikon} {judul}")
        st.markdown(teks)
        st.page_link(f"views/{halaman}.py", label="Buka", icon=":material/arrow_forward:")

st.header("Kanvas masalah")
KANVAS = [
    ("Pengguna", "groups",
     "Bidan dan kader posyandu yang melakukan skrining awal ibu hamil. Hasilnya berdampak langsung pada ibu yang diperiksa."),
    ("Keputusan", "call_split",
     "Ibu mana yang didahulukan untuk pemeriksaan lanjutan atau rujukan ketika tenaga dan waktu terbatas. "
     "Keputusan akhir tetap di tangan bidan atau dokter."),
    ("Biaya salah tebak", "balance",
     "**Risiko tinggi terlewat** paling merugikan karena ibu terlambat ditangani. **Alarm keliru** memakai waktu bidan "
     "dan membuat ibu cemas. Sebagai asumsi awal, satu kasus terlewat dianggap seberat lima alarm keliru; "
     "angka ini bisa diubah di halaman Model."),
    ("Baseline", "flag",
     f"Menebak semua ibu sebagai Risiko Rendah. Akurasinya {angka(100 * baseline.accuracy_mean, 1)}%, "
     f"tetapi macro-F1 hanya {angka(baseline.f1_macro_mean)} dan **tidak satu pun** ibu berisiko tinggi ditemukan."),
    ("Data", "dataset",
     "*Maternal Health Risk* (UCI) dari pedesaan Bangladesh: usia, tekanan darah sistolik dan diastolik, gula darah, "
     f"suhu tubuh, dan denyut jantung. Setelah duplikat dihapus, {angka(100 * res['meta_uas']['prevalensi_tinggi'], 1)}% berlabel Risiko Tinggi."),
    ("Ukuran keberhasilan", "verified",
     "Macro-F1 minimal 0,60 dan recall Risiko Tinggi minimal 0,70 pada data tanpa duplikat, serta lebih baik daripada "
     "baseline secara signifikan (sesuai proposal)."),
]
for awal in range(0, len(KANVAS), 3):
    for i, (kolom, (judul, ikon, isi)) in enumerate(zip(st.columns(3), KANVAS[awal:awal + 3])):
        with kolom.container(key=f"kartu_kanvas_{awal + i}", height="stretch"):
            judul_kartu(judul, ikon=ikon)
            st.markdown(isi)

st.header("Temuan utama")
tuned = ringkas[ringkas.konfigurasi == "tuned"].pivot(index="model", columns="skenario", values="f1_macro_mean")
naik = (tuned.A - tuned.B).sort_values()
kelompok = res["kelompok"]
k = kelompok[(kelompok.model == kode) & (kelompok.aturan == "Kelas paling mungkin") & (kelompok.ukuran == "alarm_keliru")]
k = k.set_index("kelompok")
pasti = k.bawah["selisih"] > 0 or k.atas["selisih"] < 0
segmen = res["segmen"].sort_values("persen_high").iloc[-1]
uji = res["uji"]
proposal = meta["model_terbaik_proposal"]
beda = uji[(uji.skenario == "B") & uji.model_1.isin([kode, proposal]) & uji.model_2.isin([kode, proposal])]
beda = beda.set_index("metrik")["signifikan_0.05"]
with st.container(key="kartu_temuan"):
    st.markdown(
        f"""
- **{angka(100 * raw.duplicated().mean(), 1)}% data mentah adalah duplikat persis.** Tanpa penanganan duplikat, macro-F1
  {MODEL_LABEL[naik.index[-1]]} terlihat {angka(naik.iloc[-1], 3)} lebih tinggi daripada kemampuan sebenarnya.
- **{MODEL_LABEL[proposal]} adalah yang terbaik dari algoritma di proposal** (macro-F1
  {angka(ci.loc[(proposal, 'f1_macro'), 'rata2'])}, recall Risiko Tinggi {angka(ci.loc[(proposal, 'recall_high'), 'rata2'])}).
  {MODEL_LABEL[kode]}, pembanding yang ditambahkan untuk UAS, skornya lebih tinggi dan dipilih sesuai aturan pemilihan model,
  {"dan perbedaannya signifikan" if beda.any() else "tetapi perbedaannya belum signifikan secara statistik"}.
- **{FEATURE_INFO[penting.iloc[0].atribut]['nama']} adalah atribut paling berpengaruh** pada model {MODEL_LABEL[kode]}.
- **Dengan kapasitas 30 dari 100 ibu, {angka(100 * ambang30.recall_rata2, 1)}% ibu berisiko tinggi ditemukan** dan
  {angka(100 * ambang30.presisi_rata2, 1)}% ibu yang ditandai memang berisiko tinggi.
- **Alarm keliru pada ibu 35 tahun ke atas {angka(100 * k.nilai['35_ke_atas'], 1)}%, di bawah 35 tahun
  {angka(100 * k.nilai['di_bawah_35'], 1)}%.** {"Perbedaan ini signifikan." if pasti else
  "Datanya belum cukup untuk memastikan perbedaan itu bukan kebetulan, sehingga perlu terus dipantau."}
- **Segmentasi tanpa label menemukan kelompok yang perlu perhatian:** usia, tekanan darah, dan gula darahnya tinggi,
  dan {angka(segmen.persen_high, 1)}% anggotanya memang berlabel Risiko Tinggi.
"""
    )
