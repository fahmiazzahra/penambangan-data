import streamlit as st

from common import FEATURE_INFO, MODEL_LABEL, angka, load_metadata, load_raw_df, load_results, load_training_df

meta = load_metadata()
res = load_results()
raw, unik = load_raw_df(), load_training_df()
kode = meta["model_rekomendasi"]
ci = res["interval"].set_index(["model", "metrik"])
f1, recall = ci.loc[(kode, "f1_macro")], ci.loc[(kode, "recall_high")]
ringkas = res["ringkasan"]
baseline = ringkas[(ringkas.skenario == "B") & (ringkas.model == "BASELINE")].iloc[0]

st.title("Skrining Tingkat Risiko Kesehatan Ibu Hamil")
st.markdown(
    "Aplikasi ini memperkirakan tingkat risiko ibu hamil (rendah, sedang, atau tinggi) dari enam hasil pemeriksaan "
    "sederhana, lalu menunjukkan alasan di balik setiap prediksi. Tujuannya membantu bidan menentukan siapa yang "
    "perlu didahulukan untuk pemeriksaan lanjutan."
)
with st.container(horizontal=True):
    st.page_link("views/prediksi.py", label="Coba prediksi", icon=":material/monitor_heart:")
    st.page_link("views/dataset.py", label="Lihat dataset", icon=":material/database:")
    st.page_link("views/model.py", label="Bandingkan model", icon=":material/fact_check:")
    st.page_link("views/ai_studio.py", label="Tanya AI Studio", icon=":material/forum:")

baris1, baris2 = st.columns(2), st.columns(2)
baris1[0].metric("Data yang dipakai", f"{angka(len(unik), 0)} baris unik", f"dari {angka(len(raw), 0)} baris mentah",
                 delta_color="off", delta_arrow="off", border=True)
baris1[1].metric("Model rekomendasi", MODEL_LABEL[kode], f"dari {len(meta['model'])} model dan 1 baseline",
                 delta_color="off", delta_arrow="off", border=True)
baris2[0].metric("Macro-F1", angka(f1.rata2), f"rentang kepercayaan 95%: {angka(f1.bawah)}–{angka(f1.atas)}",
                 delta_color="off", delta_arrow="off", border=True)
baris2[1].metric("Recall Risiko Tinggi", angka(recall.rata2), f"rentang kepercayaan 95%: {angka(recall.bawah)}–{angka(recall.atas)}",
                 delta_color="off", delta_arrow="off", border=True,
                 help="Dari seluruh ibu yang sebenarnya berisiko tinggi, berapa bagian yang berhasil ditemukan model.")

st.subheader("Kanvas masalah")
prevalensi = res["meta_uas"]["prevalensi_tinggi"]
KANVAS = [
    ("Pengguna", ":material/groups:",
     "Bidan dan kader posyandu yang melakukan skrining awal ibu hamil. Hasilnya berdampak langsung pada ibu yang diperiksa."),
    ("Keputusan", ":material/call_split:",
     "Ibu mana yang didahulukan untuk pemeriksaan lanjutan atau rujukan ketika tenaga dan waktu terbatas. "
     "Keputusan akhir tetap di tangan bidan atau dokter."),
    ("Biaya salah tebak", ":material/balance:",
     "**Risiko tinggi terlewat** paling merugikan karena ibu terlambat ditangani. **Alarm keliru** memakai waktu bidan "
     "dan membuat ibu cemas. Sebagai asumsi awal, satu kasus terlewat dianggap seberat lima alarm keliru; "
     "angka ini bisa diubah di halaman Model."),
    ("Baseline", ":material/flag:",
     f"Menebak semua ibu sebagai Risiko Rendah. Akurasinya {angka(100 * baseline.accuracy_mean, 1)}%, "
     f"tetapi macro-F1 hanya {angka(baseline.f1_macro_mean)} dan **tidak satu pun** ibu berisiko tinggi ditemukan."),
    ("Data", ":material/dataset:",
     "*Maternal Health Risk* (UCI) dari pedesaan Bangladesh: usia, tekanan darah sistolik dan diastolik, gula darah, "
     f"suhu tubuh, dan denyut jantung. Setelah duplikat dihapus, {angka(100 * prevalensi, 1)}% berlabel Risiko Tinggi."),
    ("Ukuran keberhasilan", ":material/target:",
     "Macro-F1 minimal 0,60 dan recall Risiko Tinggi minimal 0,70 pada data tanpa duplikat, serta lebih baik daripada "
     "baseline secara signifikan (sesuai proposal)."),
]
for awal in range(0, len(KANVAS), 3):
    for kolom, (judul, ikon, isi) in zip(st.columns(3), KANVAS[awal:awal + 3]):
        with kolom.container(border=True, height="stretch"):
            st.markdown(f"{ikon} **{judul}**\n\n{isi}")

st.subheader("Temuan utama")
tuned = ringkas[ringkas.konfigurasi == "tuned"].pivot(index="model", columns="skenario", values="f1_macro_mean")
naik = (tuned.A - tuned.B).sort_values()
kelompok = res["kelompok"]
k = kelompok[(kelompok.model == kode) & (kelompok.aturan == "Kelas paling mungkin") & (kelompok.ukuran == "alarm_keliru")]
k = k.set_index("kelompok")
pasti = k.bawah["selisih"] > 0 or k.atas["selisih"] < 0
segmen = res["segmen"].sort_values("persen_high").iloc[-1]
utama = res["kepentingan"][res["kepentingan"].model == kode].sort_values("penurunan_f1", ascending=False).iloc[0]
uji = res["uji"]
proposal = meta["model_terbaik_proposal"]
beda = uji[(uji.skenario == "B") & uji.model_1.isin([kode, proposal]) & uji.model_2.isin([kode, proposal])]
beda = beda.set_index("metrik")["signifikan_0.05"]
st.markdown(
    f"""
- **{angka(100 * raw.duplicated().mean(), 1)}% data mentah adalah duplikat persis.** Tanpa penanganan duplikat, macro-F1
  {MODEL_LABEL[naik.index[-1]]} terlihat {angka(naik.iloc[-1], 3)} lebih tinggi daripada kemampuan sebenarnya.
- **{MODEL_LABEL[proposal]} adalah yang terbaik dari algoritma di proposal** (macro-F1
  {angka(ci.loc[(proposal, 'f1_macro'), 'rata2'])}, recall Risiko Tinggi {angka(ci.loc[(proposal, 'recall_high'), 'rata2'])}).
  {MODEL_LABEL[kode]}, pembanding yang ditambahkan untuk UAS, skornya lebih tinggi dan dipilih sesuai aturan pemilihan model,
  {"dan perbedaannya signifikan" if beda.any() else "tetapi perbedaannya belum signifikan secara statistik"}.
- **{FEATURE_INFO[utama.atribut]['nama']} adalah atribut paling berpengaruh** pada model {MODEL_LABEL[kode]}.
- **Alarm keliru pada ibu 35 tahun ke atas {angka(100 * k.nilai['35_ke_atas'], 1)}%, di bawah 35 tahun
  {angka(100 * k.nilai['di_bawah_35'], 1)}%.** {"Perbedaan ini signifikan." if pasti else
  "Datanya belum cukup untuk memastikan perbedaan itu bukan kebetulan, sehingga perlu terus dipantau."}
- **Segmentasi tanpa label menemukan kelompok yang perlu perhatian:** usia, tekanan darah, dan gula darahnya tinggi,
  dan {angka(segmen.persen_high, 1)}% anggotanya memang berlabel Risiko Tinggi.
"""
)
st.caption(
    ":material/info: Hasil aplikasi ini adalah alat bantu skrining edukatif dan **bukan** pengganti pemeriksaan bidan atau dokter."
)
