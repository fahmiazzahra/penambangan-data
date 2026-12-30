import streamlit as st

from asisten import TOPIK_PREDIKSI, LayananGagal, jawab_dari_hasil, jawaban_siap, konfigurasi_llm, tanya_llm
from gaya import judul_kartu, kepala

MAKS_TANYA_LLM = 20  # per sesi, supaya kuota gratis tidak cepat habis
SAPAAN = (
    "Halo! Tanyakan apa saja tentang dataset, model, atau prediksi terakhirmu. "
    "Jawabanku diambil dari hasil penelitian di aplikasi ini."
)

konfigurasi = konfigurasi_llm()
riwayat = st.session_state.setdefault("riwayat_ai", [])
dipakai = st.session_state.setdefault("jumlah_llm", 0)

kepala("AI Studio", "Tanya jawab tentang data dan model",
       "Tulis pertanyaan dengan bahasa sehari-hari, atau pilih salah satu pertanyaan cepat. Jawabannya diambil dari hasil penelitian di aplikasi ini.")


def jawab(tanya: str):
    prediksi = st.session_state.get("prediksi_terakhir")
    riwayat.append({"role": "user", "content": tanya})
    with obrolan:
        st.chat_message("user", avatar=":material/person:").markdown(tanya)
        with st.chat_message("assistant", avatar=":material/forum:"):
            tempat = st.empty()
            catatan = None
            if konfigurasi and st.session_state.jumlah_llm < MAKS_TANYA_LLM:
                st.session_state.jumlah_llm += 1
                try:
                    teks = tempat.write_stream(tanya_llm(riwayat, prediksi, konfigurasi))
                except LayananGagal as e:
                    catatan = f"{e} Jawaban ini diambil dari ringkasan hasil penelitian."
            elif konfigurasi:
                catatan = "Batas pertanyaan ke layanan AI di sesi ini sudah tercapai. Jawaban ini diambil dari ringkasan hasil penelitian."
            if catatan or not konfigurasi:
                teks = jawab_dari_hasil(tanya, prediksi)
                tempat.markdown(teks)
            if catatan:
                st.caption(catatan)
    riwayat.append({"role": "assistant", "content": teks, "catatan": catatan})


kiri, kanan = st.columns([1.9, 1])
with kanan:
    pilihan = None
    with st.container(key="kartu_cepat"):
        judul_kartu("Pertanyaan cepat", ikon="bolt")
        for judul in [*jawaban_siap(), TOPIK_PREDIKSI]:
            if st.button(judul, width="stretch"):
                pilihan = judul
        if riwayat and st.button("Hapus percakapan", icon=":material/delete:", type="tertiary"):
            riwayat.clear()
            pilihan = None
    with st.container(key="kartu_status"):
        judul_kartu("Yang diketahui AI Studio", ikon="info")
        if konfigurasi:
            st.markdown(f"Mode LLM, memakai `{konfigurasi['model']}`.")
            st.caption("Pertanyaanmu dikirim ke layanan AI pihak ketiga. Jangan menulis nama atau identitas pasien.")
        else:
            st.markdown("Mode ringkasan. Jawaban dipilih dari hasil penelitian, **tanpa** LLM.")
        st.html('<ul class="daftar"><li>Dataset dan penanganan duplikatnya</li><li>Hasil keenam model dan alasan pemilihannya</li>'
                "<li>Ambang, alarm keliru, dan segmentasi</li><li>Prediksi terakhir yang dibuat di halaman Prediksi</li></ul>")

with kiri.container(key="kartu_obrolan"):
    judul_kartu("Asisten Risiko Ibu Hamil", "Tersambung ke layanan LLM" if konfigurasi else "Menjawab dari ringkasan hasil penelitian", "forum")
    obrolan = st.container(height=600, border=False)
    ketik = st.chat_input("Tulis pertanyaan", max_chars=500)
    with obrolan:
        st.chat_message("assistant", avatar=":material/forum:").markdown(SAPAAN)
        for m in riwayat:
            with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/forum:"):
                st.markdown(m["content"])
                if m.get("catatan"):
                    st.caption(m["catatan"])
    if tanya := (ketik or pilihan):
        jawab(tanya)

st.caption(":material/info: Jawaban di halaman ini bukan saran medis. Untuk keluhan kesehatan, hubungi bidan atau dokter.")
