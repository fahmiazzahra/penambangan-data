import streamlit as st

from asisten import TOPIK_PREDIKSI, LayananGagal, jawab_dari_hasil, jawaban_siap, konfigurasi_llm, tanya_llm

MAKS_TANYA_LLM = 20  # per sesi, supaya kuota gratis tidak cepat habis
SAPAAN = (
    "Halo! Tanyakan apa saja tentang dataset, model, atau prediksi terakhirmu. "
    "Jawabanku diambil dari hasil penelitian di aplikasi ini."
)

konfigurasi = konfigurasi_llm()
riwayat = st.session_state.setdefault("riwayat_ai", [])
dipakai = st.session_state.setdefault("jumlah_llm", 0)

st.title("AI Studio")
st.caption("Bertanya tentang data dan model dengan bahasa sehari-hari.")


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


kiri, kanan = st.columns([2, 1], gap="large")
with kanan:
    st.markdown("**Pertanyaan cepat**")
    pilihan = None
    for judul in [*jawaban_siap(), TOPIK_PREDIKSI]:
        if st.button(judul, width="stretch"):
            pilihan = judul
    st.markdown("**Status**")
    if konfigurasi:
        st.markdown(f"Mode LLM, memakai `{konfigurasi['model']}`.")
        st.caption("Pertanyaanmu dikirim ke layanan AI pihak ketiga. Jangan menulis nama atau identitas pasien.")
    else:
        st.markdown("Mode ringkasan. Jawaban dipilih dari hasil penelitian, **tanpa** LLM.")
    if riwayat and st.button("Hapus percakapan", icon=":material/delete:"):
        riwayat.clear()
        pilihan = None

with kiri:
    obrolan = st.container(height=520, border=True)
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
