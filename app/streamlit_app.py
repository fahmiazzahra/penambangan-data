"""Aplikasi Streamlit: Klasifikasi Tingkat Risiko Kesehatan Ibu Hamil.

Jalankan dari folder proyek:
    streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Risiko Kesehatan Ibu Hamil",
    page_icon=":material/pregnant_woman:",
    layout="wide",
)
halaman = st.navigation(
    [
        st.Page("views/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("views/dataset.py", title="Dataset", icon=":material/database:"),
        st.Page("views/model.py", title="Model", icon=":material/fact_check:"),
        st.Page("views/prediksi.py", title="Prediksi", icon=":material/monitor_heart:"),
        st.Page("views/ai_studio.py", title="AI Studio", icon=":material/forum:"),
        st.Page("views/tentang.py", title="Tentang", icon=":material/info:"),
    ],
    position="top",
)
halaman.run()
