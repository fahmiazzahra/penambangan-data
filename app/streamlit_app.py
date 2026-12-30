"""Aplikasi Streamlit: Klasifikasi Tingkat Risiko Kesehatan Ibu Hamil.

Jalankan dari folder proyek:
    streamlit run app/streamlit_app.py

Berkas ini punya dua peran. Saat server dinyalakan, variabel `app` di bawah dibaca oleh Streamlit
untuk memasang API prediksi (/api/...) di server yang sama. Saat halaman dibuka, bagian setelahnya
menampilkan halaman web.
"""
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    from streamlit.starlette import App

    from api import RUTE

    app = App(__file__, routes=RUTE)
else:
    st.set_page_config(
        page_title="Risiko Kesehatan Ibu Hamil",
        page_icon=":material/pregnant_woman:",
        layout="wide",
    )

    from common import ROOT
    from gaya import kaki, pasang_gaya

    pasang_gaya()
    st.logo(str(ROOT / "app" / "aset" / "logo.svg"), size="large")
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
    kaki()
