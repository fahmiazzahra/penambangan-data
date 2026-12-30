import streamlit as st

from common import MODEL_LABEL, ROOT, angka, load_metadata, load_results
from gaya import kepala

kepala("Tentang", "Penelitian di balik aplikasi ini",
       "Luaran penelitian <b>Perbandingan Algoritma Naive Bayes, Decision Tree, dan K-Nearest Neighbor untuk Klasifikasi Tingkat Risiko "
       "Kesehatan Ibu Hamil dengan Penanganan Data Duplikat</b>, disusun untuk UTS dan UAS mata kuliah Penambangan Data.")

c1, c2 = st.columns(2)
with c1.container(key="kartu_penyusun", height="stretch"):
    st.markdown(
        """
**Penyusun**

| | |
|---|---|
| Nama | Fahmi Fatmawati Azzahra |
| NIM | A11.2024.15831 |
| Kelas | Penambangan Data / A11.4505 |
| Dosen pengampu | Junta Zeniarja, M.Kom |
| Program studi | Teknik Informatika S1, Fakultas Ilmu Komputer, Universitas Dian Nuswantoro |
"""
    )
with c2.container(key="kartu_dataset", height="stretch"):
    st.markdown(
        """
**Dataset**

*Maternal Health Risk*, Ahmed, M. (2020). UCI Machine Learning Repository.
https://doi.org/10.24432/C5DP5D · Lisensi CC BY 4.0.

1.014 baris, 6 atribut (usia, tekanan darah sistolik & diastolik, gula darah, suhu tubuh,
denyut jantung), 1 target (risiko rendah/sedang/tinggi).
"""
    )

st.subheader("Ringkasan metode")
st.markdown(
    """
1. **Pemahaman data.** Ditemukan 562 baris duplikat persis (55,4%) dan 35 kombinasi atribut identik yang
   berlabel berbeda.
2. **Pra-pemrosesan.** Duplikat dihapus; nilai tidak wajar secara fisiologis (mis. denyut jantung 7 bpm)
   dianggap kosong lalu diimputasi median yang dihitung **hanya dari data latih** di setiap fold.
3. **Pemodelan.** Naive Bayes (Gaussian dan Kategorikal dengan Laplace smoothing), Decision Tree (CART),
   dan KNN sesuai proposal, ditambah Random Forest dan Logistic Regression sebagai pembanding. Semuanya
   memakai grid search hyperparameter.
4. **Evaluasi.** Nested cross-validation 10×10 dengan pembagian berbasis grup (baris dengan nilai atribut yang sama
   tidak pernah berada di data latih dan data uji sekaligus); metrik utama macro-F1 dan recall kelas
   Risiko Tinggi; uji signifikansi corrected resampled t-test dengan koreksi Holm.
5. **Tiga skenario.** A = data mentah (praktik umum), B = tanpa duplikat (usulan), C = B tanpa label konflik.
6. **Segmentasi.** K-Means tanpa label untuk mengenali kelompok pasien.
7. **Penjelasan dan pemeriksaan kelompok.** Permutation importance, nilai Shapley eksak, serta perbandingan alarm
   keliru antara ibu di bawah 35 tahun dan 35 tahun ke atas.
"""
)

st.subheader("Arsitektur")
for kolom, (berkas, judul) in zip(
    st.columns(2), [("fig_arsitektur_sistem.png", "Arsitektur sistem"), ("fig_arsitektur_model.png", "Arsitektur model")]
):
    kolom.image(str(ROOT / "reports" / "figures" / berkas), caption=judul, width="stretch")

st.subheader("API prediksi")
st.markdown(
    """
Program lain bisa meminta prediksi tanpa membuka halaman web.

| Metode | Alamat | Kegunaan |
|---|---|---|
| GET | `/api/kesehatan` | Memeriksa apakah layanan hidup |
| GET | `/api/model` | Daftar model, rentang atribut, dan skor evaluasinya |
| POST | `/api/prediksi` | Prediksi 1 sampai 1.000 data |

Pada aplikasi online, alamatnya diawali `https://risiko-ibu-hamil-fafa.streamlit.app/~/+`. Contoh dengan Python:
"""
)
st.code(
    """import requests

r = requests.post(
    "https://risiko-ibu-hamil-fafa.streamlit.app/~/+/api/prediksi",
    json={"model": "RF",
          "data": [{"Age": 35, "SystolicBP": 140, "DiastolicBP": 90, "BS": 13, "BodyTemp": 98, "HeartRate": 70}]},
)
print(r.json())""",
    language="python",
)
st.caption(
    "Satuan mengikuti dataset: gula darah mmol/L dan suhu °F. Nilai di luar rentang wajar ditolak dengan kode 400 beserta alasannya."
)

st.subheader("Rencana pemantauan")
psi = load_results()["psi_sampel"].set_index("n")
st.markdown(
    f"""
| Hal | Rencana |
|---|---|
| Yang dipantau | Sebaran enam atribut dan peluang Risiko Tinggi, dibandingkan dengan data latih memakai PSI |
| Jadwal | Sekali sebulan, atau lebih cepat bila alat ukur atau lokasi skrining berubah |
| Jumlah data | Minimal 100 baris. Pada 50 baris, {angka(psi.loc[50, 'persen_melewati_0.10'], 0)}% pemeriksaan melewati 0,10 hanya karena kebetulan; pada 100 baris {angka(psi.loc[100, 'persen_melewati_0.10'], 0)}% |
| PSI < 0,10 | Stabil, tidak perlu tindakan |
| PSI 0,10–0,25 | Diperhatikan, periksa lagi pada periode berikutnya |
| PSI > 0,25 | Bergeser. Periksa alat ukur, satuan, dan kelompok pasien; jangan memakai prediksi sebelum penyebabnya jelas |
| Setelah label tersedia | Hitung ulang macro-F1, recall Risiko Tinggi, dan alarm keliru per kelompok usia |
| Latih ulang | Bila pergeseran menetap dua periode berturut-turut, atau recall Risiko Tinggi turun di bawah 0,70 |

Alat hitungnya ada di halaman **Prediksi**, tab **Pemantauan data**.
"""
)

st.subheader("Batasan")
kode = load_metadata()["model_rekomendasi"]
sedang = load_results()["interval"].set_index(["model", "metrik"]).loc[(kode, "recall_mid"), "rata2"]
st.markdown(
    f"""
- Risiko Sedang paling sulit dikenali. Recall {MODEL_LABEL[kode]} untuk kelas ini hanya {angka(sedang)}, sehingga hasil "Risiko Rendah"
  tidak berarti ibu pasti aman.
- Data berasal dari pedesaan Bangladesh; distribusi pasien Indonesia bisa berbeda, sehingga model perlu
  divalidasi dengan data lokal (mis. data Puskesmas) sebelum dipakai di lapangan.
- Dataset tidak memiliki ID pasien. Penghapusan duplikat hanya menghapus salinan persis, tetapi pengukuran berulang pasien
  yang sama dengan nilai sedikit berbeda masih mungkin ada.
- Label konflik menunjukkan ketidakpastian pelabelan pada data sumber.
- Aplikasi ini **bukan** alat diagnosis; hasilnya hanya pendukung edukasi dan skrining awal.
"""
)

st.subheader("Cara menjalankan ulang")
st.code(
    """python -m venv .venv
.venv\\Scripts\\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.eda                 # profil data + grafik EDA
python -m src.experiment          # eksperimen 10x10 nested CV (± 20 menit)
python -m src.uji_tuning          # uji pengaruh tuning
python -m src.model_tambahan      # Random Forest dan Logistic Regression (± 10–20 menit)
python -m src.train_final         # model final untuk aplikasi
python -m src.analisis_uas        # kurva, ambang, penjelasan, alarm keliru per kelompok
python -m src.segmentasi          # segmentasi K-Means
python -m src.psi                 # contoh pemantauan PSI
python -m src.diagram             # diagram arsitektur
streamlit run app/streamlit_app.py""",
    language="bash",
)
