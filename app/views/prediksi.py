import io
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURES,
    MODEL_CODES,
    MODEL_LABEL,
    RISK_STATUS,
    angka,
    angka_ringkas,
    explain_categorical_nb,
    explain_gaussian_nb,
    explain_knn,
    explain_tree,
    feature_label,
    grafik_kontribusi,
    is_dark,
    kontribusi_atribut,
    load_metadata,
    load_models,
    load_results,
    load_training_df,
    out_of_range,
    palette,
    predict_one,
    tabel,
)
from src.layanan import periksa_input
from src.psi import MIN_BARIS, laporan_psi

meta = load_metadata()
models = load_models()
recommended = meta.get("model_rekomendasi", "DT")
default_index = MODEL_CODES.index(recommended) if recommended in MODEL_CODES else 0


def model_option_label(code):
    return MODEL_LABEL[code] + (" (rekomendasi)" if code == recommended else "")


def proba_chart(probs: dict):
    pal = palette()
    df = pd.DataFrame(
        {
            "kelas": [CLASS_LABEL_ID[c] for c in CLASS_ORDER],
            "kode": CLASS_ORDER,
            "prob": [probs[c] for c in CLASS_ORDER],
        }
    )
    df["label"] = (df.prob * 100).map(lambda v: angka(v, 1)) + "%"
    base = alt.Chart(df).encode(
        y=alt.Y("kelas:N", sort=[CLASS_LABEL_ID[c] for c in CLASS_ORDER], title=None,
                scale=alt.Scale(paddingInner=0.3), axis=alt.Axis(labelOverlap=False)),
        x=alt.X("prob:Q", scale=alt.Scale(domain=[0, 1.12]),
                axis=alt.Axis(format="%", title="Probabilitas", values=[0, 0.25, 0.5, 0.75, 1])),
        tooltip=[alt.Tooltip("kelas:N", title="Kelas"), alt.Tooltip("label:N", title="Probabilitas")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "kode:N",
            scale=alt.Scale(domain=CLASS_ORDER, range=[pal["risk"][c] for c in CLASS_ORDER]),
            legend=None,
        )
    )
    text = base.mark_text(align="left", dx=4, color="#f0efec" if is_dark() else "#0b0b0b").encode(text="label:N")
    return (bars + text).properties(height=alt.Step(34))


def clinical_flags(age, sbp, dbp, temp_f, hr) -> list[str]:
    flags = []
    if sbp >= 140 or dbp >= 90:
        flags.append("Tekanan darah ≥ 140/90 mmHg termasuk hipertensi dalam kehamilan (rekomendasi ISSHP 2021; "
                     "Magee et al., 2022).")
    if temp_f >= 100.4:
        flags.append("Suhu ≥ 38 °C (100,4 °F) menandakan demam.")
    if hr > 100:
        flags.append("Denyut jantung > 100 bpm (takikardia).")
    if age < 20 or age > 35:
        flags.append("Usia < 20 atau > 35 tahun merupakan faktor risiko kehamilan.")
    return flags


def render_result(code: str, x: np.ndarray):
    model = models[code]
    pred, probs = predict_one(model, x)
    status = RISK_STATUS[pred]
    msg = f"**Prediksi: {CLASS_LABEL_ID[pred]}** · {MODEL_LABEL[code]} · keyakinan {probs[pred]:.0%}"
    {"green": st.success, "orange": st.warning, "red": st.error}[status["warna"]](msg, icon=status["ikon"])
    st.altair_chart(proba_chart(probs), width="stretch")

    ood = out_of_range(x)
    if ood:
        st.warning(
            "Input berada di luar rentang data latih, sehingga prediksi kurang dapat diandalkan:\n\n- "
            + "\n- ".join(ood),
            icon=":material/travel_explore:",
        )

    age, sbp, dbp, _, temp_f, hr = x
    flags = clinical_flags(age, sbp, dbp, temp_f, hr)
    if flags:
        st.info("**Catatan klinis umum (bukan keluaran model):**\n\n- " + "\n- ".join(flags),
                icon=":material/stethoscope:")

    dasar, kontribusi = kontribusi_atribut(code, tuple(x.tolist()))
    st.session_state["prediksi_terakhir"] = {
        "model": MODEL_LABEL[code], "prediksi": CLASS_LABEL_ID[pred], "peluang": {CLASS_LABEL_ID[c]: p for c, p in probs.items()},
        "atribut": dict(zip(FEATURES, x.tolist())), "rata2_latar": dasar, "kontribusi": dict(zip(FEATURES, kontribusi)),
        "di_luar_data_latih": ood,
    }

    with st.expander("Mengapa model memprediksi ini?", icon=":material/psychology:", expanded=True):
        st.markdown(
            f"Rata-rata peluang Risiko Tinggi pada data latih adalah **{angka(100 * dasar, 1)}%**. Nilai pemeriksaan ibu ini "
            f"menggesernya menjadi **{angka(100 * probs['high risk'], 1)}%**. Batang menunjukkan besar pergeseran dari tiap atribut:"
        )
        st.altair_chart(grafik_kontribusi(dict(zip(FEATURES, x)), dict(zip(FEATURES, kontribusi))), width="stretch")
        if code == "DT":
            st.markdown("Jalur keputusan yang dilalui data ini pada pohon keputusan:")
            for i, s in enumerate(explain_tree(model, x), 1):
                st.markdown(f"{i}. {s}")
            st.markdown(f"→ daun berlabel **{CLASS_LABEL_ID[pred]}**")
        elif code in ("NB-G", "NB-K"):
            st.markdown(
                "Naive Bayes menjumlahkan log-likelihood tiap atribut, log P(atribut | kelas), "
                "ditambah log prior kelas. Nilai yang lebih besar (kurang negatif) berarti atribut "
                "tersebut lebih mendukung kelas itu."
            )
            fn = explain_gaussian_nb if code == "NB-G" else explain_categorical_nb
            st.dataframe(tabel(fn(model, x), 3, {"Nilai": angka_ringkas}), hide_index=True)
        elif code == "KNN":
            k = model.named_steps["clf"].n_neighbors
            st.markdown(f"KNN memakai suara mayoritas dari **{k} tetangga terdekat** pada data latih:")
            tetangga = explain_knn(model, x)
            kolom = {c: angka_ringkas for c in tetangga.select_dtypes("float").columns if c != "Jarak"}
            st.dataframe(tabel(tetangga, 3, kolom), hide_index=True)
        elif code == "RF":
            suara = model.named_steps["clf"]
            st.markdown(f"Random Forest merata-ratakan peluang dari **{len(suara.estimators_)} pohon keputusan**, sehingga tidak "
                        "punya satu jalur aturan seperti Decision Tree.")

    with st.expander("Bandingkan semua algoritma", icon=":material/compare_arrows:"):
        rows = []
        for c in MODEL_CODES:
            p, pr = predict_one(models[c], x)
            rows.append({"Algoritma": MODEL_LABEL[c], "Prediksi": CLASS_LABEL_ID[p],
                         **{CLASS_LABEL_ID[k]: 100 * pr[k] for k in CLASS_ORDER}})
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={
                CLASS_LABEL_ID[k]: st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)
                for k in CLASS_ORDER
            },
        )


def render_single():
    col_in, col_out = st.columns([1, 1.25], gap="large")
    with col_in:
        st.subheader("Data pemeriksaan")
        code = st.selectbox(
            "Algoritma", MODEL_CODES, index=default_index, format_func=model_option_label,
            help="Dipilih dari evaluasi Skenario B: macro-F1 tertinggi; jika selisihnya tidak signifikan, dipilih recall Risiko Tinggi tertinggi.",
        )
        age = st.number_input("Usia (tahun)", min_value=10, max_value=70, value=25, step=1)
        c1, c2 = st.columns(2)
        sbp = c1.number_input("Tekanan darah sistolik (mmHg)", 60, 220, 120, step=1)
        dbp = c2.number_input("Tekanan darah diastolik (mmHg)", 30, 140, 80, step=1)

        u1, u2 = st.columns(2)
        bs_unit = u1.segmented_control("Satuan gula darah", ["mmol/L", "mg/dL"], default="mmol/L", required=True)
        t_unit = u2.segmented_control("Satuan suhu", ["°C", "°F"], default="°C", required=True)
        c1, c2 = st.columns(2)
        if bs_unit == "mg/dL":
            bs = c1.number_input("Gula darah (mg/dL)", 36.0, 540.0, 135.0, step=1.0) / 18.0
        else:
            bs = c1.number_input("Gula darah (mmol/L)", 2.0, 30.0, 7.5, step=0.1, format="%.1f")
        if t_unit == "°C":
            temp_f = c2.number_input("Suhu tubuh (°C)", 34.0, 42.0, 36.7, step=0.1, format="%.1f") * 9 / 5 + 32
        else:
            temp_f = c2.number_input("Suhu tubuh (°F)", 93.0, 108.0, 98.0, step=0.1, format="%.1f")

        hr = st.number_input("Denyut jantung (bpm)", 40, 200, 76, step=1)
        st.caption(
            f"Nilai yang dikirim ke model: gula darah **{angka(bs, 2)} mmol/L**, suhu **{angka(temp_f, 1)} °F** "
            "(satuan sesuai dataset)."
        )

    with col_out:
        st.subheader("Hasil")
        if sbp <= dbp:
            st.error("Tekanan sistolik harus lebih besar daripada diastolik. Periksa kembali input.",
                     icon=":material/error:")
        else:
            render_result(code, np.array([age, sbp, dbp, bs, temp_f, hr], dtype=float))


NAMA_KOLOM = {
    "Age": ["usia", "umur"],
    "SystolicBP": ["sistolik", "tekanan darah sistolik", "tekanan sistolik"],
    "DiastolicBP": ["diastolik", "tekanan darah diastolik", "tekanan diastolik"],
    "BS": ["gula darah", "kadar gula darah", "gula"],
    "BodyTemp": ["suhu", "suhu tubuh"],
    "HeartRate": ["denyut jantung", "detak jantung", "nadi"],
}


def baca_csv(isi: bytes) -> pd.DataFrame:
    """Menerima CSV dengan pemisah koma atau titik koma, desimal titik atau koma (bawaan Excel
    berbahasa Indonesia), serta nama kolom asli atau bahasa Indonesia."""
    teks = isi.decode("utf-8-sig")
    pemisah = ";" if teks.split("\n", 1)[0].count(";") > teks.split("\n", 1)[0].count(",") else ","
    df = pd.read_csv(io.StringIO(teks), sep=pemisah, dtype=str, skipinitialspace=True)
    padanan = {n: f for f, daftar in NAMA_KOLOM.items() for n in [f.lower(), *daftar]}
    # "Suhu (°C)", "suhu_tubuh", dan "Suhu Tubuh" dianggap kolom yang sama.
    sederhana = [re.sub(r"\s+", " ", re.sub(r"\(.*?\)|_", " ", str(c))).strip().lower() for c in df.columns]
    df.columns = [padanan.get(n, str(c).strip()) for n, c in zip(sederhana, df.columns)]
    kembar = [f for f in FEATURES if list(df.columns).count(f) > 1]
    if kembar:
        raise ValueError("ada lebih dari satu kolom untuk " + ", ".join(feature_label(f) for f in kembar))
    for f in FEATURES:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f].str.strip().str.replace(",", ".", regex=False), errors="coerce")
    return df


def unggah_data(kunci: str) -> pd.DataFrame | None:
    """Mengunggah CSV, mengubah satuannya, dan menyisihkan baris yang tidak valid."""
    c1, c2 = st.columns(2)
    gula = c1.radio("Satuan gula darah di file", ["mmol/L", "mg/dL"], horizontal=True, key=f"gula_{kunci}")
    suhu = c2.radio("Satuan suhu di file", ["°F", "°C"], horizontal=True, key=f"suhu_{kunci}")
    up = st.file_uploader("File CSV", type=["csv"], key=f"file_{kunci}")
    if up is None:
        return None
    try:
        df_in = baca_csv(up.getvalue())
    except (UnicodeDecodeError, ValueError) as e:
        st.error(f"File tidak dapat dibaca: {e}")
        return None
    missing = [f for f in FEATURES if f not in df_in.columns]
    if missing:
        st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing))
        return None
    if gula == "mg/dL":
        df_in["BS"] = df_in.BS / 18
    if suhu == "°C":
        df_in["BodyTemp"] = df_in.BodyTemp * 9 / 5 + 32
    alasan = pd.Series(["; ".join(periksa_input(r)) for r in df_in[FEATURES].to_dict("records")], index=df_in.index, dtype=str)
    bad = alasan.ne("")
    if bad.any():
        st.warning(f"{int(bad.sum())} baris dilewati karena tidak valid. Baris pertama data dihitung sebagai baris 1.")
        st.dataframe(pd.DataFrame({"Baris": df_in.index[bad] + 1, "Alasan": alasan[bad]}), hide_index=True)
    if bad.all():
        st.error("Tidak ada baris yang valid. Periksa pilihan satuan dan isi file.")
        return None
    return df_in.loc[~bad].copy()


def render_batch():
    st.subheader("Prediksi banyak data sekaligus")
    st.markdown(
        "Unggah file CSV dengan kolom " + ", ".join(f"`{f}`" for f in FEATURES) + ". Nama kolom berbahasa Indonesia "
        "(misalnya Usia, Sistolik, Diastolik, Gula darah, Suhu, Denyut jantung) dan file CSV dari Excel berbahasa Indonesia juga bisa dibaca."
    )
    template = pd.DataFrame([[25, 120, 80, 7.5, 98.0, 76], [35, 140, 90, 13.0, 98.0, 70]], columns=FEATURES)
    st.download_button("Unduh contoh CSV", template.to_csv(index=False), "contoh_input.csv", "text/csv",
                       icon=":material/download:")
    code = st.selectbox("Algoritma", MODEL_CODES, index=default_index, format_func=model_option_label,
                        key="model_batch")
    batas = load_results()["ambang"]
    batas = batas[(batas.model == code) & (batas.kapasitas > 0)].set_index("kapasitas").ambang_final
    batas = batas[np.isfinite(batas)]
    kap = st.select_slider("Kapasitas tindak lanjut per 100 ibu", batas.index.tolist(),
                           value=min(batas.index, key=lambda k: abs(k - load_results()["meta_uas"]["kapasitas_acuan"])),
                           help="Menentukan ambang peluang Risiko Tinggi untuk kolom Didahulukan. Dasarnya ada di halaman Model.")
    df = unggah_data("batch")
    if df is None:
        return
    m = models[code]
    Xv = df[FEATURES].to_numpy(dtype=float)
    proba = m.predict_proba(Xv)
    out = df.assign(Prediksi=[CLASS_LABEL_ID[p] for p in m.predict(Xv)])
    for c in CLASS_ORDER:
        out[f"P({CLASS_LABEL_ID[c]})"] = proba[:, list(m.classes_).index(c)].round(4)
    tinggi = f"P({CLASS_LABEL_ID['high risk']})"
    out["Didahulukan"] = np.where(proba[:, list(m.classes_).index("high risk")] >= batas[kap], "Ya", "Tidak")
    out = out.sort_values(tinggi, ascending=False, kind="stable")
    st.markdown(f"**{int(out.Didahulukan.eq('Ya').sum())} dari {len(out)} ibu** didahulukan, yaitu yang peluang Risiko Tingginya "
                f"minimal {angka(batas[kap], 2)}. Data diurutkan dari peluang tertinggi.")
    st.dataframe(tabel(out, 4, {c: angka_ringkas for c in FEATURES if out[c].dtype.kind == "f"}), hide_index=True)
    st.download_button("Unduh hasil prediksi", out.to_csv(index=False), "hasil_prediksi.csv", "text/csv",
                       icon=":material/download:")


def render_pantau():
    st.subheader("Pemantauan pergeseran data (PSI)")
    st.markdown(
        "Model hanya bisa dipercaya selama data barunya mirip dengan data latih. *Population Stability Index* (PSI) mengukur "
        "perbedaan sebaran keduanya: di bawah **0,10** stabil, **0,10–0,25** perlu diperhatikan, dan di atas **0,25** bergeser."
    )
    res = load_results()
    contoh = res["psi_contoh"]
    sumber = st.selectbox("Data yang diperiksa", ["Unggah CSV sendiri", *contoh.contoh.unique()], index=1)
    if sumber == "Unggah CSV sendiri":
        df = unggah_data("pantau")
        if df is None:
            return
        hasil = laporan_psi(load_training_df(), df, models[recommended])
        if len(df) < MIN_BARIS:
            kecil = res["psi_sampel"].set_index("n")["persen_melewati_0.10"]
            st.warning(
                f"Hanya ada {len(df)} baris valid. Dengan data sesedikit ini PSI mudah tinggi karena kebetulan: pada 50 baris, "
                f"{angka(kecil[50], 0)}% pemeriksaan melewati 0,10 walaupun datanya tidak bergeser. Kumpulkan minimal {MIN_BARIS} baris.",
                icon=":material/warning:")
    else:
        hasil = contoh[contoh.contoh == sumber]
        st.caption("Contoh buatan dari 200 baris data latih, untuk menunjukkan cara membaca PSI.")
    tampil = pd.DataFrame({"Variabel": [feature_label(v) if v in FEATURES else v for v in hasil.variabel], "PSI": hasil.psi,
                           "Status": hasil.status})
    st.dataframe(tabel(tampil), hide_index=True)
    geser = tampil[tampil.Status == "Bergeser"].Variabel.tolist()
    if geser:
        st.error("Bergeser: " + ", ".join(geser) + ". Periksa alat ukur, satuan, dan kelompok pasiennya sebelum memakai prediksi.",
                 icon=":material/error:")
    elif (tampil.Status != "Stabil").any():
        st.warning("Ada variabel yang perlu diperhatikan. Periksa lagi pada periode berikutnya.", icon=":material/warning:")
    else:
        st.success("Semua variabel stabil.", icon=":material/check_circle:")


st.title("Prediksi Tingkat Risiko Kehamilan")
st.caption(
    "Masukkan hasil pemeriksaan ibu hamil. Model memperkirakan tingkat risiko "
    "(rendah / sedang / tinggi) berdasarkan pola pada dataset *Maternal Health Risk* (UCI)."
)
tab_single, tab_batch, tab_pantau = st.tabs(
    [":material/person: Satu pasien", ":material/table: Banyak data (CSV)", ":material/monitoring: Pemantauan data"]
)
with tab_single:
    render_single()
with tab_batch:
    render_batch()
with tab_pantau:
    render_pantau()

st.divider()
st.caption(
    ":material/info: Hasil ini adalah alat bantu skrining edukatif dari model data mining dan **tidak** "
    "menggantikan diagnosis bidan atau dokter. Model dilatih pada data dari Bangladesh sehingga "
    "belum divalidasi untuk populasi Indonesia."
)
