import io
import re

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURE_INFO,
    FEATURES,
    MODEL_CODES,
    MODEL_LABEL,
    TARGET,
    angka,
    angka_ringkas,
    aturan_hutan,
    explain_categorical_nb,
    explain_gaussian_nb,
    explain_knn,
    explain_tree,
    feature_label,
    kasus_serupa,
    kontribusi_atribut,
    load_metadata,
    load_models,
    load_results,
    load_training_df,
    out_of_range,
    predict_one,
    tabel,
)
from gaya import IKON, KUNCI, aman, batang_peluang, judul_kartu, kepala, meteran, simbol
from src.layanan import periksa_input
from src.psi import MIN_BARIS, laporan_psi

meta = load_metadata()
models = load_models()
recommended = meta.get("model_rekomendasi", "DT")
default_index = MODEL_CODES.index(recommended) if recommended in MODEL_CODES else 0


def model_option_label(code):
    return MODEL_LABEL[code] + (" (rekomendasi)" if code == recommended else "")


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


PROFIL = {
    "Profil rendah": (":material/check_circle:", [22, 100, 65, 7.2, 98.06, 70]),
    "Profil sedang": (":material/warning:", [30, 130, 70, 6.8, 98.06, 76]),
    "Profil tinggi": (":material/priority_high:", [35, 140, 90, 13.0, 98.06, 76]),
}
AWAL = [25, 120, 80, 7.5, 98.06, 76]


def isi_profil(nilai=None):
    """Mengisi formulir dari contoh, atau dari satu baris dataset yang dipilih acak."""
    if nilai is None:
        d = load_training_df()
        # Hanya baris yang bisa ditampilkan di formulir (denyut jantung 7 bpm di dataset dilewati).
        nilai = d.loc[(d.HeartRate >= 40) & (d.SystolicBP > d.DiastolicBP), FEATURES].sample(1).iloc[0].tolist()
    st.session_state["pasien"] = [float(v) for v in nilai]
    for k in [k for k in st.session_state if str(k).startswith("isi_")]:
        del st.session_state[k]


def kotak_angka(tempat, label, kunci, nilai, bawah, atas, langkah, **lain):
    """number_input yang nilai awalnya diambil dari pasien terakhir, dalam satuan yang sedang dipilih."""
    st.session_state.setdefault(kunci, min(atas, max(bawah, type(bawah)(round(nilai, 1)))))
    return tempat.number_input(label, bawah, atas, step=langkah, key=kunci, **lain)


def baris_faktor(x: np.ndarray, kontribusi: list[float], naik: bool) -> str:
    """Daftar atribut yang menaikkan (atau menurunkan) peluang Risiko Tinggi, dari yang terbesar."""
    d = load_training_df()
    terbesar = max(0.001, max(abs(k) for k in kontribusi))
    isi = sorted(((k, f, v) for k, f, v in zip(kontribusi, FEATURES, x) if (k >= 0) == naik), key=lambda t: -abs(t[0]))
    if not isi:
        return '<p class="kosong">Tidak ada atribut di kelompok ini.</p>'
    baris = []
    for k, f, v in isi:
        info = FEATURE_INFO[f]
        baris.append(
            f"<div><span>{info['nama']}<br><small>{angka_ringkas(round(v, 1))} {info['satuan']}, lebih tinggi dari "
            f"{angka(100 * (d[f] < v).mean(), 0)}% data (median {angka_ringkas(d[f].median())})</small></span>"
            f"<b>{angka(100 * k, 1, True)}</b>"
            f'<i><em style="width:{100 * abs(k) / terbesar:.0f}%;background:var(--{"tinggi" if naik else "utama"})"></em></i></div>')
    return f'<div class="faktor">{"".join(baris)}</div>'


def kartu_hasil(code: str, x: np.ndarray, pred: str, probs: dict, kontribusi: list[float]):
    naik = [FEATURE_INFO[f]["nama"].lower() for k, f in sorted(zip(kontribusi, FEATURES), reverse=True)[:2] if k > 0.005]
    ringkas = ("Yang paling menaikkan peluang Risiko Tinggi pada ibu ini adalah <b>" + "</b> dan <b>".join(naik) + "</b>."
               if naik else "Tidak ada nilai pemeriksaan yang cukup kuat menaikkan peluang Risiko Tinggi pada ibu ini.")
    with st.container(key="kartu_hasil"):
        st.html(
            f'<div class="hasil" data-prediksi="{CLASS_LABEL_ID[pred]}"><span class="kotak" style="background:var(--{KUNCI[pred]})">{simbol(IKON[pred])}</span>'
            f'<div><b style="color:var(--{KUNCI[pred]})">{CLASS_LABEL_ID[pred]}</b>'
            f"<small>keyakinan {angka(100 * probs[pred], 1)}%, {MODEL_LABEL[code]}</small></div></div>"
            f'{batang_peluang(probs)}<div class="catatan">{ringkas}</div>'
        )


def batas_meteran(code: str) -> tuple[float, float]:
    """Dua garis pada meteran: ambang untuk kapasitas 50 dan kapasitas acuan (30) per 100 ibu."""
    a = load_results()["ambang"]
    a = a[a.model == code].set_index("kapasitas").ambang_final
    return float(a[50]), float(a[load_results()["meta_uas"]["kapasitas_acuan"]])


def kartu_meteran(code: str, p_tinggi: float):
    pantau, dahulu = batas_meteran(code)
    label, warna = (("Didahulukan", "tinggi") if p_tinggi >= dahulu else ("Dipantau", "sedang") if p_tinggi >= pantau
                    else ("Pemeriksaan rutin", "rendah"))
    with st.container(key="kartu_meteran", height="stretch"):
        judul_kartu("Peluang Risiko Tinggi")
        st.html(meteran(p_tinggi, (pantau, dahulu), label, warna))
        st.caption(f"Garis batas {angka(pantau, 2)} dan {angka(dahulu, 2)}, sesuai kapasitas tindak lanjut 50 dan 30 dari 100 ibu.",
                   help="Ambangnya dihitung dari data latih. Rinciannya ada di halaman Model, tab Kurva dan ambang.")


def kartu_peringkat(kontribusi: list[float]):
    total = sum(abs(k) for k in kontribusi) or 1
    urut = sorted(zip(kontribusi, FEATURES), key=lambda t: -abs(t[0]))[:5]
    with st.container(key="kartu_peringkat", height="stretch"):
        judul_kartu("Atribut paling berpengaruh")
        st.html('<div class="faktor">' + "".join(
            f"<div><span>{i}. {FEATURE_INFO[f]['nama']}</span><b>{angka(100 * abs(k) / total, 0)}%</b>"
            f'<i><em style="width:{100 * abs(k) / total:.0f}%;background:var(--utama)"></em></i></div>'
            for i, (k, f) in enumerate(urut, 1)) + "</div>")


def kartu_alasan(code: str, x: np.ndarray, probs: dict, dasar: float, kontribusi: list[float]):
    p = probs["high risk"]
    with st.container(key="kartu_alasan"):
        judul_kartu("Mengapa prediksinya seperti ini?",
                    "Besar pergeseran peluang Risiko Tinggi akibat tiap atribut, dalam poin persen (nilai Shapley).", "psychology")
        st.html(f'<div class="pil-baris"><span class="pil kecil">Rata-rata data latih <b>{angka(100 * dasar, 1)}%</b></span>'
                f'<span class="pil kecil">Pergeseran ibu ini <b>{angka(100 * (p - dasar), 1, True)} poin</b></span>'
                f'<span class="pil kecil">Hasil akhir <b>{angka(100 * p, 1)}%</b></span></div>')
        naik, turun = st.columns(2, gap="large")
        naik.markdown("**Menaikkan peluang Risiko Tinggi**")
        naik.html(baris_faktor(x, kontribusi, True))
        turun.markdown("**Menurunkan peluang Risiko Tinggi**")
        turun.html(baris_faktor(x, kontribusi, False))
        if code == "RF":
            n = len(models[code].named_steps["clf"].estimators_)
            st.markdown(f"**Aturan yang paling sering dilewati** (dari {n} pohon)")
            st.html('<div class="aturan">' + "".join(f"<code>{aman(t)} · {j} pohon</code>" for t, j in aturan_hutan(models[code], x)) + "</div>")
        elif code == "DT":
            st.markdown("**Jalur keputusan pada pohon**")
            st.html('<div class="aturan">' + "".join(f"<code>{aman(t.replace('**', ''))}</code>" for t in explain_tree(models[code], x)) + "</div>")


def kartu_serupa(x: np.ndarray):
    d = kasus_serupa(x)
    lima = d.head(5)[TARGET].map(CLASS_LABEL_ID)
    terbanyak = lima.value_counts()
    semua = d[TARGET].value_counts(normalize=True)
    with st.container(key="kartu_serupa", height="stretch"):
        judul_kartu("Kasus serupa di dataset", "Ibu yang nilai pemeriksaannya paling mirip.", "groups")
        st.markdown(f"**{terbanyak.iloc[0]} dari 5** ibu paling mirip berlabel **{terbanyak.index[0]}**. Dari 25 ibu paling mirip: "
                    + ", ".join(f"{CLASS_LABEL_ID[c]} {angka(100 * semua.get(c, 0), 0)}%" for c in CLASS_ORDER) + ".")
        st.html('<div class="serupa">' + "".join(
            f'<div><b style="color:var(--{KUNCI[r[TARGET]]})">{CLASS_LABEL_ID[r[TARGET]]}</b>{angka_ringkas(r.Age)} tahun, '
            f"{angka_ringkas(r.SystolicBP)}/{angka_ringkas(r.DiastolicBP)} mmHg<br>gula darah {angka_ringkas(r.BS)}<br>jarak {angka(r.jarak, 2)}</div>"
            for _, r in d.head(3).iterrows()) + "</div>")


def kartu_andal(code: str):
    ci = load_results()["interval"].set_index(["model", "metrik"])
    with st.container(key="kartu_andal", height="stretch"):
        judul_kartu(f"Keandalan {MODEL_LABEL[code]}", "Dari 100 pengujian pada data yang tidak dipakai melatih.", "verified")
        st.html('<div class="faktor">' + "".join(
            f"<div><span>{nama}<br><small>rentang 95%: {angka(ci.loc[(code, k), 'bawah'])}–{angka(ci.loc[(code, k), 'atas'])}</small></span>"
            f"<b>{angka(ci.loc[(code, k), 'rata2'])}</b></div>"
            for nama, k in (("Macro-F1", "f1_macro"), ("Recall Risiko Tinggi", "recall_high"),
                            ("Presisi Risiko Tinggi", "precision_high"), ("ROC-AUC Risiko Tinggi", "auc"))) + "</div>")


def rincian_hitungan(code: str, x: np.ndarray):
    model = models[code]
    if code in ("NB-G", "NB-K"):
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
        st.markdown(f"Random Forest merata-ratakan peluang dari **{len(model.named_steps['clf'].estimators_)} pohon keputusan**, "
                    "sehingga tidak punya satu jalur aturan seperti Decision Tree.")
    elif code == "DT":
        st.markdown("Decision Tree mengikuti satu jalur aturan dari akar sampai daun. Peluang tiap kelas adalah komposisi kelas "
                    "data latih yang jatuh di daun yang sama.")
    else:
        st.markdown("Logistic Regression menjumlahkan hasil kali koefisien dan nilai atribut yang sudah distandardisasi, lalu "
                    "mengubahnya menjadi peluang untuk tiap kelas.")


def tabel_semua_model(x: np.ndarray):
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


def formulir() -> tuple[str, np.ndarray]:
    pasien = st.session_state.setdefault("pasien", list(AWAL))
    with st.container(key="kartu_ibu"):
        judul_kartu("Ibu dan algoritma")
        code = st.selectbox(
            "Algoritma", MODEL_CODES, index=default_index, format_func=model_option_label,
            help="Dipilih dari evaluasi Skenario B: macro-F1 tertinggi; jika selisihnya tidak signifikan, dipilih recall Risiko Tinggi tertinggi.",
        )
        age = kotak_angka(st, "Usia (tahun)", "isi_usia", pasien[0], 10, 70, 1)
    with st.container(key="kartu_tekanan"):
        judul_kartu("Tekanan darah dan jantung")
        c1, c2 = st.columns(2)
        sbp = kotak_angka(c1, "Tekanan darah sistolik (mmHg)", "isi_sistolik", pasien[1], 60, 220, 1)
        dbp = kotak_angka(c2, "Tekanan darah diastolik (mmHg)", "isi_diastolik", pasien[2], 30, 140, 1)
        hr = kotak_angka(st, "Denyut jantung (bpm)", "isi_jantung", pasien[5], 40, 200, 1)
    with st.container(key="kartu_gula"):
        judul_kartu("Gula darah dan suhu")
        u1, u2 = st.columns(2)
        bs_unit = u1.segmented_control("Satuan gula darah", ["mmol/L", "mg/dL"], default="mmol/L", required=True)
        t_unit = u2.segmented_control("Satuan suhu", ["°C", "°F"], default="°C", required=True)
        c1, c2 = st.columns(2)
        if bs_unit == "mg/dL":
            bs = kotak_angka(c1, "Gula darah (mg/dL)", "isi_gula_mg", pasien[3] * 18, 36.0, 540.0, 1.0) / 18.0
        else:
            bs = kotak_angka(c1, "Gula darah (mmol/L)", "isi_gula", pasien[3], 2.0, 30.0, 0.1, format="%.1f")
        if t_unit == "°C":
            temp_f = kotak_angka(c2, "Suhu tubuh (°C)", "isi_suhu_c", (pasien[4] - 32) * 5 / 9, 34.0, 42.0, 0.1, format="%.1f") * 9 / 5 + 32
        else:
            temp_f = kotak_angka(c2, "Suhu tubuh (°F)", "isi_suhu_f", pasien[4], 93.0, 108.0, 0.1, format="%.1f")
        st.caption(f"Nilai yang dikirim ke model: gula darah **{angka(bs, 2)} mmol/L**, suhu **{angka(temp_f, 1)} °F** "
                   "(satuan sesuai dataset).")
    x = np.array([age, sbp, dbp, bs, temp_f, hr], dtype=float)
    st.session_state["pasien"] = x.tolist()
    return code, x


def render_single():
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Profil cepat**", width="content")
        for nama, (ikon, nilai) in PROFIL.items():
            st.button(nama, icon=ikon, on_click=isi_profil, args=(nilai,))
        st.button("Acak dari dataset", icon=":material/shuffle:", on_click=isi_profil)
    kiri, kanan = st.columns([1, 1.35], gap="medium")
    with kiri:
        code, x = formulir()
    age, sbp, dbp, _, temp_f, hr = x
    if sbp <= dbp:
        kanan.error("Tekanan sistolik harus lebih besar daripada diastolik. Periksa kembali input.", icon=":material/error:")
        return
    pred, probs = predict_one(models[code], x)
    dasar, kontribusi = kontribusi_atribut(code, tuple(x.tolist()))
    ood = out_of_range(x)
    st.session_state["prediksi_terakhir"] = {
        "model": MODEL_LABEL[code], "prediksi": CLASS_LABEL_ID[pred], "peluang": {CLASS_LABEL_ID[c]: p for c, p in probs.items()},
        "atribut": dict(zip(FEATURES, x.tolist())), "rata2_latar": dasar, "kontribusi": dict(zip(FEATURES, kontribusi)),
        "di_luar_data_latih": ood,
    }
    with kanan:
        kartu_hasil(code, x, pred, probs, kontribusi)
        c1, c2 = st.columns(2)
        with c1:
            kartu_meteran(code, probs["high risk"])
        with c2:
            kartu_peringkat(kontribusi)
        if ood:
            st.warning(
                "Input berada di luar rentang data latih, sehingga prediksi kurang dapat diandalkan:\n\n- "
                + "\n- ".join(ood),
                icon=":material/travel_explore:",
            )
        flags = clinical_flags(age, sbp, dbp, temp_f, hr)
        if flags:
            st.info("**Catatan klinis umum (bukan keluaran model):**\n\n- " + "\n- ".join(flags),
                    icon=":material/stethoscope:")

    kartu_alasan(code, x, probs, dasar, kontribusi)
    c1, c2 = st.columns([1.35, 1])
    with c1:
        kartu_serupa(x)
    with c2:
        kartu_andal(code)
    with st.expander("Bandingkan semua algoritma", icon=":material/compare_arrows:"):
        tabel_semua_model(x)
    with st.expander(f"Cara {MODEL_LABEL[code]} menghitung", icon=":material/calculate:"):
        rincian_hitungan(code, x)
    st.page_link("views/ai_studio.py", label="Tanyakan prediksi ini di AI Studio", icon=":material/forum:")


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


kepala("Prediksi", "Isi hasil pemeriksaan, lihat tingkat risikonya",
       "Model langsung menghitung ulang setiap kali ada nilai yang berubah, lengkap dengan peluang tiap tingkat risiko dan alasannya.")
tab_single, tab_batch, tab_pantau = st.tabs(
    [":material/person: Satu pasien", ":material/table: Banyak data (CSV)", ":material/monitoring: Pemantauan data"]
)
with tab_single:
    render_single()
with tab_batch:
    render_batch()
with tab_pantau:
    render_pantau()

st.caption(
    ":material/info: Model dilatih pada data dari Bangladesh dan belum divalidasi untuk populasi Indonesia. "
    "Keputusan akhir tetap di tangan bidan atau dokter."
)
