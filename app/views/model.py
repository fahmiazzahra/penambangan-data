import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from common import (
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURES,
    MODEL_CODES,
    MODEL_LABEL,
    NAMA_PENDEK,
    ROOT,
    SCENARIO_LABEL,
    TARGET,
    angka,
    feature_label,
    grafik_kontribusi,
    is_dark,
    load_metadata,
    load_results,
    nilai_p,
    palette,
    tabel,
)
from gaya import judul_kartu, kepala, legenda, pil
from src.config import RANDOM_STATE
from src.data import build_scenarios
from src.models import build_extra_models, build_models

res = load_results()
summ, folds = res["ringkasan"], res["per_fold"]
if summ is None or folds is None:
    st.warning("Hasil eksperimen belum tersedia. Jalankan `python -m src.experiment` terlebih dahulu.")
    st.stop()

meta_exp = res["meta"] or {}
pal = palette()
MODELS = ["BASELINE"] + MODEL_CODES
METRICS = {
    "f1_macro": "Macro-F1",
    "accuracy": "Akurasi",
    "balanced_accuracy": "Balanced accuracy",
    "recall_high": "Recall Risiko Tinggi",
    "recall_mid": "Recall Risiko Sedang",
    "recall_low": "Recall Risiko Rendah",
    "precision_high": "Presisi Risiko Tinggi",
    "auc_ovr_macro": "ROC-AUC (OvR, macro)",
}

tuned = summ[(summ.konfigurasi == "tuned") | (summ.model == "BASELINE")]
best = load_metadata()["model_rekomendasi"]
PROPOSAL = ("NB-G", "NB-K", "DT", "KNN")

skor_b = tuned[(tuned.skenario == "B") & (tuned.model != "BASELINE")].set_index("model").sort_values("f1_macro_mean", ascending=False)
peringkat = [best, *[m for m in skor_b.index if m != best]]
kepala("Model", "Enam model, satu cara pengujian",
       "Naive Bayes, Decision Tree, dan KNN adalah algoritma utama sesuai proposal. Random Forest dan Logistic Regression "
       "ditambahkan sebagai pembanding. Semuanya diuji 100 kali pada data yang tidak dipakai untuk melatih.")
st.html('<div class="peringkat">' + "".join(
    f'<div class="{"juara" if m == best else ""}"><div class="atas"><div><b>{MODEL_LABEL[m]}</b>'
    f'<small>{"Algoritma proposal" if m in PROPOSAL else "Pembanding untuk UAS"}</small></div>'
    f'<span class="lencana">{"Dipilih" if m == best else f"Peringkat {n}"}</span></div>'
    f'<div class="skor">{angka(skor_b.f1_macro_mean[m])} <small>macro-F1</small></div>'
    f'<div class="tiga"><div><b>{angka(skor_b.recall_high_mean[m])}</b><small>recall tinggi</small></div>'
    f'<div><b>{angka(skor_b.accuracy_mean[m])}</b><small>akurasi</small></div>'
    f'<div><b>{angka(skor_b.waktu_latih_ms_mean[m], 0 if skor_b.waktu_latih_ms_mean[m] >= 10 else 1)} ms</b><small>waktu latih</small></div></div></div>'
    for n, m in enumerate(peringkat, 1)) + "</div>")
u = res["uji"]
u = u[(u.skenario == "B") & (u.metrik == "f1_macro") & ~u["signifikan_0.05"] & ((u.model_1 == best) | (u.model_2 == best))]
setara = [m for m in peringkat if m != best and m in set(u.model_1) | set(u.model_2)]
pil([f"{load_metadata()['dataset']['n_latih']} baris unik", f"Nested cross-validation {meta_exp.get('repeats', 10)}×{meta_exp.get('outer_folds', 10)}",
     f"Tuning grid search {meta_exp.get('inner_folds', 5)}-fold", f"Seed {RANDOM_STATE}"])
if setara:
    st.caption(f"Macro-F1 {MODEL_LABEL[best]} belum berbeda secara signifikan dari " + " dan ".join(MODEL_LABEL[m] for m in setara)
               + ". Dari model yang setara itu dipilih yang recall Risiko Tingginya paling besar.")


def tab_perbandingan():
    # ----------------------------------------------------------------------------- ringkasan utama
    a = tuned[tuned.skenario == "A"].set_index("model")
    overlap = meta_exp.get("baris_uji_dengan_salinan_di_data_latih", {})
    infl = (a.f1_macro_mean - skor_b.f1_macro_mean).drop("BASELINE", errors="ignore")
    c1, c2 = st.columns([1.25, 1])
    with c1.container(key="kartu_metrik", height="stretch"):
        judul_kartu("Perbandingan metrik antarmodel", "Rata-rata pada data tanpa duplikat (Skenario B)")
        ukuran = {"f1_macro": "Macro-F1", "recall_high": "Recall Risiko Tinggi", "accuracy": "Akurasi"}
        d = pd.concat([pd.DataFrame({"Model": [MODEL_LABEL[m] for m in peringkat], "Ukuran": n, "nilai": [skor_b.loc[m, f"{k}_mean"] for m in peringkat]})
                       for k, n in ukuran.items()])
        d["teks"] = d.nilai.map(angka)
        legenda([("■", w, n) for w, n in zip(pal["seri"], ukuran.values())])
        st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=3, size=9).encode(
            y=alt.Y("Model:N", sort=[MODEL_LABEL[m] for m in peringkat], title=None, scale=alt.Scale(paddingInner=0.25), axis=alt.Axis(labelLimit=170, labelOverlap=False)),
            yOffset=alt.YOffset("Ukuran:N", sort=list(ukuran.values())),
            x=alt.X("nilai:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
            color=alt.Color("Ukuran:N", sort=list(ukuran.values()), scale=alt.Scale(domain=list(ukuran.values()), range=pal["seri"]), legend=None),
            tooltip=["Model", "Ukuran", alt.Tooltip("teks:N", title="Nilai")]).properties(height=330), width="stretch")
    with c2.container(key="kartu_kelas", height="stretch"):
        judul_kartu("Metrik per kelas", "Presisi, recall, dan F1 tiap tingkat risiko")
        kode = st.selectbox("Model", peringkat, format_func=MODEL_LABEL.get, key="model_kelas")
        f = folds[(folds.skenario == "B") & (folds.konfigurasi == "tuned") & (folds.model == kode)]
        jumlah = load_metadata()["dataset"]["distribusi_kelas"]
        st.dataframe(tabel(pd.DataFrame([
            {"Kelas": CLASS_LABEL_ID[k], "Presisi": f[f"precision_{k.split()[0]}"].mean(), "Recall": f[f"recall_{k.split()[0]}"].mean(),
             "F1": f[f"f1_{k.split()[0]}"].mean(), "Ibu": jumlah[k]} for k in CLASS_ORDER])), hide_index=True)
        st.html('<div class="catatan">Risiko Sedang paling sulit dikenali semua model, karena nilai pemeriksaannya banyak yang mirip dengan '
                "Risiko Rendah. Karena itu akurasi saja tidak cukup untuk menilai model.</div>")

    st.subheader("Pengaruh data duplikat")
    row = st.columns(2)
    row[0].metric("Kenaikan semu macro-F1 terbesar (A − B)", angka(infl.max(), 3, True), MODEL_LABEL[infl.idxmax()],
                  delta_color="off", delta_arrow="off", border=True)
    if "A" in overlap:
        row[1].metric("Baris uji A yang punya salinan di data latih", f"{angka(overlap['A']['rata2_persen'], 1)}%",
                      f"Skenario B: {angka(overlap.get('B', {}).get('rata2_persen', 0), 1)}%", delta_color="off",
                      delta_arrow="off", border=True)

    # ----------------------------------------------------------------------------- perbandingan skenario
    st.subheader("Perbandingan skenario")
    metric = st.selectbox("Metrik", list(METRICS), format_func=METRICS.get)
    plot = tuned[["skenario", "model", f"{metric}_mean", f"{metric}_std"]].rename(
        columns={f"{metric}_mean": "mean", f"{metric}_std": "sd"}
    )
    plot["Algoritma"] = plot.model.map(MODEL_LABEL)
    plot["Skenario"] = plot.skenario.map(SCENARIO_LABEL)
    plot["lo"] = plot["mean"] - plot.sd
    plot["hi"] = plot["mean"] + plot.sd
    plot["teks_mean"] = plot["mean"].map(angka)
    plot["teks_sd"] = plot.sd.map(angka)
    order = [MODEL_LABEL[m] for m in MODELS]
    enc = dict(
        x=alt.X("Algoritma:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset("Skenario:N"),
    )
    tooltip = [alt.Tooltip("Skenario:N"), alt.Tooltip("Algoritma:N"), alt.Tooltip("teks_mean:N", title="Rata-rata"),
               alt.Tooltip("teks_sd:N", title="Simpangan baku")]
    bars = alt.Chart(plot).mark_bar(size=22, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        **enc,
        y=alt.Y("mean:Q", title=METRICS[metric], scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        color=alt.Color("Skenario:N", scale=alt.Scale(domain=list(SCENARIO_LABEL.values()),
                                                      range=[pal["scenario"][s] for s in "ABC"]),
                        legend=alt.Legend(title=None, orient="top", direction="vertical")),
        tooltip=tooltip,
    )
    err = alt.Chart(plot).mark_rule(color="#898781").encode(**enc, y="lo:Q", y2="hi:Q", tooltip=tooltip)
    st.altair_chart((bars + err).properties(height=340), width="stretch")
    st.caption(
        "Skenario A memakai data mentah sehingga salinan baris yang sama bisa berada di data latih dan data uji. "
        "Selisih A − B menunjukkan seberapa besar kinerja terlihat lebih tinggi akibat duplikasi (kenaikan semu)."
    )

    with st.expander("Tabel kenaikan semu kinerja (A − B)"):
        nama = {"accuracy": "Akurasi", "f1_macro": "Macro-F1", "recall_high": "Recall Risiko Tinggi"}
        rata2 = tuned.pivot(index="model", columns="skenario", values=[f"{k}_mean" for k in nama]).reindex(MODELS)
        tampil = pd.DataFrame({"Algoritma": [MODEL_LABEL[m] for m in MODELS]}, index=MODELS)
        for k, label in nama.items():
            for s in "ABC":
                tampil[f"{label} {s}"] = rata2[(f"{k}_mean", s)]
        selisih = {f"Selisih {label} (A − B)": rata2[(f"{k}_mean", "A")] - rata2[(f"{k}_mean", "B")] for k, label in nama.items()}
        tampil = tampil.assign(**selisih)
        st.dataframe(tabel(tampil, 3, {c: (lambda v: angka(v, 3, True)) for c in selisih}), hide_index=True)

    # ----------------------------------------------------------------------------- tabel lengkap
    st.subheader("Tabel ringkasan")
    c1, c2 = st.columns(2)
    scn = c1.radio("Skenario", list(SCENARIO_LABEL), index=1, format_func=SCENARIO_LABEL.get)
    cfg = c2.radio("Konfigurasi", ["tuned", "default"],
                   format_func={"tuned": "Hasil tuning", "default": "Parameter bawaan"}.get)
    t = summ[(summ.skenario == scn) & ((summ.konfigurasi == cfg) | (summ.model == "BASELINE"))].copy()
    t["model"] = pd.Categorical(t.model, MODELS, ordered=True)
    t = t.sort_values("model")
    show = pd.DataFrame({"Algoritma": t.model.map(MODEL_LABEL)})
    for m, label in METRICS.items():
        show[label] = t[f"{m}_mean"].map(angka) + " ± " + t[f"{m}_std"].map(angka)
    st.dataframe(show, hide_index=True)

    with st.expander("Rentang kepercayaan 95% (Skenario B)"):
        ci = res["interval"]
        ci = ci.assign(teks=ci.rata2.map(angka) + " (" + ci.bawah.map(angka) + "–" + ci.atas.map(angka) + ")")
        ci = ci.pivot(index="model", columns="metrik", values="teks").reindex(MODEL_CODES)
        kolom = {"f1_macro": "Macro-F1", "recall_low": "Recall Rendah", "recall_mid": "Recall Sedang", "recall_high": "Recall Tinggi",
                 "precision_high": "Presisi Tinggi", "auc": "ROC-AUC Tinggi"}
        ci = ci[list(kolom)].rename(columns=kolom)
        ci.insert(0, "Algoritma", [MODEL_LABEL[m] for m in MODEL_CODES])
        st.dataframe(ci, hide_index=True)
        st.caption(
            "Rentang dihitung dari 100 skor fold dengan varians terkoreksi (Nadeau & Bengio, 2003), karena data latih antarfold "
            "saling tumpang tindih. Rentang yang lebar menunjukkan data uji per fold yang sedikit (sekitar 45 baris)."
        )

    st.markdown("**Kompleksitas** (rata-rata per fold)")
    cx = pd.DataFrame({
        "Algoritma": t.model.map(MODEL_LABEL),
        "Waktu latih (ms)": t.waktu_latih_ms_mean,
        "Waktu prediksi per 1.000 data (ms)": t.waktu_prediksi_ms_per_1000_mean,
        "Ukuran model (nilai tersimpan)": t.ukuran_model_mean,
    })
    st.dataframe(tabel(cx, 2, {"Ukuran model (nilai tersimpan)": lambda v: angka(v, 0)}), hide_index=True)
    st.caption(
        "Ukuran model: Decision Tree = jumlah simpul; KNN = jumlah data latih × atribut (KNN menyimpan seluruh "
        "data latih); Naive Bayes = jumlah parameter probabilitas; Random Forest = jumlah simpul semua pohon; "
        "Logistic Regression = jumlah koefisien."
    )

    # ----------------------------------------------------------------------------- confusion matrix
    st.subheader("Confusion matrix (dinormalisasi per kelas sebenarnya)")
    sub = folds[(folds.skenario == scn) & (folds.konfigurasi == cfg) & (folds.model != "BASELINE")]
    rows = []
    short = {c: CLASS_LABEL_ID[c].replace("Risiko ", "") for c in CLASS_ORDER}
    for m, g in sub.groupby("model"):
        cm = np.sum([np.array(json.loads(x)) for x in g.cm], axis=0)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        for i, ta in enumerate(CLASS_ORDER):
            for j, pr in enumerate(CLASS_ORDER):
                rows.append({"Algoritma": MODEL_LABEL[m], "Aktual": short[ta], "Prediksi": short[pr],
                             "proporsi": cmn[i, j], "teks": angka(cmn[i, j], 2), "persen": angka(100 * cmn[i, j], 1) + "%",
                             "jumlah": int(cm[i, j])})
    cmdf = pd.DataFrame(rows)
    lab = [short[c] for c in CLASS_ORDER]
    strong, weak = ("#0b0b0b", "#f0efec") if is_dark() else ("#ffffff", "#0b0b0b")
    for awal in range(0, len(MODEL_CODES), 3):
        for kolom, m in zip(st.columns(3), MODEL_CODES[awal:awal + 3]):
            base = alt.Chart(cmdf[cmdf.Algoritma == MODEL_LABEL[m]]).encode(
                x=alt.X("Prediksi:N", sort=lab, axis=alt.Axis(labelAngle=0, labelOverlap=False)),
                y=alt.Y("Aktual:N", sort=lab, title="Kelas sebenarnya", axis=alt.Axis(labelOverlap=False)),
                tooltip=["Algoritma", alt.Tooltip("Aktual:N", title="Kelas sebenarnya"), "Prediksi",
                         alt.Tooltip("persen:N", title="Proporsi"), alt.Tooltip("jumlah:Q", title="Jumlah (akumulasi fold)")],
            )
            heat = base.mark_rect().encode(
                color=alt.Color("proporsi:Q", scale=alt.Scale(domain=[0, 1], range=pal["seq"], interpolate="lab"), legend=None)
            )
            txt = base.mark_text(fontSize=12).encode(
                text=alt.Text("teks:N"),
                color=alt.when(alt.datum.proporsi > 0.55).then(alt.value(strong)).otherwise(alt.value(weak)),
            )
            kolom.markdown(f"**{MODEL_LABEL[m]}**")
            kolom.altair_chart((heat + txt).properties(height=alt.Step(48)), width="stretch")

    # ----------------------------------------------------------------------------- uji statistik
    st.subheader("Uji signifikansi antaralgoritma")
    uji = res["uji"]
    if uji is not None:
        met = st.segmented_control("Metrik uji", ["f1_macro", "recall_high"], default="f1_macro",
                                   format_func=METRICS.get, required=True)
        u = uji[(uji.skenario == scn) & (uji.metrik == met)].copy()
        u["Perbandingan"] = u.model_1.map(MODEL_LABEL) + " vs " + u.model_2.map(MODEL_LABEL)
        u["Signifikan (α = 0,05)"] = u["signifikan_0.05"].map({True: "Ya", False: "Tidak"})
        u = u[["Perbandingan", "selisih_rata2", "t", "p", "p_holm", "Signifikan (α = 0,05)"]].rename(
            columns={"selisih_rata2": "Selisih rata-rata", "p_holm": "p (Holm)"}
        )
        st.dataframe(
            tabel(u, 3, {"Selisih rata-rata": lambda v: angka(v, 3, True), "t": lambda v: angka(v, 2),
                         "p": nilai_p, "p (Holm)": nilai_p}),
            hide_index=True,
        )
        st.caption(
            "Corrected resampled t-test (Nadeau & Bengio, 2003) untuk skor k-fold berulang; nilai p dikoreksi "
            "dengan metode Holm karena ada 21 perbandingan sekaligus. Hanya konfigurasi hasil tuning."
        )

    # ----------------------------------------------------------------------------- model final
    st.subheader("Model final di aplikasi")
    meta = load_metadata()
    if meta:
        rows = []
        for code, info in meta["model"].items():
            rows.append({
                "Algoritma": MODEL_LABEL[code],
                "Hyperparameter terpilih": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in info["parameter_terbaik"].items()),
                "Macro-F1 nested CV (B)": info["nested_cv_skenario_B"]["f1_macro"]["mean"],
                "Recall Risiko Tinggi (B)": info["nested_cv_skenario_B"]["recall_high"]["mean"],
            })
        st.dataframe(tabel(pd.DataFrame(rows)), hide_index=True)
        st.caption(
            f"Model dilatih ulang pada seluruh {meta['dataset']['n_latih']} baris unik. Rekomendasi: "
            f"**{MODEL_LABEL[meta['model_rekomendasi']]}** ({meta['dasar_rekomendasi']})."
        )


# ============================================================================= kurva dan ambang
def tab_ambang():
    kurva, ci = res["kurva"], res["interval"].set_index(["model", "metrik"])
    prevalensi = res["meta_uas"]["prevalensi_tinggi"]
    st.subheader("Kurva ROC dan precision-recall untuk Risiko Tinggi")
    pilih = st.multiselect("Model yang ditampilkan", MODEL_CODES, default=[best] + [m for m in ("NB-K", "RF", "DT") if m != best][:2],
                           format_func=MODEL_LABEL.get, max_selections=3)
    if pilih:
        d = kurva[kurva.model.isin(pilih)].assign(Algoritma=lambda t: t.model.map(MODEL_LABEL))
        # Warna mengikuti urutan pilihan; pola garis membedakan model tanpa bergantung pada warna.
        nama = [MODEL_LABEL[m] for m in pilih]
        warna = alt.Color("Algoritma:N", sort=nama, scale=alt.Scale(domain=nama, range=pal["seri"][:len(nama)]),
                          legend=alt.Legend(title=None, orient="top", direction="vertical"))
        pola = alt.StrokeDash("Algoritma:N", sort=nama, scale=alt.Scale(domain=nama, range=[[1, 0], [6, 3], [2, 2]][:len(nama)]), legend=None)
        koma = "replace(format(datum.value, '.1f'), '.', ',')"
        for kol, jenis, sx, sy in zip(st.columns(2), ["ROC", "PR"], ["Proporsi alarm keliru", "Recall Risiko Tinggi"],
                                      ["Recall Risiko Tinggi", "Presisi Risiko Tinggi"]):
            t = d[d.kurva == jenis].assign(tx=lambda t: t.x.map(lambda v: angka(v, 2)), ty=lambda t: t.y.map(lambda v: angka(v, 2)))
            garis = alt.Chart(t).mark_line(strokeWidth=2).encode(
                x=alt.X("x:Q", title=sx, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(labelExpr=koma)),
                y=alt.Y("y:Q", title=sy, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(labelExpr=koma)), color=warna, strokeDash=pola,
                tooltip=["Algoritma", alt.Tooltip("tx:N", title=sx), alt.Tooltip("ty:N", title=sy)])
            acak = pd.DataFrame({"x": [0, 1], "y": [0, 1] if jenis == "ROC" else [prevalensi, prevalensi]})
            dasar = alt.Chart(acak).mark_line(color="#898781", strokeWidth=1).encode(x="x:Q", y="y:Q")
            kol.markdown(f"**Kurva {'ROC' if jenis == 'ROC' else 'precision-recall'}**")
            kol.altair_chart((dasar + garis).properties(height=300), width="stretch")
        st.caption(
            "Garis abu-abu adalah tebakan acak. ROC-AUC: "
            + "; ".join(f"{MODEL_LABEL[m]} **{angka(ci.loc[(m, 'auc'), 'rata2'], 3)}** "
                        f"({angka(ci.loc[(m, 'auc'), 'bawah'], 3)}–{angka(ci.loc[(m, 'auc'), 'atas'], 3)})" for m in pilih)
            + ". Kurva dirata-ratakan dari 10 pengulangan, dan setiap baris hanya diprediksi oleh model yang tidak dilatih dengan baris itu."
        )

    st.subheader("Ambang berdasarkan kapasitas bidan")
    st.markdown(
        "Bila bidan hanya sanggup menindaklanjuti sejumlah ibu dari setiap 100 yang diperiksa, ambang peluang Risiko Tinggi bisa "
        "diatur supaya jumlah yang ditandai sesuai kapasitas itu. Ambang dipilih dari data latih, lalu dinilai pada data uji."
    )
    c1, c2, c3 = st.columns(3)
    kode = c1.selectbox("Model", MODEL_CODES, index=MODEL_CODES.index(best), format_func=MODEL_LABEL.get, key="model_ambang")
    tab = res["ambang"][res["ambang"].model == kode].set_index("kapasitas")
    kap = c2.select_slider("Kapasitas per 100 ibu", [k for k in tab.index if k > 0], value=res["meta_uas"]["kapasitas_acuan"])
    bobot = c3.number_input("1 kasus terlewat setara berapa alarm keliru?", 1, 50, 5,
                            help="Asumsi awal penulis. Sesuaikan dengan pertimbangan bidan atau dokter.")
    r = tab.loc[kap]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ambang peluang", angka(r.ambang_final, 2) if np.isfinite(r.ambang_final) else "–", border=True,
              help="Dipakai oleh model final di halaman Prediksi. Tiga angka di sebelahnya diukur pada data uji.")
    m2.metric("Ibu yang ditandai per 100", angka(100 * r.ditandai_rata2, 1), border=True)
    m3.metric("Recall Risiko Tinggi", f"{angka(100 * r.recall_rata2, 1)}%",
              f"{angka(100 * r.recall_bawah, 0)}–{angka(100 * r.recall_atas, 0)}%", delta_color="off", delta_arrow="off", border=True)
    m4.metric("Presisi", f"{angka(100 * r.presisi_rata2, 1)}%",
              f"{angka(100 * r.presisi_bawah, 0)}–{angka(100 * r.presisi_atas, 0)}%", delta_color="off", delta_arrow="off", border=True)
    if r.fold_tanpa_tanda:
        st.warning(f"Pada {int(r.fold_tanpa_tanda)} dari 100 fold, ambang ini tidak menandai siapa pun karena banyak ibu mendapat "
                   "peluang yang sama persis. Pertimbangkan kapasitas yang lebih besar.", icon=":material/warning:")

    garis = tab[tab.index > 0].reset_index()
    panjang = pd.concat([garis.assign(Ukuran=n, nilai=100 * garis[k]) for n, k in
                         (("Recall Risiko Tinggi", "recall_rata2"), ("Presisi", "presisi_rata2"), ("Alarm keliru", "alarm_keliru_rata2"))])
    panjang["teks"] = panjang.nilai.map(lambda v: angka(v, 1) + "%")
    ukuran = ["Recall Risiko Tinggi", "Presisi", "Alarm keliru"]
    dasar = alt.Chart(panjang).encode(
        x=alt.X("kapasitas:Q", title="Kapasitas tindak lanjut per 100 ibu", scale=alt.Scale(domain=[8, 62]), axis=alt.Axis(values=list(garis.kapasitas))),
        y=alt.Y("nilai:Q", title="Persen", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Ukuran:N", sort=ukuran, scale=alt.Scale(domain=ukuran, range=pal["seri"]),
                        legend=alt.Legend(title=None, orient="top", direction="vertical")),
        tooltip=["Ukuran", alt.Tooltip("kapasitas:Q", title="Kapasitas"), alt.Tooltip("teks:N", title="Nilai")])
    tegak = alt.Chart(pd.DataFrame({"kapasitas": [kap]})).mark_rule(color="#898781", strokeDash=[4, 4]).encode(x="kapasitas:Q")
    st.altair_chart((tegak + dasar.mark_line(strokeWidth=2) + dasar.mark_circle(size=70)).properties(height=300), width="stretch")

    biasa = tab.loc[0]
    biaya = pd.DataFrame(
        [("Tidak menandai siapa pun (baseline)", 0.0, 100 * prevalensi, 0.0),
         ("Menandai semua ibu", 100.0, 0.0, 100 * (1 - prevalensi)),
         ("Model, kelas paling mungkin", 100 * biasa.ditandai_rata2, biasa.fn_per_100, biasa.fp_per_100),
         (f"Model, ambang kapasitas {kap}", 100 * r.ditandai_rata2, r.fn_per_100, r.fp_per_100)],
        columns=["Aturan", "Ditandai per 100", "Terlewat per 100", "Alarm keliru per 100"])
    biaya["Biaya per 100 ibu"] = bobot * biaya["Terlewat per 100"] + biaya["Alarm keliru per 100"]
    st.markdown("**Biaya salah tebak** (dalam satuan alarm keliru)")
    st.dataframe(tabel(biaya, 1), hide_index=True)


# ============================================================================= penjelasan
def tab_penjelasan():
    st.subheader("Penjelasan global: atribut yang paling berpengaruh")
    kode = st.selectbox("Model", MODEL_CODES, index=MODEL_CODES.index(best), format_func=MODEL_LABEL.get, key="model_global")
    d = res["kepentingan"][res["kepentingan"].model == kode].sort_values("penurunan_f1", ascending=False)
    d = d.assign(nama=d.atribut.map(NAMA_PENDEK), lengkap=d.atribut.map(feature_label), teks=d.penurunan_f1.map(lambda v: angka(v, 3, True)),
                 rentang=d.bawah.map(lambda v: angka(v, 3, True)) + " sampai " + d.atas.map(lambda v: angka(v, 3, True)))
    dasar = alt.Chart(d).encode(
        y=alt.Y("nama:N", sort=d.nama.tolist(), title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
        tooltip=[alt.Tooltip("lengkap:N", title="Atribut"), alt.Tooltip("teks:N", title="Penurunan macro-F1"),
                 alt.Tooltip("rentang:N", title="Rentang 95%")])
    batang = dasar.mark_bar(size=18, color=pal["risk"]["mid risk"]).encode(
        x=alt.X("penurunan_f1:Q", title="Penurunan macro-F1",
                axis=alt.Axis(labelExpr="replace(replace(format(datum.value, '.2f'), '.', ','), '-', '−')")))
    galat = dasar.mark_rule(color="#898781").encode(x="bawah:Q", x2="atas:Q")
    st.altair_chart((batang + galat).properties(height=alt.Step(28)), width="stretch")
    st.caption(
        "Nilai satu atribut diacak pada data uji, lalu dilihat seberapa jauh macro-F1 turun (permutation importance, 10 acakan "
        "per fold). Garis abu-abu adalah rentang kepercayaan 95%. Atribut yang rentangnya melewati nol tidak terbukti berpengaruh."
    )
    aturan = ROOT / "models" / "aturan_decision_tree.txt"
    if kode == "DT" and aturan.exists():
        with st.expander("Aturan lengkap Decision Tree"):
            st.code(aturan.read_text(encoding="utf-8"), language=None)

    st.subheader("Penjelasan lokal: tiga pasien")
    lokal = res["lokal"]
    st.markdown(
        f"Tiga baris dari data uji, dijelaskan dengan model {MODEL_LABEL[lokal['model']]} yang tidak pernah dilatih dengan baris itu. "
        "Setiap batang menunjukkan berapa poin persen sebuah atribut menggeser peluang Risiko Tinggi dari rata-rata data latih "
        "(nilai Shapley, dihitung eksak dari 64 kombinasi atribut)."
    )
    for kasus in lokal["kasus"]:
        with st.container(key=f"kartu_kasus_{kasus['baris']}"):
            st.markdown(f"**{kasus['judul']}** (baris {kasus['baris']} pada data unik)")
            st.markdown(
                f"Label sebenarnya **{CLASS_LABEL_ID[kasus['aktual']]}**, prediksi **{CLASS_LABEL_ID[kasus['prediksi']]}**. Peluang Risiko "
                f"Tinggi {angka(100 * kasus['p_tinggi'], 1)}%, sedangkan rata-rata data latih {angka(100 * kasus['rata2_latar'], 1)}%."
            )
            st.altair_chart(grafik_kontribusi(kasus["atribut"], kasus["kontribusi"]), width="stretch")
            if kasus["label_lain"]:
                st.caption("Kombinasi atribut yang sama persis juga tercatat dengan label "
                           + " dan ".join(CLASS_LABEL_ID[c] for c in kasus["label_lain"]) + " di dataset.")


# ============================================================================= alarm keliru per kelompok
def tab_kelompok():
    st.subheader("Alarm keliru pada dua kelompok usia")
    st.markdown(
        "Alarm keliru adalah ibu yang sebenarnya **tidak** berisiko tinggi tetapi ditandai Risiko Tinggi. Dua kelompok yang dibandingkan "
        "adalah ibu di bawah 35 tahun dan ibu 35 tahun ke atas, karena usia 35 tahun ke atas dikenal sebagai faktor risiko kehamilan."
    )
    c1, c2 = st.columns(2)
    kode = c1.selectbox("Model", MODEL_CODES, index=MODEL_CODES.index(best), format_func=MODEL_LABEL.get, key="model_kelompok")
    aturan = c2.radio("Aturan", ["Kelas paling mungkin", "Ambang kapasitas"], horizontal=True,
                      help=f"Ambang kapasitas memakai {res['meta_uas']['kapasitas_acuan']} ibu per 100.")
    d = res["kelompok"]
    d = d[(d.model == kode) & (d.aturan == aturan)].set_index(["ukuran", "kelompok"])
    nama = {"di_bawah_35": "Di bawah 35 tahun", "35_ke_atas": "35 tahun ke atas"}
    baris = []
    for u, judul in (("alarm_keliru", "Alarm keliru"), ("recall", "Recall Risiko Tinggi")):
        for k, label in nama.items():
            r = d.loc[(u, k)]
            baris.append({"Ukuran": judul, "Kelompok": label, "nilai": 100 * r.nilai, "lo": 100 * r.bawah, "hi": 100 * r.atas, "n": int(r.n),
                          "teks": f"{angka(100 * r.nilai, 1)}%", "rentang": f"{angka(100 * r.bawah, 1)}–{angka(100 * r.atas, 1)}%"})
    t = pd.DataFrame(baris)
    for kol, judul in zip(st.columns(2), ["Alarm keliru", "Recall Risiko Tinggi"]):
        dasar = alt.Chart(t[t.Ukuran == judul]).encode(
            x=alt.X("Kelompok:N", sort=list(nama.values()), title=None, axis=alt.Axis(labelAngle=0)),
            tooltip=["Kelompok", alt.Tooltip("teks:N", title=judul), alt.Tooltip("rentang:N", title="Rentang 95%"),
                     alt.Tooltip("n:Q", title="Jumlah ibu")])
        batang = dasar.mark_bar(size=60, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            y=alt.Y("nilai:Q", title="Persen", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Kelompok:N", sort=list(nama.values()),
                            scale=alt.Scale(domain=list(nama.values()), range=[pal["risk"]["low risk"], pal["risk"]["high risk"]]), legend=None))
        galat = dasar.mark_rule(color="#898781", strokeWidth=2).encode(y="lo:Q", y2="hi:Q")
        teks = dasar.mark_text(dy=-6, color="#f0efec" if is_dark() else "#0b0b0b").encode(y="hi:Q", text="teks:N")
        kol.markdown(f"**{judul}**")
        kol.altair_chart((batang + galat + teks).properties(height=300), width="stretch")
    s = d.loc[("alarm_keliru", "selisih")]
    st.markdown(
        f"Selisih alarm keliru (35 tahun ke atas dikurangi di bawah 35 tahun) adalah **{angka(100 * s.nilai, 1, True)} poin persen** "
        f"dengan rentang 95% {angka(100 * s.bawah, 1, True)} sampai {angka(100 * s.atas, 1, True)}. "
        + ("Rentangnya tidak melewati nol, sehingga perbedaan ini kecil kemungkinannya hanya kebetulan."
           if s.bawah > 0 or s.atas < 0 else "Rentangnya melewati nol, sehingga perbedaan ini belum bisa dipastikan.")
    )
    st.dataframe(t[["Ukuran", "Kelompok", "n", "teks", "rentang"]].rename(columns={"n": "Jumlah ibu", "teks": "Nilai", "rentang": "Rentang 95%"}),
                 hide_index=True)
    st.caption(
        f"Nilai adalah rata-rata dari 10 pengulangan. Rentang dihitung dengan {angka(res['meta_uas']['n_bootstrap'], 0)} sampel bootstrap. "
        "Jumlah ibu adalah penyebutnya: yang tidak berisiko tinggi untuk alarm keliru, dan yang berisiko tinggi untuk recall."
    )


# ============================================================================= laboratorium
LANGKAH = [
    ("Pemuatan data", "1.014 baris dibaca, lalu diperiksa nilai kosong, nilai tidak wajar, dan duplikatnya."),
    ("Pembersihan", "562 duplikat persis dihapus. Baris dengan nilai sama tetapi label berbeda dikunci dalam satu grup."),
    ("Pelatihan enam model", "Tuning dijalankan hanya di data latih pada setiap fold, sehingga data uji tidak ikut memengaruhi."),
    ("Evaluasi", "Macro-F1, recall tiap kelas, rentang kepercayaan, uji signifikansi, dan ambang sesuai kapasitas bidan."),
    ("Penyajian", "Model terpilih dipakai di halaman Prediksi dan API. AI Studio menjelaskan hasilnya."),
]


@st.cache_data(max_entries=60, show_spinner=False)
def latih_ulang(kode: str, parameter: tuple, n_fold: int, seed: int) -> pd.DataFrame:
    """Satu kali stratified group k-fold pada data tanpa duplikat, dengan parameter pilihan pengguna."""
    b = build_scenarios()["B"]
    X, y, grup = b["data"][FEATURES].to_numpy(dtype=float), b["data"][TARGET].to_numpy(), b["groups"].to_numpy()
    atur = {k: StandardScaler() if v == "StandardScaler" else v for k, v in parameter}
    pipa = (build_models() | build_extra_models())[kode]["pipeline"].set_params(**atur)
    skor = []
    for latih, uji in StratifiedGroupKFold(n_fold, shuffle=True, random_state=seed).split(X, y, grup):
        tebak = clone(pipa).fit(X[latih], y[latih]).predict(X[uji])
        skor.append({"f1_macro": f1_score(y[uji], tebak, average="macro", zero_division=0), "recall_high": (tebak[y[uji] == "high risk"] == "high risk").mean(),
                     "accuracy": (tebak == y[uji]).mean()})
    return pd.DataFrame(skor)


def tab_lab():
    c1, c2 = st.columns([1.15, 1])
    with c1.container(key="kartu_lab", height="stretch"):
        judul_kartu("Laboratorium parameter", "Ubah pengaturan model, lalu latih dan uji ulang.", "science")
        kode = st.selectbox("Algoritma", ["RF", "DT", "KNN"], format_func=MODEL_LABEL.get, key="lab_model")
        seimbang = ("clf__class_weight", "balanced")
        if kode == "RF":
            pohon = st.slider("Jumlah pohon", 10, 200, 100, 10)
            dalam = st.slider("Kedalaman maksimum pohon", 2, 15, 4, key="lab_dalam_rf")
            parameter = (("clf__n_estimators", pohon), ("clf__max_depth", dalam), ("clf__min_samples_leaf", 5), seimbang)
        elif kode == "DT":
            dalam = st.slider("Kedalaman maksimum pohon", 2, 15, 6, key="lab_dalam_dt")
            daun = st.slider("Data minimum di setiap daun", 1, 20, 5)
            parameter = (("clf__criterion", "entropy"), ("clf__max_depth", dalam), ("clf__min_samples_leaf", daun), seimbang)
        else:
            tetangga = st.slider("Jumlah tetangga (k)", 1, 31, 13, 2)
            parameter = (("skala", "StandardScaler"), ("clf__n_neighbors", tetangga), ("clf__p", 1))
        k1, k2 = st.columns(2)
        n_fold = k1.slider("Jumlah fold", 3, 10, 5, help="Data dibagi menjadi sejumlah fold ini. Tiap fold bergantian menjadi data uji.")
        seed = k2.slider("Seed acak", 0, 100, RANDOM_STATE)
        if st.button("Latih dan uji ulang", type="primary", icon=":material/refresh:", width="stretch"):
            with st.spinner("Melatih model..."):
                st.session_state["hasil_lab"] = (MODEL_LABEL[kode], n_fold, kode, latih_ulang(kode, parameter, n_fold, seed))
        if "hasil_lab" in st.session_state:
            nama, fold, kode_hasil, skor = st.session_state["hasil_lab"]
            st.markdown(f"**Hasil {nama}, {fold} fold**")
            for kolom, (k, label) in zip(st.columns(3), (("f1_macro", "Macro-F1"), ("recall_high", "Recall tinggi"), ("accuracy", "Akurasi"))):
                kolom.metric(label, angka(skor[k].mean()), f"resmi {angka(skor_b.loc[kode_hasil, f'{k}_mean'])}",
                             delta_color="off", delta_arrow="off")
            st.caption("Hasil resmi adalah rata-rata 100 pengujian di atas. Angka percobaan ini hanya dari satu kali pembagian data, "
                       "jadi wajar kalau naik turun, dan **tidak** mengubah model yang dipakai aplikasi.")
    with c2.container(key="kartu_alur", height="stretch"):
        judul_kartu("Alur data mining", "Lima tahap dari data mentah sampai aplikasi ini.", "account_tree")
        st.html('<div class="langkah">' + "".join(f"<div><span>{n}</span><div><b>{a}</b><p>{t}</p></div></div>" for n, (a, t) in enumerate(LANGKAH, 1)) + "</div>")


for wadah, isi_tab in zip(
    st.tabs([":material/leaderboard: Perbandingan", ":material/tune: Kurva dan ambang", ":material/psychology: Penjelasan model",
             ":material/groups: Alarm keliru per kelompok", ":material/science: Laboratorium"]),
    [tab_perbandingan, tab_ambang, tab_penjelasan, tab_kelompok, tab_lab],
):
    with wadah:
        isi_tab()
