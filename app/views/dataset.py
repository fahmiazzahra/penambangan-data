import altair as alt
import pandas as pd
import streamlit as st

from common import (
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURE_INFO,
    FEATURES,
    NAMA_PENDEK,
    TARGET,
    angka,
    angka_ringkas,
    feature_label,
    is_dark,
    load_raw_df,
    load_results,
    palette,
    tabel,
)
from gaya import KUNCI, judul_kartu, kartu_angka, kepala, komposisi, legenda

raw = load_raw_df()
dedup = raw.drop_duplicates()
res = load_results()
prof = res["profil"] or {}
pal = palette()

unik = dedup[TARGET].value_counts()
kepala("Dataset", f"Mengenal data {angka(len(raw), 0)} pemeriksaan ibu hamil",
       "Dataset Maternal Health Risk (UCI) berisi hasil pemeriksaan ibu hamil dari rumah sakit, klinik komunitas, dan layanan "
       "kesehatan ibu di pedesaan Bangladesh, dikumpulkan melalui sistem pemantauan berbasis IoT.")
kartu_angka([
    (angka(len(raw), 0), "baris data mentah", "database", "utama"),
    (angka(raw.duplicated().sum(), 0), f"duplikat persis, {angka(100 * raw.duplicated().mean(), 1)}% dari data", "content_copy", "sedang"),
    (angka(len(dedup), 0), "baris unik yang dipakai melatih model", "filter_alt", "utama"),
    (angka(unik["high risk"], 0), f"ibu berisiko tinggi, {angka(100 * unik['high risk'] / len(dedup), 1)}% dari baris unik", "monitor_heart", "tinggi"),
])
order = [CLASS_LABEL_ID[c] for c in CLASS_ORDER]


def grafik_komposisi():
    judul_kartu("Komposisi tingkat risiko", f"{len(dedup)} baris unik")
    c1, c2 = st.columns([1, 1.15], vertical_alignment="center")
    d = pd.DataFrame({"kode": CLASS_ORDER, "Kelas": order, "jumlah": [int(unik[k]) for k in CLASS_ORDER], "urutan": range(3)})
    d["teks"] = (100 * d.jumlah / d.jumlah.sum()).map(lambda v: angka(v, 1) + "%")
    donat = alt.Chart(d).mark_arc(innerRadius=52, outerRadius=88, padAngle=0.03, cornerRadius=4).encode(
        theta="jumlah:Q", order="urutan:Q",
        color=alt.Color("kode:N", scale=alt.Scale(domain=CLASS_ORDER, range=[pal["risk"][k] for k in CLASS_ORDER]), legend=None),
        tooltip=["Kelas", alt.Tooltip("jumlah:Q", title="Jumlah"), alt.Tooltip("teks:N", title="Proporsi")])
    c1.altair_chart(donat.properties(height=200), width="stretch")
    c2.html(komposisi([(KUNCI[k], CLASS_LABEL_ID[k], 100 * unik[k] / len(dedup), f"{unik[k]} ibu") for k in CLASS_ORDER]))


KELOMPOK_USIA = {"10–19": (10, 19), "20–24": (20, 24), "25–34": (25, 34), "35–49": (35, 49), "50–70": (50, 70)}


def kelompok_usia() -> pd.Series:
    return pd.cut(dedup.Age, [9, *(b for _, b in KELOMPOK_USIA.values())], labels=list(KELOMPOK_USIA))


def grafik_usia():
    judul_kartu("Usia dan tingkat risiko", "Jumlah ibu di tiap kelompok usia (tahun)")
    legenda([("■", f"var(--{KUNCI[k]})", CLASS_LABEL_ID[k]) for k in CLASS_ORDER])
    d = dedup.assign(usia=kelompok_usia().astype(str)).groupby(["usia", TARGET]).size().rename("jumlah").reset_index()
    d["Kelas"], d["urutan"] = d[TARGET].map(CLASS_LABEL_ID), d[TARGET].map(CLASS_ORDER.index)
    st.altair_chart(alt.Chart(d).mark_bar(size=38).encode(
        x=alt.X("usia:N", sort=list(KELOMPOK_USIA), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("jumlah:Q", title="Jumlah ibu"), order="urutan:Q",
        color=alt.Color("Kelas:N", sort=order, scale=alt.Scale(domain=order, range=[pal["risk"][k] for k in CLASS_ORDER]), legend=None),
        tooltip=[alt.Tooltip("usia:N", title="Usia"), "Kelas", alt.Tooltip("jumlah:Q", title="Jumlah")],
    ).properties(height=250), width="stretch")


def grafik_gula_sistolik():
    judul_kartu("Peta gula darah dan tekanan darah", "Setiap titik adalah satu ibu; titik gelap berarti bertumpuk")
    legenda([(t, f"var(--{KUNCI[k]})", CLASS_LABEL_ID[k]) for t, k in zip("●■▲", CLASS_ORDER)])
    d = dedup.assign(Kelas=dedup[TARGET].map(CLASS_LABEL_ID))
    koma = "replace(format(datum.value, '~g'), '.', ',')"
    st.altair_chart(alt.Chart(d).mark_point(size=65, filled=True, opacity=0.55).encode(
        x=alt.X("BS:Q", title=feature_label("BS"), scale=alt.Scale(zero=False), axis=alt.Axis(labelExpr=koma)),
        y=alt.Y("SystolicBP:Q", title="Sistolik (mmHg)", scale=alt.Scale(zero=False)),
        color=alt.Color("Kelas:N", sort=order, scale=alt.Scale(domain=order, range=[pal["risk"][k] for k in CLASS_ORDER]), legend=None),
        shape=alt.Shape("Kelas:N", sort=order, scale=alt.Scale(domain=order, range=["circle", "square", "triangle-up"]), legend=None),
        tooltip=["Kelas", alt.Tooltip("Age:Q", title="Usia"), alt.Tooltip("SystolicBP:Q", title="Sistolik"), alt.Tooltip("BS:Q", title="Gula darah")],
    ).properties(height=290), width="stretch")


def temuan_penting():
    judul_kartu("Temuan penting", ikon="lightbulb")
    tinggi = dedup[TARGET].eq("high risk")
    def persen(syarat): return angka(100 * tinggi[syarat].mean(), 1), int(syarat.sum())
    gula, n_gula = persen(dedup.BS >= 11)
    biasa, _ = persen(dedup.BS < 11)
    tensi, n_tensi = persen((dedup.SystolicBP >= 140) | (dedup.DiastolicBP >= 90))
    normal, _ = persen((dedup.SystolicBP < 140) & (dedup.DiastolicBP < 90))
    tua, n_tua = persen(dedup.Age >= 35)
    muda, _ = persen(dedup.Age < 35)
    st.html(f"""<ul class="daftar">
<li>Dari {n_gula} ibu dengan gula darah <b>11 mmol/L ke atas</b>, <b>{gula}%</b> berisiko tinggi. Di bawah itu hanya {biasa}%.</li>
<li>Dari {n_tensi} ibu dengan tekanan darah <b>140/90 mmHg ke atas</b>, <b>{tensi}%</b> berisiko tinggi, dibanding {normal}% pada ibu lainnya.</li>
<li>Pada {n_tua} ibu <b>35 tahun ke atas</b>, <b>{tua}%</b> berisiko tinggi, dibanding {muda}% pada ibu yang lebih muda.</li>
<li>Ada <b>{prof["n_vektor_konflik"]} kombinasi</b> nilai yang sama persis tetapi labelnya berbeda, sehingga tidak ada model yang bisa benar 100%.</li>
</ul>""")


def tab_mutu():
    st.subheader("Laporan mutu data")
    aneh = prof["nilai_tidak_wajar_mentah"]
    temuan = pd.DataFrame(
        [
            ("Nilai kosong", f"{prof['n_missing']} sel", "Tidak perlu penanganan. Pipeline tetap menyiapkan imputasi median."),
            ("Duplikat persis", f"{prof['n_duplikat_eksak']} baris ({angka(prof['persen_duplikat'], 1)}%)",
             "Dihapus, sehingga tersisa 452 baris unik."),
            ("Pengulangan terbanyak", f"{prof['pengulangan_maksimum']} kali untuk satu baris", "Ikut terselesaikan saat duplikat dihapus."),
            ("Atribut sama, label berbeda", f"{prof['n_vektor_konflik']} kombinasi ({prof['n_baris_unik_konflik']} baris unik)",
             "Tetap dipakai, tetapi dikunci dalam satu grup agar tidak terpisah ke data latih dan uji. Pengaruhnya diuji di Skenario C."),
            ("Nilai tidak wajar", ", ".join(f"{FEATURE_INFO[f]['nama']}: {n} baris" for f, n in aneh.items()) + " (7 bpm)",
             "Dianggap kosong, lalu diisi median data latih."),
            ("Sistolik ≤ diastolik", f"{prof['sistolik_tidak_lebih_besar_dari_diastolik']} baris", "Tidak ditemukan."),
            ("Usia di bawah 15 atau di atas 50 tahun",
             f"{prof['usia_di_bawah_15_unik']} dan {prof['usia_di_atas_50_unik']} baris unik",
             "Tidak lazim untuk ibu hamil, tetapi tidak bisa dipastikan salah. Dibiarkan dan dicatat sebagai keterbatasan."),
            ("Kelas tidak seimbang", " / ".join(f"{CLASS_LABEL_ID[c].split()[1]} {prof['distribusi_kelas_unik'][c]}" for c in CLASS_ORDER)
             + " baris unik", "Metrik utama memakai macro-F1 dan recall per kelas, bukan hanya akurasi."),
        ],
        columns=["Pemeriksaan", "Temuan", "Penanganan"],
    )
    st.table(temuan.set_index("Pemeriksaan"))

    st.subheader("Pipeline praproses")
    st.markdown(
        """
1. **Hapus duplikat persis** dan beri ID grup pada baris yang nilai atributnya identik.
2. **Bagi data** dengan stratified group k-fold 10×10. Langkah 3 sampai 5 dijalankan ulang di setiap fold, hanya pada data latih.
3. **Periksa rentang wajar.** Nilai di luar rentang fisiologis (misalnya denyut jantung 7 bpm) dianggap kosong.
4. **Isi nilai kosong** dengan median yang dihitung dari data latih.
5. **Ubah skala atau diskretisasi** sesuai kebutuhan algoritma: standardisasi atau min-max untuk KNN, standardisasi untuk
   Logistic Regression, dan diskretisasi untuk Naive Bayes Kategorikal. Decision Tree dan Random Forest tidak memerlukannya.
"""
    )

    st.subheader("Bukti data uji tidak dipakai saat pelatihan")
    b = res["pemisahan"]
    uji = b["model_tetap_sama"].dropna().astype(bool)
    k1, k2, k3 = st.columns(3)
    k1.metric("Fold yang diperiksa", len(b), border=True)
    k2.metric("Kesamaan data latih dan uji", f"{int(b.baris_sama.sum() + b.kombinasi_sama.sum())} baris", border=True,
              help="Jumlah baris atau kombinasi atribut yang muncul di data latih sekaligus di data uji.")
    k3.metric("Model tetap sama saat data uji diacak", f"{int(uji.sum())} dari {len(uji)} fold", border=True)
    st.markdown(
        "Pemeriksaan pertama membandingkan isi data latih dan data uji di setiap fold. Pemeriksaan kedua mengganti seluruh "
        "nilai dan label data uji dengan angka acak, lalu mengulang tuning dan pelatihan dari awal. Bila model yang "
        "dihasilkan tetap sama persis, berarti data uji memang tidak ikut memengaruhi pelatihan."
    )
    with st.expander("Rincian per fold"):
        st.dataframe(
            b.rename(columns={"repeat": "Pengulangan", "fold": "Fold", "n_latih": "Data latih", "n_uji": "Data uji",
                              "baris_sama": "Baris sama", "kombinasi_sama": "Kombinasi sama",
                              "sidik_data_uji": "Sidik data uji (SHA-256)", "model_tetap_sama": "Model tetap sama"}),
            hide_index=True, height=300)
        st.caption("Uji pengacakan dijalankan pada 10 fold di pengulangan pertama. Fold lain dikosongkan.")


def tab_eksplorasi():
    c1, c2 = st.columns(2)
    with c1.container(key="kartu_komposisi", height="stretch"):
        grafik_komposisi()
    with c2.container(key="kartu_usia", height="stretch"):
        grafik_usia()
    c1, c2 = st.columns([1.35, 1])
    with c1.container(key="kartu_peta", height="stretch"):
        grafik_gula_sistolik()
    with c2.container(key="kartu_temuan", height="stretch"):
        temuan_penting()

    st.subheader("Distribusi kelas: sebelum dan sesudah duplikat dihapus")
    dist = pd.concat(
        [
            raw[TARGET].value_counts().rename("jumlah").to_frame().assign(versi="Data mentah"),
            dedup[TARGET].value_counts().rename("jumlah").to_frame().assign(versi="Setelah duplikat dihapus"),
        ]
    ).reset_index(names="kode")
    dist["kelas"] = dist.kode.map(CLASS_LABEL_ID)
    dist["persen"] = (100 * dist.jumlah / dist.groupby("versi").jumlah.transform("sum")).map(lambda v: angka(v, 1)) + "%"
    chart = (
        alt.Chart(dist)
        .mark_bar(size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("kelas:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("versi:N"),
            y=alt.Y("jumlah:Q", title="Jumlah baris"),
            color=alt.Color("versi:N", scale=alt.Scale(range=[pal["scenario"]["A"], pal["scenario"]["B"]]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("versi:N", title="Versi"), alt.Tooltip("kelas:N", title="Kelas"),
                     alt.Tooltip("jumlah:Q", title="Jumlah"), alt.Tooltip("persen:N", title="Proporsi")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")
    st.markdown(
        f"Sebanyak **{raw.duplicated().sum()} baris ({angka(100 * raw.duplicated().mean(), 1)}%)** adalah salinan persis "
        "baris lain, dan satu kombinasi nilai bisa berulang hingga "
        f"**{prof.get('pengulangan_maksimum', '–')} kali**. Duplikasi paling banyak terjadi pada kelas *Risiko Sedang*, "
        "sehingga proporsi kelas berubah setelah duplikat dihapus. Bila data mentah langsung dibagi menjadi data "
        "latih dan uji, salinan yang sama dapat muncul di keduanya dan membuat akurasi tampak lebih tinggi "
        "daripada kemampuan model yang sebenarnya (kebocoran data)."
    )

    st.subheader("Sebaran atribut per tingkat risiko")
    feat = st.segmented_control("Atribut", FEATURES, default="BS", format_func=feature_label, required=True)
    src = st.radio("Data", ["Setelah duplikat dihapus", "Data mentah"], horizontal=True)
    d = (dedup if src == "Setelah duplikat dihapus" else raw).copy()
    d["kelas"] = d[TARGET].map(CLASS_LABEL_ID)
    box = (
        alt.Chart(d)
        .mark_boxplot(size=40, extent=1.5, median={"color": "#10161a" if is_dark() else "white"}, rule={"color": "#898781"},
                      ticks={"color": "#898781", "size": 20}, outliers={"color": "#898781"})
        .encode(
            x=alt.X("kelas:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{feat}:Q", title=feature_label(feat), scale=alt.Scale(zero=False),
                    axis=alt.Axis(labelExpr="replace(format(datum.value, '~g'), '.', ',')")),
            color=alt.Color(f"{TARGET}:N", scale=alt.Scale(domain=CLASS_ORDER, range=[pal["risk"][c] for c in CLASS_ORDER]),
                            legend=None),
        )
        .properties(height=320)
    )
    st.altair_chart(box, width="stretch")
    med = d.groupby("kelas")[feat].median().reindex(order)
    st.caption("Median per kelas: " + " · ".join(f"{k}: **{angka_ringkas(v)}**" for k, v in med.items()))

    st.subheader("Korelasi antaratribut (Spearman, data unik)")
    cd = dedup.copy()
    cd["Tingkat risiko"] = cd[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
    cols = FEATURES + ["Tingkat risiko"]
    corr = cd[cols].corr(method="spearman")
    names = {f: feature_label(f) for f in FEATURES} | {"Tingkat risiko": "Tingkat risiko (ordinal)"}
    long = corr.rename(index=names, columns=names).reset_index(names="a").melt("a", var_name="b", value_name="r")
    long["teks"] = long.r.map(lambda v: angka(v, 2))
    heat = alt.Chart(long).encode(
        x=alt.X("b:N", sort=list(names.values()), title=None, axis=alt.Axis(labelAngle=-35, labelLimit=220)),
        y=alt.Y("a:N", sort=list(names.values()), title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[alt.Tooltip("a:N", title="Atribut 1"), alt.Tooltip("b:N", title="Atribut 2"),
                 alt.Tooltip("teks:N", title="ρ")],
    )
    rect = heat.mark_rect().encode(
        color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=pal["div"], interpolate="lab"),
                        legend=alt.Legend(title="ρ", labelExpr="replace(format(datum.value, '.1f'), '.', ',')"))
    )
    if is_dark():
        txt_color = alt.value("#f0efec")
    else:
        txt_color = alt.when("abs(datum.r) > 0.6").then(alt.value("#ffffff")).otherwise(alt.value("#0b0b0b"))
    txt = heat.mark_text(fontSize=11).encode(text=alt.Text("teks:N"), color=txt_color)
    st.altair_chart((rect + txt).properties(height=380), width="stretch")


def tab_segmentasi():
    meta, pilih, profil, titik = (res[k] for k in ("segmen_meta", "segmen_k", "segmen", "segmen_titik"))
    st.subheader("Segmentasi pasien tanpa label (K-Means)")
    st.markdown(
        f"K-Means dijalankan pada {meta['n_kombinasi_unik']} kombinasi atribut unik yang sudah distandardisasi, **tanpa** melihat "
        f"label risiko. Dipilih **{meta['k']} segmen**, yaitu jumlah paling sedikit yang nilai silhouette-nya hanya terpaut "
        "paling banyak 0,01 dari nilai tertinggi. Label risiko baru dicocokkan setelah segmen terbentuk."
    )
    persen = {f"persen_{c.split()[0]}": f"{CLASS_LABEL_ID[c].split()[1]} (%)" for c in CLASS_ORDER}
    tampil = profil[["segmen", "jumlah_baris", *persen, *FEATURES]].rename(
        columns={"segmen": "Segmen", "jumlah_baris": "Baris"} | persen | NAMA_PENDEK)
    st.dataframe(tabel(tampil, 1, {n: angka_ringkas for n in NAMA_PENDEK.values()}), hide_index=True)
    st.caption("Tiga kolom persen adalah komposisi label risiko di tiap segmen. Nilai atribut adalah median, dengan satuan sesuai dataset. "
               "Segmen diurutkan dari proporsi Risiko Tinggi terkecil.")

    susun = profil.melt("segmen", list(persen), var_name="kolom", value_name="persen")
    susun["Segmen"] = "Segmen " + susun.segmen.astype(str)
    susun["Risiko"] = susun.kolom.map({f"persen_{c.split()[0]}": CLASS_LABEL_ID[c] for c in CLASS_ORDER})
    susun["urutan"] = susun.Risiko.map({r: i for i, r in enumerate(order)})
    susun["teks"] = susun.persen.map(lambda v: angka(v, 1) + "%")
    warna = alt.Scale(domain=order, range=[pal["risk"][c] for c in CLASS_ORDER])
    batang = (
        alt.Chart(susun)
        .mark_bar(size=24, stroke="white" if not is_dark() else "#10161a", strokeWidth=2)
        .encode(
            y=alt.Y("Segmen:N", title=None, axis=alt.Axis(labelOverlap=False)),
            x=alt.X("persen:Q", title="Persen anggota segmen", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Risiko:N", sort=order, scale=warna, legend=alt.Legend(title=None, orient="top", direction="vertical")),
            order="urutan:Q",
            tooltip=["Segmen", "Risiko", alt.Tooltip("teks:N", title="Persen")],
        )
        .properties(height=alt.Step(36))
    )
    st.altair_chart(batang, width="stretch")
    st.markdown(
        f"Nilai silhouette {angka(meta['silhouette'], 2)} menunjukkan batas antarsegmen **tidak tegas**, tetapi pembagiannya cukup "
        f"stabil (rata-rata ARI {angka(meta['stabilitas_ari'], 2)} pada 50 sampel bootstrap). Kesesuaiannya dengan label risiko kecil "
        f"(ARI {angka(meta['ari_terhadap_label'], 2)}), sehingga segmen dipakai untuk memahami kelompok pasien, bukan untuk "
        "menggantikan model klasifikasi."
    )
    with st.expander("Peta segmen"):
        titik = titik.assign(Segmen="Segmen " + titik.segmen.astype(str), Risiko=titik[TARGET].map(CLASS_LABEL_ID))
        v = [angka(100 * x, 1) for x in meta["varians_pca"]]
        batas_x, batas_y = ([float(titik[k].min()) - 0.3, float(titik[k].max()) + 0.3] for k in ("pc1", "pc2"))
        nama = sorted(titik.Segmen.unique())
        for awal in range(0, len(nama), 2):
            for kolom, n in zip(st.columns(2), nama[awal:awal + 2]):
                sebar = alt.Chart(titik[titik.Segmen == n]).mark_circle(size=55, opacity=0.8).encode(
                    x=alt.X("pc1:Q", title=f"Komponen utama 1 ({v[0]}%)", scale=alt.Scale(domain=batas_x, nice=False)),
                    y=alt.Y("pc2:Q", title=f"Komponen utama 2 ({v[1]}%)", scale=alt.Scale(domain=batas_y, nice=False)),
                    color=alt.Color("Risiko:N", sort=order, scale=warna, legend=alt.Legend(title=None, orient="top", direction="vertical")),
                    tooltip=["Segmen:N", alt.Tooltip("Risiko:N", title="Label risiko")],
                )
                kolom.markdown(f"**{n}**")
                kolom.altair_chart(sebar.properties(height=260), width="stretch")
        st.caption("Enam atribut diringkas menjadi dua sumbu dengan PCA. Persen pada sumbu adalah bagian variasi data yang terwakili.")
    with st.expander("Pemilihan jumlah segmen"):
        t = pilih.rename(columns={"k": "Jumlah segmen", "inertia": "Inertia", "silhouette": "Silhouette",
                                  "stabilitas_ari": "Stabilitas (ARI)", "segmen_terkecil": "Anggota segmen terkecil"})
        t["Dipilih"] = t.pop("dipilih").map({True: "Ya", False: ""})
        st.dataframe(tabel(t, 3, {"Inertia": lambda v: angka(v, 0)}), hide_index=True)


def tab_data():
    only_dup = st.toggle("Tampilkan hanya baris yang memiliki duplikat")
    view = raw[raw.duplicated(keep=False)] if only_dup else raw
    tampil = view.rename(columns={f: feature_label(f) for f in FEATURES} | {TARGET: "Tingkat risiko"})
    st.dataframe(
        tabel(tampil, format_kolom={c: angka_ringkas for c in tampil.select_dtypes("float").columns}),
        hide_index=False,
        height=320,
    )
    st.caption(f"{angka(len(view), 0)} baris ditampilkan. Indeks = nomor baris pada file CSV asli (mulai dari 0).")


for tab, isi in zip(
    st.tabs([":material/bar_chart: Eksplorasi", ":material/fact_check: Mutu data", ":material/groups: Segmentasi", ":material/table: Data mentah"]),
    [tab_eksplorasi, tab_mutu, tab_segmentasi, tab_data],
):
    with tab:
        isi()

st.caption("Sumber: Ahmed, M. (2020). *Maternal Health Risk* [Dataset]. UCI Machine Learning Repository. "
           "[doi.org/10.24432/C5DP5D](https://doi.org/10.24432/C5DP5D). Lisensi CC BY 4.0.")
