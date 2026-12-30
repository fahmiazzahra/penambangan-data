"""Fungsi bersama untuk semua halaman aplikasi: memuat model, data, hasil eksperimen,
palet warna, dan penjelasan prediksi."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_LABEL_ID,
    CLASS_ORDER,
    FEATURE_INFO,
    FEATURES,
    RESULTS_DIR,
    TARGET,
)
from src.data import build_scenarios, load_raw  # noqa: E402
from src.layanan import MODEL_CODES, baca_metadata, di_luar_data_latih, muat_model, predict_one  # noqa: E402, F401
from src.penjelasan import shapley_eksak  # noqa: E402

MODEL_LABEL = {
    "BASELINE": "Baseline (kelas mayoritas)",
    "NB-G": "Naive Bayes (Gaussian)",
    "NB-K": "Naive Bayes (Kategorikal)",
    "DT": "Decision Tree",
    "KNN": "K-Nearest Neighbor",
    "RF": "Random Forest",
    "LR": "Logistic Regression",
}
NAMA_PENDEK = {  # untuk grafik dan tabel yang sempit
    "Age": "Usia",
    "SystolicBP": "Sistolik",
    "DiastolicBP": "Diastolik",
    "BS": "Gula darah",
    "BodyTemp": "Suhu (°F)",
    "HeartRate": "Denyut jantung",
}
SCENARIO_LABEL = {
    "A": "A · Data mentah",
    "B": "B · Tanpa duplikat (usulan)",
    "C": "C · B tanpa label konflik",
}
RISK_STATUS = {
    "low risk": {"warna": "green", "ikon": ":material/check_circle:"},
    "mid risk": {"warna": "orange", "ikon": ":material/warning:"},
    "high risk": {"warna": "red", "ikon": ":material/error:"},
}


# ----------------------------------------------------------------------------- tema & warna
def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def palette() -> dict:
    """Palet tervalidasi (lolos uji buta warna) untuk mode terang dan gelap."""
    if is_dark():
        return {
            "risk": {"low risk": "#184f95", "mid risk": "#3987e5", "high risk": "#9ec5f4"},
            "scenario": {"A": "#3987e5", "B": "#d95926", "C": "#199e70"},
            "seq": ["#1a1a19", "#104281", "#256abf", "#5598e7", "#9ec5f4"],
            "div": ["#3987e5", "#383835", "#e66767"],
        }
    return {
        "risk": {"low risk": "#86b6ef", "mid risk": "#2a78d6", "high risk": "#104281"},
        "scenario": {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"},
        "seq": ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#104281"],
        "div": ["#256abf", "#f0efec", "#c23a3a"],
    }


def feature_label(f: str) -> str:
    return f"{FEATURE_INFO[f]['nama']} ({FEATURE_INFO[f]['satuan']})"


# ----------------------------------------------------------------------------- format angka
def angka(x, d: int = 3, tanda: bool = False) -> str:
    """Format angka Indonesia: koma desimal, titik ribuan, dan tanda minus yang benar."""
    s = f"{x:+,.{d}f}" if tanda else f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


def angka_ringkas(x) -> str:
    """Seperti angka(), tetapi tanpa nol yang tidak perlu (7,5 dan 98)."""
    return f"{x:g}".replace(".", ",").replace("-", "−")


def nilai_p(p) -> str:
    return "< 0,001" if p < 0.001 else angka(p, 3)


def tabel(df: pd.DataFrame, presisi: int = 3, format_kolom: dict | None = None):
    """Tabel untuk st.dataframe dengan koma desimal. Nilai aslinya tetap angka, sehingga kolom
    masih bisa diurutkan dengan benar."""
    fmt = {c: (lambda v: angka(v, presisi)) for c in df.select_dtypes("float").columns}
    return df.style.format(fmt | (format_kolom or {}), na_rep="–")


# ----------------------------------------------------------------------------- data & model
@st.cache_data
def load_raw_df() -> pd.DataFrame:
    return load_raw()


@st.cache_data
def load_training_df() -> pd.DataFrame:
    """Data skenario B (unik) dengan urutan baris yang sama seperti saat model final dilatih."""
    return build_scenarios()["B"]["data"]


@st.cache_data
def load_metadata() -> dict:
    return baca_metadata()


@st.cache_resource
def load_models() -> dict:
    return muat_model()


@st.cache_data
def load_results() -> dict:
    def csv(name):
        p = RESULTS_DIR / name
        return pd.read_csv(p) if p.exists() else None

    def js(name):
        p = RESULTS_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def gabung(utama, tambahan):
        bagian = [d for d in (csv(utama), csv(tambahan)) if d is not None]
        return pd.concat(bagian, ignore_index=True) if bagian else None

    return {
        "ringkasan": gabung("ringkasan.csv", "ringkasan_tambahan.csv"),
        "per_fold": gabung("skor_per_fold.csv", "skor_per_fold_tambahan.csv"),
        "uji": csv("uji_statistik_enam_model.csv"),
        "profil": js("data_profile.json"),
        "meta": js("meta_eksperimen.json"),
        "interval": csv("interval_kepercayaan.csv"),
        "kurva": csv("kurva_roc_pr.csv"),
        "ambang": csv("ambang_kapasitas.csv"),
        "kelompok": csv("audit_kelompok_usia.csv"),
        "kepentingan": csv("kepentingan_atribut.csv"),
        "lokal": js("penjelasan_lokal.json"),
        "pemisahan": csv("bukti_pemisahan_data.csv"),
        "meta_uas": js("meta_analisis_uas.json"),
        "segmen_k": csv("segmentasi_pilih_k.csv"),
        "segmen": csv("segmentasi_profil.csv"),
        "segmen_titik": csv("segmentasi_titik.csv"),
        "segmen_meta": js("segmentasi_meta.json"),
        "psi_contoh": csv("psi_simulasi.csv"),
        "psi_sampel": csv("psi_ukuran_sampel.csv"),
    }


# ----------------------------------------------------------------------------- prediksi
def out_of_range(x: np.ndarray) -> list[str]:
    return di_luar_data_latih(x, load_metadata()["dataset"]["rentang_atribut"])


@st.cache_data(max_entries=500)
def kontribusi_atribut(kode: str, x: tuple) -> tuple[float, list[float]]:
    """Kontribusi (nilai Shapley) tiap atribut terhadap P(Risiko Tinggi) pada model final."""
    latar = load_training_df()[FEATURES].to_numpy(dtype=float)
    dasar, kontribusi = shapley_eksak(load_models()[kode], np.array(x), latar, "high risk")
    return dasar, kontribusi.tolist()


def grafik_kontribusi(nilai: dict, kontribusi: dict):
    """Diagram batang kontribusi (poin persen): ke kanan menaikkan, ke kiri menurunkan peluang Risiko Tinggi."""
    pal = palette()
    df = pd.DataFrame({"atribut": [f"{NAMA_PENDEK[f]}: {angka_ringkas(round(nilai[f], 1))}" for f in FEATURES],
                       "lengkap": [feature_label(f) for f in FEATURES],
                       "poin": [100 * kontribusi[f] for f in FEATURES]})
    df["arah"] = np.where(df.poin >= 0, "Menaikkan", "Menurunkan")
    df["teks"] = df.poin.map(lambda v: angka(v, 1, True))
    urutan = df.reindex(df.poin.abs().sort_values(ascending=False).index).atribut.tolist()
    batas = max(5.0, 1.35 * df.poin.abs().max())
    dasar = alt.Chart(df).encode(
        y=alt.Y("atribut:N", sort=urutan, title=None, axis=alt.Axis(labelLimit=180, labelOverlap=False)),
        x=alt.X("poin:Q", title="Poin persen", scale=alt.Scale(domain=[-batas, batas]),
                axis=alt.Axis(tickCount=7, labelExpr="replace(format(datum.value, 'd'), '-', '−')")),
        tooltip=[alt.Tooltip("lengkap:N", title="Atribut"), alt.Tooltip("teks:N", title="Poin persen")],
    )
    batang = dasar.mark_bar(size=18).encode(
        color=alt.Color("arah:N", scale=alt.Scale(domain=["Menaikkan", "Menurunkan"], range=[pal["div"][2], pal["div"][0]]),
                        legend=alt.Legend(title=None, orient="top")))
    warna = "#f0efec" if is_dark() else "#0b0b0b"
    teks = alt.layer(
        dasar.transform_filter("datum.poin >= 0").mark_text(align="left", dx=4, color=warna).encode(text="teks:N"),
        dasar.transform_filter("datum.poin < 0").mark_text(align="right", dx=-4, color=warna).encode(text="teks:N"),
    )
    return (batang + teks).properties(height=alt.Step(28))


def explain_tree(model, x: np.ndarray) -> list[str]:
    pre, tree = model[:-1], model.named_steps["clf"]
    xt = pre.transform(x.reshape(1, -1))
    node_ids = tree.decision_path(xt).indices
    t = tree.tree_
    steps = []
    for node in node_ids:
        if t.children_left[node] == t.children_right[node]:  # daun
            continue
        f = t.feature[node]
        thr = t.threshold[node]
        val = xt[0, f]
        sign = "≤" if val <= thr else ">"
        steps.append(f"{feature_label(FEATURES[f])} = **{angka_ringkas(val)}** {sign} {angka(thr, 2)}")
    return steps


def explain_gaussian_nb(model, x: np.ndarray) -> pd.DataFrame:
    """Log-likelihood tiap atribut untuk tiap kelas: log P(x_i | kelas)."""
    pre, nb = model[:-1], model.named_steps["clf"]
    xt = pre.transform(x.reshape(1, -1))[0]
    ll = -0.5 * np.log(2 * np.pi * nb.var_) - (xt - nb.theta_) ** 2 / (2 * nb.var_)
    return _nb_table(ll, nb.classes_, x)


def explain_categorical_nb(model, x: np.ndarray) -> pd.DataFrame:
    pre, nb = model[:-1], model.named_steps["clf"]
    xt = pre.transform(x.reshape(1, -1))[0].astype(int)
    ll = np.array([[nb.feature_log_prob_[i][k, xt[i]] for i in range(len(FEATURES))]
                   for k in range(len(nb.classes_))])
    return _nb_table(ll, nb.classes_, x)


def _nb_table(ll: np.ndarray, classes, x) -> pd.DataFrame:
    df = pd.DataFrame(ll.T, columns=[CLASS_LABEL_ID[c] for c in classes])
    df = df[[CLASS_LABEL_ID[c] for c in CLASS_ORDER]]
    df.insert(0, "Nilai", x)
    df.insert(0, "Atribut", [feature_label(f) for f in FEATURES])
    df["Paling mendukung"] = df[[CLASS_LABEL_ID[c] for c in CLASS_ORDER]].idxmax(axis=1)
    return df


def explain_knn(model, x: np.ndarray) -> pd.DataFrame:
    pre, knn = model[:-1], model.named_steps["clf"]
    xt = pre.transform(x.reshape(1, -1))
    dist, idx = knn.kneighbors(xt)
    train = load_training_df().reset_index(drop=True)
    nb = train.iloc[idx[0]].copy()
    nb[TARGET] = nb[TARGET].map(CLASS_LABEL_ID)
    nb.insert(0, "Jarak", dist[0].round(3))
    return nb.rename(columns={f: feature_label(f) for f in FEATURES} | {TARGET: "Tingkat risiko"})
