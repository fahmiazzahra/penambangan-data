"""Memuat model final, memeriksa input, dan memprediksi. Dipakai bersama oleh aplikasi Streamlit
dan API supaya keduanya selalu memberi hasil yang sama."""
from __future__ import annotations

import json
import math

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import CLASS_ORDER, FEATURE_INFO, FEATURES, MODELS_DIR, PLAUSIBLE_RANGE, TARGET
from .data import build_scenarios
from .models import build_extra_models, build_models

MODEL_CODES = ["NB-G", "NB-K", "DT", "KNN", "RF", "LR"]


def baca_metadata() -> dict:
    path = MODELS_DIR / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _params_from_meta(params: dict) -> dict:
    lookup = {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}
    return {k: lookup.get(v, v) if isinstance(v, str) else v for k, v in params.items()}


def muat_model() -> dict:
    """Memuat model .joblib. Jika gagal (mis. beda versi scikit-learn di server),
    model dilatih ulang dari data dengan hyperparameter yang tersimpan di metadata."""
    meta = baca_metadata()
    train = build_scenarios()["B"]["data"]
    X = train[FEATURES].to_numpy(dtype=float)
    y = train[TARGET].to_numpy()
    specs = build_models() | build_extra_models()
    models = {}
    for code in MODEL_CODES:
        try:
            models[code] = joblib.load(MODELS_DIR / f"{code}.joblib")
        except Exception:
            params = meta.get("model", {}).get(code, {}).get("parameter_terbaik", {})
            pipe = specs[code]["pipeline"].set_params(**_params_from_meta(params))
            models[code] = pipe.fit(X, y)
    return models


def predict_one(model, x: np.ndarray) -> tuple[str, dict]:
    proba = model.predict_proba(x.reshape(1, -1))[0]
    probs = {c: float(p) for c, p in zip(model.classes_, proba)}
    return model.predict(x.reshape(1, -1))[0], {c: probs[c] for c in CLASS_ORDER}


def _teks(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def label_atribut(f: str) -> str:
    return f"{FEATURE_INFO[f]['nama']} ({FEATURE_INFO[f]['satuan']})"


def periksa_input(nilai: dict) -> list[str]:
    """Alasan sebuah data ditolak. Nilai di luar rentang wajar tidak boleh lolos diam-diam, karena
    pipeline akan menggantinya dengan median (mis. suhu yang ditulis dalam °C)."""
    masalah = []
    for f in FEATURES:
        v = nilai.get(f)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not math.isfinite(v):
            masalah.append(f"{label_atribut(f)} kosong atau bukan angka")
        elif not PLAUSIBLE_RANGE[f][0] <= v <= PLAUSIBLE_RANGE[f][1]:
            lo, hi = PLAUSIBLE_RANGE[f]
            masalah.append(f"{label_atribut(f)} = {_teks(v)} di luar rentang wajar ({_teks(lo)}–{_teks(hi)})")
    if not masalah and nilai["SystolicBP"] <= nilai["DiastolicBP"]:
        masalah.append("Tekanan sistolik harus lebih besar daripada diastolik")
    return masalah


def di_luar_data_latih(x: np.ndarray, rentang: dict) -> list[str]:
    """Atribut yang nilainya di luar rentang data latih (prediksi kurang dapat diandalkan)."""
    msgs = []
    for f, v in zip(FEATURES, x):
        lo, hi = rentang[f]["min"], rentang[f]["max"]
        if f == "HeartRate":
            lo = max(lo, PLAUSIBLE_RANGE[f][0])
        if not lo <= v <= hi:
            msgs.append(f"{label_atribut(f)} = {_teks(v)} di luar rentang data latih ({_teks(lo)}–{_teks(hi)})")
    return msgs
