"""Pemantauan pergeseran data dengan Population Stability Index (PSI).

PSI membandingkan sebaran data baru dengan sebaran data latih:
    PSI = jumlah dari (proporsi baru - proporsi latih) * ln(proporsi baru / proporsi latih)
Batas yang umum dipakai: < 0,10 stabil; 0,10-0,25 perlu diperhatikan; > 0,25 bergeser.

Jalankan simulasinya dari folder proyek:  python -m src.psi
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .config import FEATURES, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from .data import build_scenarios

N_BIN = 5
BATAS_WASPADA, BATAS_BERGESER = 0.10, 0.25
MIN_BARIS = 100
SKOR_MODEL = "Skor risiko tinggi"


def _proporsi(nilai: np.ndarray, tepi: np.ndarray) -> np.ndarray:
    # Ditambah 0,5 per bin agar bin kosong tidak menghasilkan ln(0).
    n = np.bincount(np.searchsorted(tepi, nilai, side="left"), minlength=len(tepi) + 1) + 0.5
    return n / n.sum()


def hitung_psi(latih: np.ndarray, baru: np.ndarray) -> float:
    """Batas bin memakai kuantil data latih; kuantil kembar digabung karena nilainya diskret."""
    latih, baru = np.asarray(latih, dtype=float), np.asarray(baru, dtype=float)
    tepi = np.unique(np.quantile(latih, np.arange(1, N_BIN) / N_BIN, method="inverted_cdf"))
    p, q = _proporsi(latih, tepi), _proporsi(baru, tepi)
    return float(np.sum((q - p) * np.log(q / p)))


def status_psi(psi: float) -> str:
    if psi < BATAS_WASPADA:
        return "Stabil"
    return "Perlu diperhatikan" if psi <= BATAS_BERGESER else "Bergeser"


def laporan_psi(latih: pd.DataFrame, baru: pd.DataFrame, model=None) -> pd.DataFrame:
    """PSI tiap atribut, ditambah PSI skor model bila model diberikan."""
    baris = [{"variabel": f, "psi": hitung_psi(latih[f], baru[f])} for f in FEATURES]
    if model is not None:
        k = list(model.classes_).index("high risk")
        skor = [model.predict_proba(d[FEATURES].to_numpy(dtype=float))[:, k] for d in (latih, baru)]
        baris.append({"variabel": SKOR_MODEL, "psi": hitung_psi(*skor)})
    out = pd.DataFrame(baris)
    out["status"] = out.psi.map(status_psi)
    return out


def main():
    """Contoh: data yang sama sebarannya, lalu dua contoh data yang sengaja digeser."""
    latih = build_scenarios()["B"]["data"][FEATURES]
    kode = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))["model_rekomendasi"]
    model = joblib.load(MODELS_DIR / f"{kode}.joblib")
    rng = np.random.default_rng(RANDOM_STATE)
    sampel = lambda d: d.iloc[rng.choice(len(d), 200)].reset_index(drop=True)  # noqa: E731

    gula = sampel(latih)
    gula["BS"] = gula.BS + 1.5
    contoh = {
        "Sampel acak dari data latih": sampel(latih),
        "Hanya ibu usia 35 tahun ke atas": sampel(latih[latih.Age >= 35]),
        "Alat ukur gula darah terbaca 1,5 mmol/L lebih tinggi": gula,
    }
    out = pd.concat([laporan_psi(latih, d, model).assign(contoh=n) for n, d in contoh.items()], ignore_index=True)
    out.to_csv(RESULTS_DIR / "psi_simulasi.csv", index=False)

    # Seberapa sering data yang tidak bergeser tetap melewati batas, untuk beberapa ukuran sampel.
    derau = []
    for n in (30, 50, 100, 200, 400):
        nilai = np.array([[hitung_psi(latih[f], latih[f].iloc[rng.choice(len(latih), n)]) for f in FEATURES]
                          for _ in range(500)])
        derau.append({"n": n, "psi_rata2": nilai.mean(), "psi_persentil_95": np.quantile(nilai, 0.95),
                      "persen_melewati_0.10": 100 * (nilai >= BATAS_WASPADA).mean(),
                      "persen_melewati_0.25": 100 * (nilai > BATAS_BERGESER).mean()})
    derau = pd.DataFrame(derau)
    derau.to_csv(RESULTS_DIR / "psi_ukuran_sampel.csv", index=False)
    print(out.pivot(index="variabel", columns="contoh", values="psi").round(3).to_string())
    print(derau.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
