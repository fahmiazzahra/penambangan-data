"""Segmentasi tak terawasi dengan K-Means pada kombinasi atribut unik.

Label risiko tidak dipakai saat membentuk segmen. Label baru dibandingkan dengan segmen setelah
segmentasi selesai, untuk melihat apakah kelompok alami data sejalan dengan tingkat risiko.

Jalankan dari folder proyek:  python -m src.segmentasi
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASS_ORDER, FEATURES, RANDOM_STATE, RESULTS_DIR, TARGET
from .data import build_scenarios
from .models import PlausibilityImputer

K_DICOBA = range(2, 9)
TOLERANSI_SILHOUETTE = 0.01
N_BOOTSTRAP = 50


def stabilitas(Z: np.ndarray, k: int, label: np.ndarray, rng: np.random.Generator) -> float:
    """Rata-rata adjusted Rand index antara segmen asli dan segmen dari sampel bootstrap."""
    skor = []
    for b in range(N_BOOTSTRAP):
        idx = rng.choice(len(Z), len(Z), replace=True)
        ulang = KMeans(k, n_init=10, random_state=b).fit(Z[idx])
        skor.append(adjusted_rand_score(label, ulang.predict(Z)))
    return float(np.mean(skor))


def main():
    data = build_scenarios()["B"]["data"]
    unik = data[FEATURES].drop_duplicates().reset_index(drop=True)
    pra = make_pipeline(PlausibilityImputer(), StandardScaler())
    Z = pra.fit_transform(unik.to_numpy(dtype=float))

    rng = np.random.default_rng(RANDOM_STATE)
    model, baris = {}, []
    for k in K_DICOBA:
        km = KMeans(k, n_init=50, random_state=RANDOM_STATE).fit(Z)
        model[k] = km
        baris.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_),
                      "stabilitas_ari": stabilitas(Z, k, km.labels_, rng),
                      "segmen_terkecil": int(np.bincount(km.labels_).min())})
    pilih_k = pd.DataFrame(baris)
    # k terkecil yang silhouette-nya hanya terpaut <= 0,01 dari nilai tertinggi: segmen yang lebih
    # sedikit lebih mudah dipakai bila mutunya setara.
    k = int(pilih_k.k[pilih_k.silhouette >= pilih_k.silhouette.max() - TOLERANSI_SILHOUETTE].min())
    pilih_k["dipilih"] = pilih_k.k == k

    # Segmen diurutkan dari proporsi Risiko Tinggi terkecil agar nomornya mudah dibaca.
    bersih = pra[0].transform(data[FEATURES].to_numpy(dtype=float))
    asal = model[k].predict(pra[1].transform(bersih))
    tinggi = data[TARGET].eq("high risk")
    urutan = tinggi.groupby(asal).mean().sort_values().index.tolist()
    data = data.assign(segmen=pd.Series(asal).map({c: i + 1 for i, c in enumerate(urutan)}).to_numpy())

    profil = pd.DataFrame(bersih, columns=FEATURES).groupby(data.segmen).median()
    profil.insert(0, "jumlah_baris", data.segmen.value_counts().sort_index())
    for c in CLASS_ORDER:
        profil[f"persen_{c.split()[0]}"] = 100 * data[TARGET].eq(c).groupby(data.segmen).mean()

    pca = PCA(2, random_state=RANDOM_STATE).fit(Z)
    titik = pd.DataFrame(pca.transform(pra[1].transform(bersih)), columns=["pc1", "pc2"])
    titik["segmen"], titik[TARGET] = data.segmen.to_numpy(), data[TARGET].to_numpy()

    pilih_k.to_csv(RESULTS_DIR / "segmentasi_pilih_k.csv", index=False)
    profil.reset_index().to_csv(RESULTS_DIR / "segmentasi_profil.csv", index=False)
    titik.round(4).to_csv(RESULTS_DIR / "segmentasi_titik.csv", index=False)
    meta = {
        "n_kombinasi_unik": len(unik),
        "k": k,
        "silhouette": float(pilih_k.silhouette[pilih_k.k == k].iloc[0]),
        "stabilitas_ari": float(pilih_k.stabilitas_ari[pilih_k.k == k].iloc[0]),
        "ari_terhadap_label": float(adjusted_rand_score(data[TARGET], data.segmen)),
        "varians_pca": [float(v) for v in pca.explained_variance_ratio_],
    }
    (RESULTS_DIR / "segmentasi_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pilih_k.round(3).to_string(index=False))
    print(profil.round(1).to_string())
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
