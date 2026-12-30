"""Analisis lanjutan untuk UAS pada Skenario B: kurva, ambang berdasarkan kapasitas, interval
kepercayaan, perbandingan alarm keliru, penjelasan global dan lokal, serta bukti pemisahan data uji.

Model tiap fold dibangun ulang dengan hyperparameter yang sudah dipilih nested CV, sehingga setiap
baris hanya pernah diprediksi oleh model yang tidak dilatih dengan baris itu.

Jalankan dari folder proyek (setelah src.model_tambahan dan src.train_final):
    python -m src.analisis_uas
"""
from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import CLASS_ORDER, FEATURES, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from .data import build_scenarios
from .experiment import N_INNER_FOLDS, N_OUTER_FOLDS
from .model_tambahan import SEMUA_MODEL, skor_gabungan
from .models import build_extra_models, build_models
from .penjelasan import shapley_eksak

TINGGI = "high risk"
KAPASITAS = list(range(10, 65, 5))  # ibu yang sanggup ditindaklanjuti dari setiap 100 yang diperiksa
KAPASITAS_ACUAN = 30
BATAS_USIA = 35
N_PERMUTASI = 10
N_BOOTSTRAP = 2000


def pasang_parameter(pipeline, teks_json: str):
    skala = {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}
    params = json.loads(teks_json)
    return clone(pipeline).set_params(**{k: skala.get(v, v) if isinstance(v, str) else v for k, v in params.items()})


def ambang_kapasitas(p: np.ndarray, kapasitas: float) -> float:
    """Ambang terkecil yang membuat proporsi P(tinggi) >= ambang tidak melebihi kapasitas."""
    nilai, n = np.unique(p, return_counts=True)
    ditandai = np.cumsum(n[::-1])[::-1] / len(p)
    cukup = nilai[ditandai <= kapasitas]
    return float(cukup.min()) if len(cukup) else float("inf")


def ambang_model_final(pipeline, X, y, groups) -> dict[int, float]:
    """Ambang untuk model final yang dipakai aplikasi. Caranya sama seperti di setiap fold: dipilih dari
    prediksi out-of-fold, tetapi di sini pada seluruh 452 baris unik."""
    cv = StratifiedGroupKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    p = cross_val_predict(pipeline, X, y, groups=groups, cv=cv, method="predict_proba")
    p_tinggi = p[:, sorted(CLASS_ORDER).index(TINGGI)]
    return {kap: ambang_kapasitas(p_tinggi, kap / 100) for kap in KAPASITAS}


def interval(nilai: np.ndarray, n_latih: float, n_uji: float) -> dict:
    """Rata-rata, simpangan baku, dan interval kepercayaan 95% dengan varians terkoreksi Nadeau-Bengio."""
    nilai = nilai[~np.isnan(nilai)]
    n = len(nilai)
    lebar = stats.t.ppf(0.975, n - 1) * np.sqrt((1 / n + n_uji / n_latih) * nilai.var(ddof=1))
    return {"rata2": nilai.mean(), "sd": nilai.std(ddof=1),
            "bawah": max(0.0, nilai.mean() - lebar), "atas": min(1.0, nilai.mean() + lebar)}


def satu_fold(rep, fold, kode, pipeline, params, cm_lama, X, y, groups, tr, te):
    warnings.filterwarnings("ignore")
    est = pasang_parameter(pipeline, params).fit(X[tr], y[tr])
    k = list(est.classes_).index(TINGGI)
    proba, pred = est.predict_proba(X[te]), est.predict(X[te])
    p, tinggi = proba[:, k], y[te] == TINGGI

    # Ambang dipilih dari prediksi out-of-fold di dalam data latih, bukan dari data uji.
    dalam = StratifiedGroupKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE + 1000 * rep + fold)
    p_dalam = cross_val_predict(pasang_parameter(pipeline, params), X[tr], y[tr], groups=groups[tr], cv=dalam,
                                method="predict_proba")[:, k]
    ambang, tanda_acuan = [], None
    for kap in [None] + KAPASITAS:
        a = np.nan if kap is None else ambang_kapasitas(p_dalam, kap / 100)
        tanda = pred == TINGGI if kap is None else p >= a
        if kap == KAPASITAS_ACUAN:
            tanda_acuan = tanda
        tp, fp, fn = (tanda & tinggi).sum(), (tanda & ~tinggi).sum(), (~tanda & tinggi).sum()
        ambang.append({"model": kode, "repeat": rep, "fold": fold, "kapasitas": kap or 0, "ambang": a,
                       "ditandai": tanda.mean(), "recall": tp / tinggi.sum(),
                       "presisi": tp / tanda.sum() if tanda.any() else np.nan,
                       "alarm_keliru": fp / (~tinggi).sum(), "fn": fn / len(te), "fp": fp / len(te)})

    rng = np.random.default_rng(RANDOM_STATE + 1000 * rep + fold)
    dasar, penting = f1_score(y[te], pred, average="macro", zero_division=0), []
    for j, f in enumerate(FEATURES):
        turun = []
        for _ in range(N_PERMUTASI):
            Xp = X[te].copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            turun.append(dasar - f1_score(y[te], est.predict(Xp), average="macro", zero_division=0))
        penting.append({"model": kode, "repeat": rep, "fold": fold, "atribut": f, "penurunan_f1": np.mean(turun)})

    oof = pd.DataFrame({"repeat": rep, "fold": fold, "model": kode, "baris": te, "aktual": y[te], "prediksi": pred,
                        **{f"p_{c.split()[0]}": proba[:, list(est.classes_).index(c)] for c in CLASS_ORDER},
                        "ditandai_acuan": tanda_acuan})
    return {"oof": oof, "ambang": ambang, "penting": penting,
            "cm_sama": confusion_matrix(y[te], pred, labels=CLASS_ORDER).tolist() == json.loads(cm_lama),
            "auc": {"model": kode, "auc": roc_auc_score(tinggi, p), "ap": average_precision_score(tinggi, p)}}


# ----------------------------------------------------------------------------- ringkasan
def ringkas_kurva(oof: pd.DataFrame) -> pd.DataFrame:
    """Kurva ROC dan precision-recall Risiko Tinggi, dirata-ratakan dari 10 pengulangan."""
    grid, baris = np.linspace(0, 1, 101), []
    for m, g in oof.groupby("model"):
        roc, pr = [], []
        for _, r in g.groupby("repeat"):
            y = r.aktual == TINGGI
            fpr, tpr, _ = roc_curve(y, r.p_high)
            roc.append(np.r_[0.0, np.interp(grid[1:], fpr, tpr)])
            pre, rec, _ = precision_recall_curve(y, r.p_high)
            pr.append([pre[rec >= x].max() for x in grid])
        for jenis, k in (("ROC", roc), ("PR", pr)):
            baris.append(pd.DataFrame({"model": m, "kurva": jenis, "x": grid, "y": np.mean(k, axis=0)}))
    return pd.concat(baris, ignore_index=True)


def audit_kelompok(oof: pd.DataFrame, usia: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Alarm keliru dan recall per kelompok usia, dengan interval bootstrap 95%. Unit yang diambil
    ulang adalah kombinasi atribut, sehingga baris yang atributnya identik selalu ikut bersama."""
    rng = np.random.default_rng(RANDOM_STATE)
    n_grup = groups.max() + 1
    bobot = rng.multinomial(n_grup, np.full(n_grup, 1 / n_grup), size=N_BOOTSTRAP)[:, groups]
    tua, baris = usia >= BATAS_USIA, []
    for m, g in oof.groupby("model"):
        aktual = g[g.repeat == 0].sort_values("baris").aktual.to_numpy() == TINGGI
        for aturan, kolom in (("Kelas paling mungkin", g.prediksi == TINGGI), ("Ambang kapasitas", g.ditandai_acuan)):
            tanda = kolom.astype(float).groupby(g.baris).mean().sort_index().to_numpy()
            for ukuran, syarat in (("alarm_keliru", ~aktual), ("recall", aktual)):
                nilai, ulang = {}, {}
                for nama, kel in (("di_bawah_35", ~tua), ("35_ke_atas", tua)):
                    s = syarat & kel
                    nilai[nama], ulang[nama] = tanda[s].mean(), bobot[:, s] @ tanda[s] / bobot[:, s].sum(axis=1)
                    baris.append({"model": m, "aturan": aturan, "ukuran": ukuran, "kelompok": nama, "n": int(s.sum()),
                                  "nilai": nilai[nama], "bawah": np.quantile(ulang[nama], 0.025),
                                  "atas": np.quantile(ulang[nama], 0.975)})
                d = ulang["35_ke_atas"] - ulang["di_bawah_35"]
                baris.append({"model": m, "aturan": aturan, "ukuran": ukuran, "kelompok": "selisih", "n": int(syarat.sum()),
                              "nilai": nilai["35_ke_atas"] - nilai["di_bawah_35"],
                              "bawah": np.quantile(d, 0.025), "atas": np.quantile(d, 0.975)})
    return pd.DataFrame(baris)


def tiga_kasus(oof: pd.DataFrame, kode: str, pipeline, params: dict, X, y, lipatan) -> list[dict]:
    """Tiga pasien dari pengulangan pertama: terdeteksi benar, alarm keliru, dan risiko tinggi yang
    terlewat. Masing-masing diambil yang paling yakin supaya pemilihannya tidak pilih-pilih."""
    g = oof[(oof.model == kode) & (oof.repeat == 0)]
    pilihan = [
        ("Risiko tinggi yang terdeteksi", g[(g.aktual == TINGGI) & (g.prediksi == TINGGI)], False),
        ("Alarm keliru", g[(g.aktual == "low risk") & (g.prediksi == TINGGI)], False),
        ("Risiko tinggi yang terlewat", g[(g.aktual == TINGGI) & (g.prediksi == "low risk")], True),
    ]
    kasus = []
    for judul, calon, naik in pilihan:
        r = calon.sort_values(["p_high", "baris"], ascending=[naik, True]).iloc[0]
        tr = lipatan[r.fold][0]
        est = pasang_parameter(pipeline, params[r.fold]).fit(X[tr], y[tr])
        dasar, kontribusi = shapley_eksak(est, X[r.baris], X[tr], TINGGI)
        sama = (X == X[r.baris]).all(axis=1)
        kasus.append({"judul": judul, "baris": int(r.baris), "aktual": r.aktual, "prediksi": r.prediksi,
                      "atribut": dict(zip(FEATURES, X[r.baris].tolist())), "p_tinggi": float(r.p_high),
                      "rata2_latar": dasar, "kontribusi": dict(zip(FEATURES, kontribusi.tolist())),
                      "label_lain": sorted(set(y[sama]) - {r.aktual})})
    return kasus


def bukti_pemisahan(X, y, groups, lipatan: dict, pipeline, grid) -> pd.DataFrame:
    """Pemeriksaan tiap fold: (1) tidak ada baris atau kombinasi atribut yang sama di latih dan uji;
    (2) untuk pengulangan pertama, seluruh nilai dan label data uji diganti angka acak lalu tuning
    dan pelatihan diulang. Model yang dihasilkan harus tetap sama."""
    rng = np.random.default_rng(RANDOM_STATE)
    baris = []
    for (rep, fold), (tr, te) in lipatan.items():
        latih = {tuple(v) for v in X[tr]}
        r = {"repeat": rep, "fold": fold, "n_latih": len(tr), "n_uji": len(te),
             "baris_sama": len(set(tr) & set(te)), "kombinasi_sama": sum(tuple(v) in latih for v in X[te]),
             "sidik_data_uji": hashlib.sha256(np.sort(te).astype("int64").tobytes()).hexdigest()[:12]}
        if rep == 0:
            hasil = []
            for acak in (False, True):
                X2, y2 = X.copy(), y.copy()
                if acak:
                    X2[te] = rng.uniform(X.min(axis=0), X.max(axis=0), size=X[te].shape)
                    y2[te] = rng.choice(CLASS_ORDER, len(te))
                dalam = StratifiedGroupKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE + fold)
                gs = GridSearchCV(clone(pipeline), grid, cv=dalam, scoring="f1_macro", n_jobs=-1)
                gs.fit(X2[tr], y2[tr], groups=groups[tr])
                hasil.append((str(gs.best_params_), gs.predict_proba(X)))
            r["model_tetap_sama"] = hasil[0][0] == hasil[1][0] and np.array_equal(hasil[0][1], hasil[1][1])
        baris.append(r)
    return pd.DataFrame(baris)


def main():
    sd = build_scenarios()["B"]
    X, y = sd["data"][FEATURES].to_numpy(dtype=float), sd["data"][TARGET].to_numpy()
    groups = sd["groups"].to_numpy()
    spesifikasi = build_models() | build_extra_models()
    skor = skor_gabungan()
    skor = skor[(skor.skenario == "B") & (skor.konfigurasi == "tuned")].set_index(["model", "repeat", "fold"])
    lipatan = {
        (rep, fold): idx
        for rep in range(skor.index.get_level_values("repeat").max() + 1)
        for fold, idx in enumerate(
            StratifiedGroupKFold(N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE + rep).split(X, y, groups))
    }
    hasil = Parallel(n_jobs=-2)(
        delayed(satu_fold)(rep, fold, m, spesifikasi[m]["pipeline"], skor.loc[(m, rep, fold), "best_params"],
                           skor.loc[(m, rep, fold), "cm"], X, y, groups, tr, te)
        for m in SEMUA_MODEL for (rep, fold), (tr, te) in lipatan.items()
    )
    if not all(h["cm_sama"] for h in hasil):
        raise RuntimeError("Prediksi ulang tidak sama dengan hasil nested CV yang tersimpan.")
    oof = pd.concat([h["oof"] for h in hasil], ignore_index=True)
    oof["repeat"], oof["fold"] = oof["repeat"].astype(int), oof["fold"].astype(int)
    n_latih, n_uji = skor.n_latih.mean(), skor.n_uji.mean()
    ci = lambda v: interval(np.asarray(v, dtype=float), n_latih, n_uji)  # noqa: E731

    metrik = ["f1_macro", "accuracy", "recall_low", "recall_mid", "recall_high", "precision_high"]
    baris = [{"model": m, "metrik": k, **ci(skor.loc[m][k])} for m in SEMUA_MODEL for k in metrik]
    auc = pd.DataFrame([h["auc"] for h in hasil])
    baris += [{"model": m, "metrik": k, **ci(g[k])} for m, g in auc.groupby("model") for k in ("auc", "ap")]
    pd.DataFrame(baris).to_csv(RESULTS_DIR / "interval_kepercayaan.csv", index=False)

    ringkas_kurva(oof).round(4).to_csv(RESULTS_DIR / "kurva_roc_pr.csv", index=False)

    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    final = {m: ambang_model_final(pasang_parameter(spesifikasi[m]["pipeline"], json.dumps(meta["model"][m]["parameter_terbaik"])),
                                   X, y, groups) for m in SEMUA_MODEL}
    ambang = pd.DataFrame([r for h in hasil for r in h["ambang"]])
    baris = []
    for (m, kap), g in ambang.groupby(["model", "kapasitas"]):
        r = {"model": m, "kapasitas": kap, "ambang_final": final[m].get(kap, np.nan),
             "ambang_median_fold": g.ambang.replace(np.inf, np.nan).median(),
             "fold_tanpa_tanda": int((g.ditandai == 0).sum()), "fn_per_100": 100 * g.fn.mean(), "fp_per_100": 100 * g.fp.mean()}
        for k in ("ditandai", "recall", "presisi", "alarm_keliru"):
            r |= {f"{k}_{a}": b for a, b in ci(g[k]).items() if a != "sd"}
        baris.append(r)
    ambang = pd.DataFrame(baris)
    ambang.to_csv(RESULTS_DIR / "ambang_kapasitas.csv", index=False)

    audit = audit_kelompok(oof, X[:, FEATURES.index("Age")], groups)
    audit.to_csv(RESULTS_DIR / "audit_kelompok_usia.csv", index=False)

    penting = pd.DataFrame([r for h in hasil for r in h["penting"]])
    baris = []
    for (m, f), g in penting.groupby(["model", "atribut"]):
        lebar = stats.t.ppf(0.975, len(g) - 1) * np.sqrt((1 / len(g) + n_uji / n_latih) * g.penurunan_f1.var(ddof=1))
        rata2 = g.penurunan_f1.mean()
        baris.append({"model": m, "atribut": f, "penurunan_f1": rata2, "bawah": rata2 - lebar, "atas": rata2 + lebar})
    pd.DataFrame(baris).to_csv(RESULTS_DIR / "kepentingan_atribut.csv", index=False)

    kode = meta["model_rekomendasi"]
    spek = spesifikasi[kode]
    ulang_pertama = {f: lipatan[(0, f)] for f in range(N_OUTER_FOLDS)}
    params = {f: skor.loc[(kode, 0, f), "best_params"] for f in range(N_OUTER_FOLDS)}
    kasus = tiga_kasus(oof, kode, spek["pipeline"], params, X, y, ulang_pertama)
    (RESULTS_DIR / "penjelasan_lokal.json").write_text(
        json.dumps({"model": kode, "kasus": kasus}, indent=2, ensure_ascii=False), encoding="utf-8")

    bukti = bukti_pemisahan(X, y, groups, lipatan, spek["pipeline"], spek["grid"])
    bukti.to_csv(RESULTS_DIR / "bukti_pemisahan_data.csv", index=False)

    acuan = {"kapasitas_acuan": KAPASITAS_ACUAN, "batas_usia": BATAS_USIA, "n_bootstrap": N_BOOTSTRAP,
             "n_permutasi": N_PERMUTASI, "prevalensi_tinggi": float((y == TINGGI).mean())}
    (RESULTS_DIR / "meta_analisis_uas.json").write_text(json.dumps(acuan, indent=2), encoding="utf-8")

    kolom = ["model", "kapasitas", "ambang_final", "ambang_median_fold", "ditandai_rata2", "recall_rata2", "presisi_rata2",
             "alarm_keliru_rata2", "fold_tanpa_tanda"]
    print(ambang[ambang.kapasitas.isin([0, 10, 20, 30, 40, 50])][kolom].round(3).to_string(index=False))
    print(audit[audit.model == kode].round(3).to_string(index=False))
    print(json.dumps(kasus, indent=1, ensure_ascii=False))
    print("Fold diperiksa:", len(bukti), "| baris sama:", bukti.baris_sama.sum(), "| kombinasi sama:",
          bukti.kombinasi_sama.sum(), "| model tetap sama:", bukti.model_tetap_sama.dropna().all())


if __name__ == "__main__":
    main()
