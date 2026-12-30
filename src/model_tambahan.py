"""Pembanding tambahan untuk UAS: Random Forest dan Logistic Regression.

Cara evaluasinya sama persis dengan src.experiment (fold, nested CV, dan metrik yang sama), sehingga
skornya berpasangan dengan skor NB, DT, dan KNN. Hasil disimpan di file terpisah supaya hasil
eksperimen utama sesuai proposal tidak berubah.

Jalankan dari folder proyek (setelah src.experiment):  python -m src.model_tambahan
"""
from __future__ import annotations

import argparse
import time
from itertools import combinations

import pandas as pd
from joblib import Parallel, delayed

from .config import RESULTS_DIR
from .data import build_scenarios
from .experiment import build_tasks, corrected_ttest, holm, run_fold, summarize
from .models import build_extra_models

SEMUA_MODEL = ["NB-G", "NB-K", "DT", "KNN", "RF", "LR"]


def skor_gabungan() -> pd.DataFrame:
    """Skor per fold algoritma utama dan pembanding tambahan."""
    return pd.concat(
        [pd.read_csv(RESULTS_DIR / f) for f in ("skor_per_fold.csv", "skor_per_fold_tambahan.csv")],
        ignore_index=True,
    )


def uji_enam_model(df: pd.DataFrame, skenario: str, metrik: str) -> pd.DataFrame:
    """Uji berpasangan antara enam model hasil tuning dan baseline; p dikoreksi Holm untuk 21 perbandingan."""
    sub = df[(df.skenario == skenario) & ((df.konfigurasi == "tuned") | (df.model == "BASELINE"))]
    sub = sub.sort_values(["repeat", "fold"])
    skor = {m: g[metrik].to_numpy() for m, g in sub.groupby("model")}
    baris = []
    for m1, m2 in combinations(["BASELINE"] + SEMUA_MODEL, 2):
        t, p = corrected_ttest(skor[m1], skor[m2], sub.n_latih.mean(), sub.n_uji.mean())
        baris.append({"skenario": skenario, "metrik": metrik, "model_1": m1, "model_2": m2,
                      "selisih_rata2": skor[m1].mean() - skor[m2].mean(), "t": t, "p": p})
    out = pd.DataFrame(baris)
    out["p_holm"] = holm(out.p.to_numpy())
    out["signifikan_0.05"] = out.p_holm < 0.05
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--uji-saja", action="store_true", help="hitung ulang uji statistik dari skor yang sudah ada")
    args = ap.parse_args()

    if not args.uji_saja:
        tasks = build_tasks(build_scenarios(), build_extra_models(), args.repeats)
        print(f"Total tugas evaluasi: {len(tasks)}")
        t0 = time.time()
        df = pd.DataFrame(Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_fold)(*t) for t in tasks))
        print(f"Selesai dalam {time.time() - t0:.1f} detik")
        df.to_csv(RESULTS_DIR / "skor_per_fold_tambahan.csv", index=False)
        summarize(df).to_csv(RESULTS_DIR / "ringkasan_tambahan.csv", index=False)

    semua = skor_gabungan()
    uji = pd.concat([uji_enam_model(semua, s, m) for s in "ABC" for m in ["f1_macro", "recall_high"]],
                    ignore_index=True)
    uji.to_csv(RESULTS_DIR / "uji_statistik_enam_model.csv", index=False)
    print(uji[(uji.skenario == "B")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
