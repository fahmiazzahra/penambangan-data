"""Penjelasan prediksi dengan nilai Shapley yang dihitung eksak.

Dataset hanya punya 6 atribut, sehingga seluruh 2^6 = 64 kombinasi atribut bisa dihitung langsung
tanpa pendekatan acak. Nilai fungsi untuk satu kombinasi S adalah rata-rata keluaran model ketika
atribut di S diisi nilai pasien dan atribut lain diisi nilai dari data latar (data latih).
Jumlah seluruh kontribusi selalu sama dengan prediksi pasien dikurangi rata-rata prediksi data latar.
"""
from __future__ import annotations

from math import factorial

import numpy as np


def shapley_eksak(model, x: np.ndarray, latar: np.ndarray, kelas: str) -> tuple[float, np.ndarray]:
    """Mengembalikan (rata-rata prediksi data latar, kontribusi tiap atribut) untuk P(kelas)."""
    n = len(x)
    k = list(model.classes_).index(kelas)
    dipakai = np.array([[(s >> i) & 1 for i in range(n)] for s in range(2**n)], dtype=bool)
    X = np.where(dipakai[:, None, :], x, latar)  # (2^n, baris latar, atribut)
    nilai = model.predict_proba(X.reshape(-1, n))[:, k].reshape(2**n, len(latar)).mean(axis=1)

    kontribusi = np.zeros(n)
    for s in range(2**n):
        ukuran = int(dipakai[s].sum())
        for i in np.flatnonzero(~dipakai[s]):
            bobot = factorial(ukuran) * factorial(n - ukuran - 1) / factorial(n)
            kontribusi[i] += bobot * (nilai[s | (1 << int(i))] - nilai[s])
    return float(nilai[0]), kontribusi
