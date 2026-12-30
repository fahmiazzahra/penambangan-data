"""API prediksi. Rutenya dipasang di aplikasi Streamlit (lihat streamlit_app.py) dan bisa juga
dijalankan sendiri tanpa Streamlit:

    uvicorn api:app --app-dir app --port 8000

    GET  /api/kesehatan   status layanan
    GET  /api/model       daftar model, hyperparameter, dan skor evaluasinya
    POST /api/prediksi    prediksi satu atau banyak data
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLASS_LABEL_ID, FEATURES, PLAUSIBLE_RANGE  # noqa: E402
from src.layanan import (  # noqa: E402
    MODEL_CODES,
    baca_metadata,
    di_luar_data_latih,
    label_atribut,
    muat_model,
    periksa_input,
    predict_one,
)

MAKS_DATA = 1000
MAKS_BYTE = 1_000_000


@lru_cache(maxsize=1)
def _sumber_daya() -> tuple[dict, dict]:
    return muat_model(), baca_metadata()


def _galat(pesan: str, status: int, **lain) -> JSONResponse:
    # Semua input yang salah memakai kode 400. Kode 422 dan 413 diganti menjadi galat 500 tanpa
    # keterangan oleh server perantara Streamlit Community Cloud.
    return JSONResponse({"galat": pesan, **lain}, status_code=status)


def kesehatan(request):
    return JSONResponse({"status": "ok"})


def daftar_model(request):
    _, meta = _sumber_daya()
    return JSONResponse({
        "model_rekomendasi": meta["model_rekomendasi"],
        "atribut": {f: {"keterangan": label_atribut(f), "min": lo, "maks": hi} for f, (lo, hi) in PLAUSIBLE_RANGE.items()},
        "model": {k: {"nama": v["nama"], "hyperparameter": v["parameter_terbaik"],
                      "macro_f1_nested_cv": v["nested_cv_skenario_B"]["f1_macro"],
                      "recall_risiko_tinggi_nested_cv": v["nested_cv_skenario_B"]["recall_high"]}
                  for k, v in meta["model"].items()},
    })


def _prediksi_banyak(kode: str, data: list) -> JSONResponse:
    salah = [{"indeks": i, "masalah": m} for i, d in enumerate(data)
             if (m := periksa_input(d) if isinstance(d, dict) else ["Setiap data harus berupa objek JSON"])]
    if salah:
        return _galat("Input tidak valid", 400, rincian=salah)
    model, meta = _sumber_daya()
    hasil = []
    for d in data:
        x = np.array([d[f] for f in FEATURES], dtype=float)
        kelas, peluang = predict_one(model[kode], x)
        hasil.append({"prediksi": CLASS_LABEL_ID[kelas],
                      "probabilitas": {CLASS_LABEL_ID[c]: round(p, 4) for c, p in peluang.items()},
                      "peringatan": di_luar_data_latih(x, meta["dataset"]["rentang_atribut"])})
    return JSONResponse({"model": kode, "hasil": hasil,
                         "catatan": "Alat bantu skrining edukatif, bukan pengganti pemeriksaan bidan atau dokter."})


async def prediksi(request):
    """Isi permintaan: {"model": "DT", "data": [{"Age": 25, ...}, ...]}. `model` boleh dikosongkan."""
    if request.method != "POST":
        return _galat("Kirim data dengan metode POST. Contohnya ada di halaman Tentang.", 405)
    isi = b""
    async for potongan in request.stream():
        isi += potongan
        if len(isi) > MAKS_BYTE:
            return _galat("Ukuran permintaan terlalu besar", 400)
    request._body = isi
    try:
        permintaan = await request.json()
    except ValueError:
        return _galat("Isi permintaan bukan JSON yang valid", 400)
    if not isinstance(permintaan, dict):
        return _galat("Isi permintaan harus berupa objek JSON", 400)
    data = permintaan.get("data")
    data = [data] if isinstance(data, dict) else data
    if not isinstance(data, list) or not 1 <= len(data) <= MAKS_DATA:
        return _galat(f"'data' harus berisi 1 sampai {MAKS_DATA} data", 400)
    kode = permintaan.get("model") or (await run_in_threadpool(_sumber_daya))[1]["model_rekomendasi"]
    if kode not in MODEL_CODES:
        return _galat(f"Model tidak dikenal. Pilihan: {', '.join(MODEL_CODES)}", 400)
    return await run_in_threadpool(_prediksi_banyak, kode, data)


RUTE = [
    Route("/api/kesehatan", kesehatan, methods=["GET"]),
    Route("/api/model", daftar_model, methods=["GET"]),
    Route("/api/prediksi", prediksi, methods=["GET", "POST"]),
]
app = Starlette(routes=RUTE)
