"""Diagram arsitektur sistem dan arsitektur model (hitam putih).

Jalankan dari folder proyek:  python -m src.diagram
"""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import viz
from .config import FIGURES_DIR

plt = viz.plt


def kotak(ax, x, y, w, h, judul, isi="", tebal=1.0, isi_kotak="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=isi_kotak, ec="black", lw=tebal))
    if isi:
        ax.text(x + w / 2, y + h - 0.2, judul, ha="center", va="top", fontsize=8.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.52, isi, ha="center", va="top", fontsize=7.4, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, judul, ha="center", va="center", fontsize=8.5, fontweight="bold")


def panah(ax, awal, akhir, teks="", geser=(0, 0.1), putus=False, dua_arah=False):
    ax.add_patch(FancyArrowPatch(awal, akhir, arrowstyle="<|-|>" if dua_arah else "-|>", mutation_scale=10, lw=1, color="black",
                                 ls="--" if putus else "-", shrinkA=0, shrinkB=0))
    if teks:
        ax.text((awal[0] + akhir[0]) / 2 + geser[0], (awal[1] + akhir[1]) / 2 + geser[1], teks, ha="center", va="bottom",
                fontsize=7, style="italic")


def kanvas(lebar, tinggi):
    fig, ax = plt.subplots(figsize=(lebar, tinggi))
    ax.set_xlim(0, lebar * 1.3)
    ax.set_ylim(0, tinggi * 1.3)
    ax.axis("off")
    return fig, ax


def simpan(fig, nama):
    fig.savefig(FIGURES_DIR / nama, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def arsitektur_sistem():
    fig, ax = kanvas(7.6, 4.6)
    kotak(ax, 0.1, 3.85, 2.2, 1.0, "Bidan atau penguji", "lewat browser")
    kotak(ax, 0.1, 2.1, 2.2, 1.0, "Program lain", "lewat HTTP (JSON)")
    kotak(ax, 3.4, 1.75, 3.6, 3.75, "")
    ax.text(5.2, 5.32, "Server aplikasi (Streamlit)", ha="center", va="top", fontsize=8.5, fontweight="bold")
    kotak(ax, 3.6, 3.75, 3.2, 1.2, "Halaman web", "Beranda, Dataset, Model,\nPrediksi, AI Studio, Tentang")
    kotak(ax, 3.6, 1.95, 3.2, 1.3, "API prediksi", "GET /api/kesehatan\nGET /api/model\nPOST /api/prediksi")
    kotak(ax, 7.6, 2.35, 2.2, 2.0, "Layanan prediksi", "periksa input,\nprediksi, peringatan\ndi luar data latih")
    kotak(ax, 7.6, 0.2, 2.2, 1.35, "Berkas model", "6 model .joblib\nmetadata.json")
    kotak(ax, 4.1, 0.2, 2.2, 1.0, "Hasil eksperimen", "CSV dan JSON")
    kotak(ax, 7.6, 5.0, 2.2, 0.85, "Layanan LLM", "opsional")
    kotak(ax, 0.1, 0.2, 2.9, 1.0, "Pelatihan (di laptop)", "eksperimen, tuning, analisis")
    panah(ax, (2.3, 4.35), (3.6, 4.35), dua_arah=True)
    panah(ax, (2.3, 2.6), (3.6, 2.6), dua_arah=True)
    panah(ax, (6.8, 4.0), (7.6, 4.0), dua_arah=True)
    panah(ax, (6.8, 2.75), (7.6, 2.75), dua_arah=True)
    panah(ax, (8.7, 1.55), (8.7, 2.35))
    panah(ax, (5.2, 1.2), (5.2, 1.75))
    panah(ax, (6.8, 4.7), (7.6, 5.3), putus=True, dua_arah=True)
    panah(ax, (3.0, 0.7), (4.1, 0.7))
    panah(ax, (6.3, 0.5), (7.6, 0.5))
    simpan(fig, "fig_arsitektur_sistem.png")


def arsitektur_model():
    fig, ax = kanvas(7.6, 4.9)
    kotak(ax, 0.1, 5.3, 2.9, 0.95, "Data mentah", "1.014 baris, 6 atribut")
    kotak(ax, 3.5, 5.3, 2.9, 0.95, "Hapus duplikat", "452 baris unik, diberi ID grup")
    kotak(ax, 6.9, 5.3, 2.9, 0.95, "Pembagian data", "stratified group k-fold 10×10")
    kotak(ax, 0.1, 1.95, 7.4, 2.75, "", isi_kotak="#f2f2f2")
    ax.text(0.3, 4.55, "Hanya data latih, diulang di setiap fold", ha="left", va="top", fontsize=7.6, style="italic")
    kotak(ax, 0.3, 2.95, 2.0, 1.2, "Praproses", "rentang wajar,\nmedian, skala")
    kotak(ax, 2.75, 2.95, 2.0, 1.2, "Tuning", "grid search\n5-fold di dalam")
    kotak(ax, 5.2, 2.1, 2.1, 2.05, "Enam model", "Naive Bayes (2 jenis)\nDecision Tree\nKNN\nRandom Forest\nLogistic Regression")
    kotak(ax, 0.3, 2.1, 4.45, 0.6, "Pilih ambang sesuai kapasitas")
    kotak(ax, 8.0, 2.3, 1.8, 2.0, "Data uji", "macro-F1, recall,\nkurva, ambang,\nkelompok usia")
    kotak(ax, 6.9, 0.2, 2.9, 1.1, "Pemilihan model", "uji t terkoreksi, Holm,\nrecall Risiko Tinggi")
    kotak(ax, 3.5, 0.2, 2.9, 1.1, "Model final", "dilatih pada 452 baris unik")
    kotak(ax, 0.1, 0.2, 2.9, 1.1, "Keluaran", "kelas, peluang,\nkontribusi atribut")
    panah(ax, (3.0, 5.78), (3.5, 5.78))
    panah(ax, (6.4, 5.78), (6.9, 5.78))
    panah(ax, (7.2, 5.3), (7.2, 4.7), "data latih", (-0.45, -0.12))
    panah(ax, (8.9, 5.3), (8.9, 4.3), "data uji", (0.4, -0.12))
    panah(ax, (2.3, 3.55), (2.75, 3.55))
    panah(ax, (4.75, 3.55), (5.2, 3.55))
    panah(ax, (5.2, 2.4), (4.75, 2.4))
    panah(ax, (7.5, 3.3), (8.0, 3.3))
    panah(ax, (8.9, 2.3), (8.9, 1.3))
    panah(ax, (6.9, 0.75), (6.4, 0.75))
    panah(ax, (3.5, 0.75), (3.0, 0.75))
    simpan(fig, "fig_arsitektur_model.png")


def main():
    viz.apply_style()
    arsitektur_sistem()
    arsitektur_model()


if __name__ == "__main__":
    main()
