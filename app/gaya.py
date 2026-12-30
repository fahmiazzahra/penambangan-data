"""Tampilan bersama: gaya CSS, kepala halaman, kartu angka, meteran, dan kaki halaman.

Semua teks yang masuk ke HTML berasal dari kode atau berkas hasil, bukan dari pengguna. Teks yang bisa
berasal dari luar tetap dilewatkan ke `aman()`.
"""
from __future__ import annotations

from html import escape as aman

import streamlit as st

from common import CLASS_LABEL_ID, CLASS_ORDER, ROOT, angka

IKON = {"low risk": "check_circle", "mid risk": "warning", "high risk": "priority_high"}


# (terang, gelap). Browser memilih sendiri lewat light-dark(), sehingga kartu tetap benar walaupun mode
# perangkat berganti saat halaman sedang terbuka. Tiga warna risiko sama dengan palette() di common.py.
WARNA = {
    "utama": ("#0b6e78", "#5fc4cf"),
    "utama-tua": ("#0a4f58", "#0e4d55"),
    "teks": ("#22303a", "#e9eef0"),
    "redup": ("#5d6b76", "#a3b0b8"),
    "kartu": ("#ffffff", "#171d22"),
    "garis": ("#e8e4dd", "#2c363d"),
    "halus": ("#f4f2ee", "#1d252b"),
    "bayang": ("rgba(34,48,58,.07)", "rgba(0,0,0,.35)"),
    "sinar1": ("rgba(47,148,144,.13)", "rgba(95,196,207,.10)"),
    "sinar2": ("rgba(214,120,140,.14)", "rgba(227,73,106,.10)"),
    "rendah": ("#2f9490", "#5fd0ca"),
    "sedang": ("#c27a08", "#f5b020"),
    "tinggi": ("#96204a", "#e3496a"),
    "di-atas": ("#ffffff", "#10161a"),
}
KUNCI = {"low risk": "rendah", "mid risk": "sedang", "high risk": "tinggi"}


def pasang_gaya():
    css = (ROOT / "app" / "aset" / "gaya.css").read_text(encoding="utf-8")
    impor, isi = css.split("\n", 1)
    token = "".join(f"--{k}:light-dark({t},{g});" for k, (t, g) in WARNA.items())
    st.html(f"<style>{impor}\n.stApp{{{token}}}\n{isi}</style>")


def simbol(nama: str, kelas: str = "") -> str:
    return f'<span class="simbol {kelas}" aria-hidden="true">{nama}</span>'


def kepala(label: str, judul: str, keterangan: str):
    st.html(f'<div class="kepala"><span class="pil">{aman(label)}</span><h1>{judul}</h1><p>{keterangan}</p></div>')


def kartu_angka(isi: list[tuple]):
    """Baris kartu angka: (angka, keterangan, simbol, warna)."""
    st.html('<div class="angka-baris">' + "".join(
        f'<div class="angka-kartu"><div><b style="color:var(--{w})">{a}</b><span>{k}</span></div>{simbol(s, "sudut")}</div>'
        for a, k, s, w in isi) + "</div>")


def pil(teks: list[str]):
    st.html('<div class="pil-baris">' + "".join(f'<span class="pil kecil">{t}</span>' for t in teks) + "</div>")


def judul_kartu(judul: str, keterangan: str = "", ikon: str = ""):
    st.html(f'<div class="judul-kartu">{simbol(ikon, "bulat") if ikon else ""}<div><h3>{judul}</h3>'
            + (f"<p>{keterangan}</p>" if keterangan else "") + "</div></div>")


def batang_peluang(peluang: dict) -> str:
    """Tiga batang peluang kelas risiko dalam HTML."""
    return '<div class="peluang">' + "".join(
        f'<div><span>{CLASS_LABEL_ID[c]}</span><i><em style="width:{100 * peluang[c]:.1f}%;background:var(--{KUNCI[c]})"></em></i>'
        f"<b>{angka(100 * peluang[c], 1)}%</b></div>" for c in CLASS_ORDER) + "</div>"


def meteran(peluang: float, batas: tuple[float, float], label: str, warna: str) -> str:
    """Meteran setengah lingkaran untuk peluang Risiko Tinggi, dengan dua garis batas."""
    tanda = "".join(f'<u style="transform:rotate({180 * b - 90:.1f}deg)"></u>' for b in batas)
    return (f'<div class="meteran" role="img" aria-label="Peluang Risiko Tinggi {angka(100 * peluang, 1)} persen, {label}">'
            f'<div class="busur"><i style="background:conic-gradient(from 270deg,var(--{warna}) 0 {180 * peluang:.1f}deg,var(--garis) 0 180deg,transparent 0)"></i>'
            f'{tanda}</div><b style="color:var(--{warna})">{angka(100 * peluang, 1)}%</b><span>{label}</span></div>')


def komposisi(isi: list[tuple]) -> str:
    """Daftar komposisi: (warna, nama, persen, keterangan)."""
    return '<div class="komposisi">' + "".join(
        f'<div><i style="background:var(--{w})"></i><span>{n}</span><b>{angka(p, 1)}%</b><small>{k}</small></div>' for w, n, p, k in isi) + "</div>"


def legenda(isi: list[tuple[str, str, str]]):
    """Legenda grafik yang bisa turun baris di layar kecil: (tanda, warna CSS, nama)."""
    st.html('<div class="legenda">' + "".join(f'<span><i style="color:{w}">{t}</i>{n}</span>' for t, w, n in isi) + "</div>")


def kaki():
    st.html(
        '<footer class="kaki"><p><b>Skrining Risiko Kesehatan Ibu Hamil</b>, tugas akhir mata kuliah Penambangan Data, '
        "Universitas Dian Nuswantoro.<br>Disusun oleh Fahmi Fatmawati Azzahra (A11.2024.15831).</p>"
        "<p>Dataset: Ahmed, M. (2020). <i>Maternal Health Risk</i>. UCI Machine Learning Repository (CC BY 4.0).</p>"
        '<div class="pil-baris tengah">' + "".join(f'<span class="pil kecil">{t}</span>' for t in ("Python", "scikit-learn", "pandas", "Altair", "Streamlit", "Starlette"))
        + "</div><p>Alat bantu skrining edukatif, <b>bukan</b> pengganti pemeriksaan bidan atau dokter.</p></footer>"
    )
