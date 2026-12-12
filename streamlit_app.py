import csv
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "deployment"))
from inference import ForestInference  # noqa: E402

WARNA = {"Rendah": "#2c9869", "Sedang": "#e5a73c", "Tinggi": "#d9534f"}

st.set_page_config(page_title="SIAGA-API", layout="wide")


@st.cache_resource
def muat():
    model = ForestInference(BASE / "deployment" / "models")
    peta = json.loads((BASE / "deployment" / "map_geometry.json").read_text("utf8"))
    per_tanggal = defaultdict(list)
    with (BASE / "siaga_output" / "dataset_siaga_api.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "uji":
                per_tanggal[r["tanggal"]].append(r)
    return model, peta, dict(per_tanggal)


def gambar_peta(peta, warna):
    bentuk = "".join(
        f'<path d="{p["path"]}" fill="{warna.get(p["name"], "#cccccc")}" stroke="#fff" stroke-width="1.5"/>'
        for p in peta
    )
    label = "".join(
        f'<text x="{p["label"][0]}" y="{p["label"][1]}" font-size="14" text-anchor="middle" fill="#222">{p["name"]}</text>'
        for p in peta
        if isinstance(p.get("label"), (list, tuple))
    )
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 730"><rect width="1000" height="730" fill="#e7eee6"/>{bentuk}{label}</svg>'


model, peta, per_tanggal = muat()
tanggal_ada = sorted(per_tanggal)

st.title("SIAGA-API")
st.caption(
    "Prediksi risiko karhutla 7 hari ke depan per kabupaten/kota, Kalimantan Tengah. "
    "Simulasi historis pada data uji 2023–2024 (Random Forest refit 2015–2022). "
    "Bukan layanan prediksi operasional."
)

tab_peta, tab_eval = st.tabs(["Peta risiko", "Evaluasi"])

with tab_peta:
    t = st.date_input(
        "Tanggal",
        value=date.fromisoformat(tanggal_ada[0]),
        min_value=date.fromisoformat(tanggal_ada[0]),
        max_value=date.fromisoformat(tanggal_ada[-1]),
    )
    tampil = st.radio("Tampilkan", ["Prediksi", "Aktual historis"], horizontal=True)
    rows = per_tanggal.get(str(t))
    if not rows:
        st.warning("Tanggal ini tidak ada di data uji.")
    else:
        pred, votes = model.predict([[float(r[k]) for k in model.features] for r in rows])
        kelas = model.meta["classes"]
        df = pd.DataFrame(
            {
                "Kabupaten": [r["kabupaten"] for r in rows],
                "Prediksi": [kelas[int(q)] for q in pred],
                "Aktual historis": [kelas[int(r["kelas"])] for r in rows],
                "Suara Tinggi (dari 100 pohon)": votes[:, kelas.index("Tinggi")],
            }
        )
        kolom = "Prediksi" if tampil == "Prediksi" else "Aktual historis"
        t0 = t
        st.write(f"Periode yang diprediksi: {t0 + timedelta(days=1)} sampai {t0 + timedelta(days=7)}")
        kiri, kanan = st.columns([3, 2])
        with kiri:
            warna = {k: WARNA[v] for k, v in zip(df["Kabupaten"], df[kolom])}
            st.image(gambar_peta(peta, warna))
            st.markdown(" ".join(f'<span style="color:{c}">■</span> {k}' for k, c in WARNA.items()), unsafe_allow_html=True)
        with kanan:
            st.dataframe(df, hide_index=True)

with tab_eval:
    out = BASE / "siaga_output"
    st.subheader("Perbandingan RF dan XGBoost (data uji 2023–2024)")
    st.dataframe(pd.read_csv(out / "evaluasi_perbandingan_RF_XGB.csv").round(3), hide_index=True)
    st.subheader("Baseline (Mayoritas, Persistence) dan RF")
    st.dataframe(pd.read_csv(out / "evaluasi_baseline_RF.csv").round(3), hide_index=True)
    st.subheader("Per kelas (RF)")
    st.dataframe(pd.read_csv(out / "evaluasi_per_kelas_RF.csv").round(3), hide_index=True)
    st.caption("Satu kali jalan dengan satu seed. Hasil bersifat indikatif.")
