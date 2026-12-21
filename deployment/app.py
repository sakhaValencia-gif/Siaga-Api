from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta
import csv
import os
import sys
from getpass import getpass
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from live import latest, Unavailable, calculate, WIB
from datetime import datetime, time, timezone
from boosted import BoostedTrees
from inference import ForestInference

BASE=Path(__file__).resolve().parent
key_file = BASE / "firms_key.local.txt"
if key_file.is_file():
    local_key = key_file.read_text(encoding="utf-8-sig").strip()
    if local_key:
        os.environ["FIRMS_MAP_KEY"] = local_key
model=ForestInference(BASE/"models")
boost = BoostedTrees(BASE/"models", model.features)

def with_xgb(result, inputs=None):
    rows = result["hasil"]
    if inputs is None:
        inputs = [[r["cuaca"][key] for key in model.features] for r in rows]
    labels = boost.predict(inputs)
    return dict(result, hasil=[dict(row, xgboost=model.meta["classes"][int(label)])
                               for row, label in zip(rows, labels, strict=True)])

app=Flask(__name__)
by_date=defaultdict(list)
with (BASE.parent/"siaga_output"/"dataset_siaga_api.csv").open(encoding="utf8",newline="") as f:
    for r in csv.DictReader(f):
        if r["split"]=="uji":
            by_date[r["tanggal"]].append(r)

@app.get("/")
def home():
    return send_from_directory(BASE,"index.html",max_age=0)
@app.get("/api/terkini")
def realtime():
    try:
        return jsonify(with_xgb(latest(model)))
    except Unavailable as exc:
        return jsonify(error=str(exc)), 503
    except (ValueError, KeyError, TypeError, IndexError):
        return jsonify(error="Format data sumber belum sesuai. Prediksi terkini belum tersedia."), 503

@app.get("/api/harian")
def daily():
    t = request.args.get("tanggal", "")
    try:
        day = date.fromisoformat(t)
    except ValueError:
        return jsonify(error="Pilih tanggal kalender yang valid."), 400
    if not 2023 <= day.year <= 2026 or day >= datetime.now(WIB).date():
        return jsonify(error="Pilih hari yang sudah selesai dalam rentang 2023–2026."), 400
    if t in by_date:
        return historical()
    cutoff = datetime.combine(day + timedelta(days=1), time.min, WIB)
    try:
        result = calculate(model, cutoff.astimezone(timezone.utc), daily=True)
        return jsonify(dict(with_xgb(result), mode="harian", tanggal_input=t))
    except Unavailable as exc:
        return jsonify(error=str(exc)), 503
    except (KeyError, TypeError, ValueError, IndexError):
        return jsonify(error="Data sumber untuk tanggal ini belum lengkap."), 503

@app.get("/api/peta")
def map_geometry():
    return send_from_directory(BASE,"map_geometry.json")

@app.get("/api/health")
def health():
    return jsonify(status="ok",model="Random Forest refit",mode="terkini",n_trees=model.meta["n_trees"],accuracy=model.meta["accuracy"])
@app.get("/api/tanggal")
def dates():
    return jsonify(tanggal=sorted(by_date))
@app.get("/api/prediksi")
def historical():
    t=request.args.get("tanggal","")
    rows=by_date.get(t)
    if not rows:
        return jsonify(error="Tanggal bukan bagian data uji historis."),404
    X=[[float(r[k]) for k in model.features] for r in rows]
    pred,votes=model.predict(X)
    t0=date.fromisoformat(t)
    return jsonify(with_xgb(dict(mode="simulasi historis",tanggal_input=t,
        periode_prediksi=[str(t0+timedelta(days=1)),str(t0+timedelta(days=7))],
        hasil=[dict(kabupaten=r["kabupaten"],risiko=model.meta["classes"][int(q)],
                    aktual_historis=model.meta["classes"][int(r["kelas"])],
                    cuaca={k:float(r[k]) for k in ("hujan","suhu_maks","rh_min","angin","hs_padat_7h")},
                    suara_pohon={c:int(v[i]) for i,c in enumerate(model.meta["classes"])})
               for r,q,v in zip(rows,pred,votes)]), X))
@app.post("/api/prediksi")
def manual():
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict) or set(payload)!=set(model.features):
        return jsonify(error="Kirim objek JSON dengan tepat 13 fitur.",fitur=model.features),400
    try:
        x=[float(payload[k]) for k in model.features]
        pred,votes=model.predict([x])
    except (TypeError,ValueError,OverflowError):
        return jsonify(error="Semua fitur harus numerik dan terbatas."),400
    return jsonify(mode="prototipe",risiko=model.meta["classes"][int(pred[0])],
        suara_pohon={c:int(votes[0,i]) for i,c in enumerate(model.meta["classes"])})
if __name__=="__main__":
    if not os.getenv("FIRMS_MAP_KEY","").strip() and sys.stdin.isatty():
        key = getpass("MAP_KEY NASA FIRMS (Enter untuk mode historis): ").strip()
        if key:
            os.environ["FIRMS_MAP_KEY"] = key
    app.run(host="127.0.0.1",port=5050,debug=False)
