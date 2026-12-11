from pathlib import Path
import csv
import json
import time
import numpy as np
from rf_training import RandomForestSendiri

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "siaga_output"
MODELS = BASE / "models"

def main():
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    features = meta["fitur"]
    with (DATA / "dataset_siaga_api.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] in ("latih", "validasi")]
    heldout = [r for r in rows if r["split"] == "uji"]
    def x(r): return np.array([[float(a[k]) for k in features] for a in r])
    def y(r): return np.array([int(a["kelas"]) for a in r])
    start = time.perf_counter()
    print(f"Training RF: {len(train)} baris, {len(features)} fitur", flush=True)
    model = RandomForestSendiri(n_pohon=100,max_depth=20,min_daun=5,seed=42,n_jobs=1).latih(x(train),y(train))
    pred = model.prediksi(x(heldout))
    with (DATA/"prediksi_uji_RF_refit.csv").open(encoding="utf8",newline="") as f:
        known = {(r["tanggal"],r["kabupaten"]):int(r["pred"]) for r in csv.DictReader(f)}
    assert all(int(q)==known[r["tanggal"],r["kabupaten"]] for r,q in zip(heldout,pred)), "Prediksi model tidak identik"
    MODELS.mkdir(exist_ok=True)
    offsets=np.array([0]+list(np.cumsum([len(t.fitur) for t in model.pohon])))
    trees={k:np.concatenate([getattr(t,k) for t in model.pohon]) for k in ("fitur","ambang","kiri","kanan","kelas")}
    np.savez_compressed(MODELS/"rf_refit.npz", offsets=offsets, **trees)
    (MODELS/"metadata.json").write_text(json.dumps(dict(features=features,classes=["Rendah","Sedang","Tinggi"],n_trees=100,train_rows=len(train),train_period="2015-2022",max_depth=20,min_leaf=5,seed=42,accuracy=float(np.mean(pred==y(heldout))),mode="historical_demo"),indent=2),encoding="utf8")
    print(f"Model tersimpan; prediksi cocok 100%; akurasi {np.mean(pred==y(heldout)):.2%}; {time.perf_counter()-start:.1f} detik",flush=True)

if __name__ == "__main__":
    main()
