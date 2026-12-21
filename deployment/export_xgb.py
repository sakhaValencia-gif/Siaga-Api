"""Run locally with xgboost installed. No XGBoost dependency on Vercel."""
import csv
import json
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier
from boosted import BoostedTrees

folder = Path(__file__).resolve().parent / "models"
out = folder.parent.parent / "siaga_output"
features = json.loads((folder / "metadata.json").read_text())["features"]
params = json.loads((out / "hasil_XGB.json").read_text())["param_terbaik"]
with (out / "dataset_siaga_api.csv").open() as f:
    rows = list(csv.DictReader(f))
def split(name):
    data = [r for r in rows if r["split"] == name]
    return np.array([[float(r[k]) for k in features] for r in data]), np.array([int(r["kelas"]) for r in data])

x, y = split("latih")
m = XGBClassifier(n_estimators=300, objective="multi:softprob", tree_method="hist",
                  random_state=42, n_jobs=-1, **params)
m.fit(x, y, sample_weight=len(y)/(3*np.bincount(y)[y]))
model = json.loads(m.get_booster().save_raw(raw_format="json"))["learner"]
trees = model["gradient_booster"]["model"]["trees"]
bias = np.fromstring(model["learner_model_param"]["base_score"].strip("[]"), sep=",", dtype=np.float32)
shape = len(trees), max(len(t["left_children"]) for t in trees)
left, right, feature = np.zeros((3, *shape), dtype=np.int32)
value = np.zeros(shape, dtype=np.float32)
for i, t in enumerate(trees):
    for j, child in enumerate(t["left_children"]):
        # Keep terminal nodes fixed for the remaining levels.
        left[i,j] = j if child == -1 else child
        right[i,j] = j if child == -1 else t["right_children"][j]
        feature[i,j] = t["split_indices"][j]
        value[i,j] = t["split_conditions"][j]
np.savez_compressed(folder/"xgb.npz", features=features, left=left, right=right,
                    feature=feature, value=value, bias=bias, depth=params["max_depth"])
runtime = BoostedTrees(folder, features)
test, labels = split("uji")
pred = np.concatenate([runtime.predict(batch) for batch in np.array_split(test, 100)])
np.testing.assert_array_equal(pred, m.predict(test))
with (out / "prediksi_uji_XGB.csv").open() as f:
    old = {(r["tanggal"], r["kabupaten"]):int(r["pred"]) for r in csv.DictReader(f)}
previous = [old[r["tanggal"],r["kabupaten"]] for r in rows if r["split"]=="uji"]
print(len(pred), "accuracy", np.mean(pred==labels), "different from notebook", np.sum(pred!=previous))
