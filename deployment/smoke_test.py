from pathlib import Path
import csv
from app import app, model, by_date

BASE=Path(__file__).resolve().parent
with (BASE.parent/"siaga_output"/"prediksi_uji_RF_refit.csv").open(encoding="utf8",newline="") as f:
    expected={(r["tanggal"],r["kabupaten"]):int(r["pred"]) for r in csv.DictReader(f)}
rows=[r for day in sorted(by_date) for r in by_date[day]]
pred,votes=model.predict([[float(r[k]) for k in model.features] for r in rows])
assert len(rows)==10136
assert all(int(q)==expected[r["tanggal"],r["kabupaten"]] for r,q in zip(rows,pred))
assert (votes.sum(1)==100).all()
with app.test_client() as c:
    assert c.get("/").status_code==200
    assert c.get("/api/health").get_json()["status"]=="ok"
    dates=c.get("/api/tanggal").get_json()["tanggal"]
    for t in (dates[0],dates[len(dates)//2],dates[-1]):
        resp=c.get("/api/prediksi",query_string={"tanggal":t})
        assert resp.status_code==200
        result=resp.get_json()["hasil"]
        assert len(result)==14
        assert all(x["risiko"]==model.meta["classes"][expected[t,x["kabupaten"]]] for x in result)
    assert c.get("/api/prediksi?tanggal=2030-01-01").status_code==404
    assert c.post("/api/prediksi",json={}).status_code==400
    x={k:float(rows[0][k]) for k in model.features}
    r=c.post("/api/prediksi",json=x)
    assert r.status_code==200 and r.get_json()["risiko"]==model.meta["classes"][expected[rows[0]["tanggal"],rows[0]["kabupaten"]]]
print(f"PASS: {len(rows)} prediksi cocok 100%; API health, dashboard, 3 tanggal, POST valid dan error handling.")
