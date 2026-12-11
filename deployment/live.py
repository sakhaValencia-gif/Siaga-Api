"""Hourly SIAGA-API inference. All input windows use UTC and exclude the cutoff."""
import csv
import io
import json
import math
import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib.parse import urlencode, quote
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

BASE = Path(__file__).resolve().parent.parent
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
WIB = timezone(timedelta(hours=7))
SENSOR = "VIIRS_SNPP_NRT"
FIELDS = ["precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
lock = Lock()


class Unavailable(Exception):
    pass


def fetch(url, provider):
    try:
        with urlopen(url, timeout=45) as response:
            return response.read().decode("utf-8-sig")
    except HTTPError as exc:
        messages = {400: "parameter permintaan ditolak", 401: "akses tidak diizinkan", 403: "akses ditolak", 429: "batas permintaan tercapai"}
        detail = messages.get(exc.code, "layanan tidak berhasil memenuhi permintaan")
        raise Unavailable(f"{provider}: HTTP {exc.code}, {detail}.") from None
    except (OSError, ValueError) as exc:
        raise Unavailable(f"{provider} tidak dapat dihubungi melalui jaringan.") from None


def inside(ring, x, y):
    # Intersect a horizontal ray with the polygon edges.
    a, b = ring[:-1], ring[1:]
    mask = (a[:, 1] > y) != (b[:, 1] > y)
    a, b = a[mask], b[mask]
    crosses = x < a[:, 0] + (y-a[:, 1]) * (b[:, 0]-a[:, 0]) / (b[:, 1]-a[:, 1])
    return bool(np.count_nonzero(crosses) % 2)


def contains(region, x, y):
    for bounds, rings in region:
        west, south, east, north = bounds
        if west <= x <= east and south <= y <= north and inside(rings[0], x, y):
            if not any(inside(hole, x, y) for hole in rings[1:]):
                return True
    return False


@lru_cache(maxsize=1)
def districts():
    data = json.loads((BASE/"Dataset/kalteng_kabkota_BIG_valid.geojson").read_text("utf8"))
    areas = {}
    with (BASE/"siaga_output/dataset_siaga_api.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["kabupaten"] not in areas and float(row["rho7"]) > 0:
                areas[row["kabupaten"]] = 1000 * float(row["c7"]) / float(row["rho7"])
            if len(areas) == len(data["features"]):
                break
    result = {}
    for feature in data["features"]:
        name = feature["properties"]["namobj"]
        geom = feature["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        region = []
        for poly in polys:
            rings = [np.asarray(r, dtype=float)[:, :2] for r in poly]
            xy = rings[0]
            region.append(([*xy.min(axis=0), *xy.max(axis=0)], rings))
        bounds, _ = max(region, key=lambda p: (p[0][2]-p[0][0])*(p[0][3]-p[0][1]))
        w, s, e, n = bounds
        candidates = [(x,y) for x in np.linspace(w,e,13)[1:-1] for y in np.linspace(s,n,13)[1:-1]]
        candidates.sort(key=lambda p: (p[0]-(w+e)/2)**2 + (p[1]-(s+n)/2)**2)
        point = next(p for p in candidates if contains(region, *p))
        result[name] = (region, areas[name], point)
    return result


def select_source(key, requested, daily):
    products = ["VIIRS_SNPP", "VIIRS_NOAA20", "VIIRS_NOAA21"]
    versions = ["SP", "NRT"] if daily else ["NRT"]
    priority = [f"{prefix}_{version}" for prefix in products for version in versions]
    url = f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{quote(key,safe='')}/ALL"
    reader = csv.DictReader(io.StringIO(fetch(url, "NASA FIRMS").strip()))
    reader.fieldnames = [h.strip().lower() for h in reader.fieldnames or []]
    if not {"data_id", "min_date", "max_date"} <= set(reader.fieldnames):
        raise Unavailable("NASA FIRMS tidak mengirim tabel sensor. Periksa aktivasi MAP_KEY dan kuota.")
    choices = []
    for row in reader:
        sensor = row["data_id"].strip().upper()
        if sensor not in priority:
            continue
        first = datetime.fromisoformat(row["min_date"].strip()[:10]).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(row["max_date"].strip()[:10]).replace(tzinfo=timezone.utc) + DAY
        cutoff = min(requested, end)
        if cutoff - 7*DAY < first or (daily and cutoff != requested):
            continue
        if requested-cutoff <= 7*DAY:
            choices.append((cutoff, -priority.index(sensor), sensor))
    if not choices:
        raise Unavailable("FIRMS belum menyediakan cakupan tujuh hari untuk periode ini pada S-NPP, NOAA-20, atau NOAA-21.")
    cutoff, _, sensor = max(choices)
    return cutoff, sensor


def hotspots(key, cutoff, regions, sensor=SENSOR):
    root = "https://firms.modaps.eosdis.nasa.gov/api"
    key = quote(key, safe="")
    start = cutoff - 7*DAY
    last = (cutoff - timedelta(seconds=1)).date()
    days = (last-start.date()).days + 1
    rows = []
    for offset in range(0, days, 5):
        length = min(5, days-offset)
        begin = start.date() + offset*DAY
        raw = fetch(f"{root}/area/csv/{key}/{sensor}/110,-4,116,2/{length}/{begin}", "NASA FIRMS")
        reader = csv.DictReader(io.StringIO(raw))
        if not {"confidence","latitude","longitude","acq_date","acq_time"} <= set(reader.fieldnames or []):
            raise Unavailable("Respons hotspot FIRMS tidak memuat kolom deteksi yang diperlukan.")
        rows.extend(reader)
    counts = {name: np.zeros(3) for name in regions}
    for row in rows:
        if row["confidence"].lower()[:1] not in ("h","n"):
            continue
        t = datetime.strptime(row["acq_date"]+row["acq_time"].zfill(4), "%Y-%m-%d%H%M").replace(tzinfo=timezone.utc)
        if start <= t < cutoff:
            for name, (region, _, _) in regions.items():
                if contains(region, float(row["longitude"]), float(row["latitude"])):
                    counts[name] += [t >= cutoff-d*DAY for d in (1,3,7)]
                    break
    return counts


def weather(cutoff, regions, archive=False):
    points = [r[2] for r in regions.values()]
    query = urlencode(dict(latitude=",".join(f"{y:.4f}" for x,y in points),
                           longitude=",".join(f"{x:.4f}" for x,y in points),
                           start_date=str((cutoff-60*DAY).date()), end_date=str((cutoff-HOUR).date()),
                           timezone="GMT", wind_speed_unit="ms", hourly=",".join(FIELDS)))
    endpoint = "https://historical-forecast-api.open-meteo.com/v1/forecast" if archive else "https://api.open-meteo.com/v1/forecast"
    return json.loads(fetch(endpoint+"?"+query, "Open-Meteo"))


def features(hourly, cutoff, area, counts):
    first = cutoff-60*DAY
    times = hourly["time"]
    i = times.index(first.strftime("%Y-%m-%dT%H:00"))
    expected = [(first+h*HOUR).strftime("%Y-%m-%dT%H:00") for h in range(1440)]
    if times[i:i+1440] != expected:
        raise Unavailable("Riwayat cuaca per jam belum lengkap.")
    rain,temp,rh,wind = [np.asarray(hourly[k][i:i+1440], dtype=float) for k in FIELDS]
    if not all(np.isfinite(x).all() for x in (rain,temp[-24:],rh[-24:],wind[-24:])):
        raise Unavailable("Ada nilai cuaca yang belum tersedia.")
    totals = rain.reshape(60,24).sum(axis=1)
    wet = np.flatnonzero(totals >= 1)
    if not len(wet):
        raise Unavailable("Riwayat 60 hari belum cukup untuk menghitung durasi kering.")
    angle = 2*math.pi*(cutoff-timedelta(seconds=1)).astimezone(WIB).month/12
    f = dict(hujan=totals[-1], hari_tanpa_hujan=59-int(wet[-1]), suhu_maks=max(temp[-24:]),
             rh_min=min(rh[-24:]), angin=wind[-24:].mean(), bulan_sin=math.sin(angle), bulan_cos=math.cos(angle))
    f.update({f"hujan_{n}h": totals[-n:].sum() for n in (7,14,30)})
    f.update({f"hs_padat_{n}h": count*1000/area for n,count in zip((1,3,7),counts)})
    return f


@lru_cache(maxsize=1)
def calculate(model, cutoff, daily=False):
    key = os.getenv("FIRMS_MAP_KEY","").strip()
    if not key:
        raise Unavailable("Atur FIRMS_MAP_KEY di PowerShell sebelum menjalankan aplikasi.")
    cutoff, sensor = select_source(key, cutoff, daily)
    regions = districts()
    counts = hotspots(key, cutoff, regions, sensor)
    reports = weather(cutoff, regions, archive=daily and datetime.now(timezone.utc)-cutoff > 25*DAY)
    if not isinstance(reports,list) or len(reports) != len(regions):
        raise Unavailable("Data cuaca belum lengkap untuk seluruh wilayah.")
    rows = [features(report["hourly"],cutoff,area,counts[name])
            for (name,(_,area,_)),report in zip(regions.items(),reports)]
    pred,votes = model.predict([[f[k] for k in model.features] for f in rows])
    classes = model.meta["classes"]
    day = (cutoff-timedelta(seconds=1)).astimezone(WIB).date()
    return dict(mode="terkini", sensor=sensor, cutoff=cutoff.astimezone(WIB).isoformat(),
                periode_prediksi=[str(day+DAY),str(day+7*DAY)],
                hasil=[dict(kabupaten=name,risiko=classes[q],cuaca=f,
                            suara_pohon=dict(zip(classes,map(int,v)))) for name,q,f,v in zip(regions,pred,rows,votes)])


def latest(model):
    with lock:
        return calculate(model, datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0))
