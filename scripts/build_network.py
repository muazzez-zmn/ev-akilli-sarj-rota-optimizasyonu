"""Senaryo ağı: OSRM rotası + koridordaki istasyonlar (OSM/OCM) + OSRM mesafe/süre tablosu (issue #3).

Kullanım:  python scripts/build_network.py --stations data/stations/ocm_TR_YYYYMMDD.csv [--osrm URL]
Çıktı: data/networks/<senaryo>.json (+ manifest alanları içinde).

Herkese açık OSRM demo sunucusu yoğun kullanım için değildir: istekler arasında bekleme yapılır,
tablo istekleri 100 koordinatı aşmaz. Yoğun deneyler için kendi OSRM sunucusu (Türkiye OSM özütü)
önerilir (--osrm ile verilir). Veri © OpenStreetMap katkıcıları (ODbL).
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import urllib.request

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.scenarios import CITIES, SCENARIOS  # noqa: E402

MAX_TABLE = 100


def osrm(base, service, coords, **params):
    loc = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    q = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{base}/{service}/v1/driving/{loc}?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "yolenerji-bitirme/0.1 (akademik)"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            if data.get("code") != "Ok":
                raise RuntimeError(data.get("code"))
            time.sleep(1.0)  # demo sunucusuna nezaket beklemesi
            return data
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            print("OSRM yeniden deneniyor:", e)
            time.sleep(5 * (attempt + 1))


def point_to_route_km(p, route):
    """Noktanın rota çizgisi örneklerine en kısa kuş uçuşu uzaklığı (km)."""
    lat0 = math.radians(p[0])
    best = float("inf")
    for lat, lon in route:
        dx = (lon - p[1]) * 111.32 * math.cos(lat0)
        dy = (lat - p[0]) * 110.57
        best = min(best, dx * dx + dy * dy)
    return math.sqrt(best)


def build(name, stations_csv, base, buffer_km):
    o, d = SCENARIOS[name]
    origin, dest = CITIES[o], CITIES[d]
    route = osrm(base, "route", [origin, dest], overview="full", geometries="geojson")["routes"][0]
    line = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]][::5]
    st = pd.read_csv(stations_csv)
    st = st[st.operational != False]  # noqa: E712 — kapalı olarak işaretlenenler aday değil
    st["corridor_km"] = [point_to_route_km((a, b), line) for a, b in zip(st.lat, st.lon)]
    cand = st[st.corridor_km <= buffer_km].copy()
    if len(cand) > MAX_TABLE - 2:
        # koridoru 20 km'lik dilimlere ayırıp her dilimde en güçlü istasyonları tutarak seyrelt
        cand["slot"] = [min(range(len(line)), key=lambda k: (line[k][0] - a) ** 2 + (line[k][1] - b) ** 2)
                        for a, b in zip(cand.lat, cand.lon)]
        cand = cand.sort_values(["power_kw"], ascending=False).groupby("slot").head(3)
        cand = cand.sort_values("power_kw", ascending=False).head(MAX_TABLE - 2)
    pts = [origin, dest] + list(zip(cand.lat, cand.lon))
    table = osrm(base, "table", pts, annotations="distance,duration")
    km = [[(x or 0) / 1000.0 for x in row] for row in table["distances"]]
    minutes = [[(x or 0) / 60.0 for x in row] for row in table["durations"]]
    net = {
        "scenario": name, "origin": origin, "dest": dest, "origin_name": o, "dest_name": d,
        "stations": cand.drop(columns=[c for c in ("slot",) if c in cand]).to_dict(orient="records"),
        "km": km, "minutes": minutes,
        "meta": {"osrm": base, "profile": "driving", "built_at": datetime.now(timezone.utc).isoformat(),
                 "route_km": route["distance"] / 1000.0, "route_min": route["duration"] / 60.0,
                 "buffer_km": buffer_km, "stations_csv": str(stations_csv),
                 "route_geometry": [[round(a, 5), round(b, 5)] for a, b in line],
                 "attribution": "Yol ağı © OpenStreetMap katkıcıları (ODbL); istasyonlar: "
                                + ", ".join(sorted(set(map(str, cand.source))))},
    }
    out = Path("data/networks")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(net, ensure_ascii=False), encoding="utf-8")
    print(name, "rota", round(net["meta"]["route_km"]), "km,", len(cand), "aday istasyon")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True)
    ap.add_argument("--osrm", default="https://router.project-osrm.org")
    ap.add_argument("--buffer-km", type=float, default=8.0)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    a = ap.parse_args()
    for name in a.scenarios:
        build(name, a.stations, a.osrm, a.buffer_km)


if __name__ == "__main__":
    main()
