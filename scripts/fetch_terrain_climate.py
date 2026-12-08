"""Ağ düğümlerinin yüksekliği ve koridor sıcaklıkları (Open-Meteo; anahtarsız).

Kullanım:  python scripts/fetch_terrain_climate.py [--year 2025]
* Yükseklik: Open-Meteo Elevation API (Copernicus DEM GLO-90). Her data/networks/*.json dosyasına
  düğüm sırasıyla (başlangıç, varış, istasyonlar) "elev_m" listesi eklenir.
* Sıcaklık: Open-Meteo Historical Weather API (ERA5), seçilen yılın günlük ortalama 2 m sıcaklığı.
  Her senaryo için başlangıç, varış ve rota ortasındaki istasyonun ortalamasından aylık ortalama
  data/climate/monthly_temp.csv dosyasına yazılır.
Veri: Open-Meteo (CC BY 4.0); Copernicus DEM ve ERA5 (Copernicus Climate Change Service).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import pandas as pd

UA = {"User-Agent": "yolenerji-bitirme/0.3 (akademik)"}


def get_json(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print("yeniden deneniyor:", e)
            time.sleep(5 * (k + 1))


def elevations(points):
    out = []
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        q = urllib.parse.urlencode({"latitude": ",".join(f"{a:.5f}" for a, _ in chunk),
                                    "longitude": ",".join(f"{b:.5f}" for _, b in chunk)})
        out += get_json(f"https://api.open-meteo.com/v1/elevation?{q}")["elevation"]
        time.sleep(1.0)
    if len(out) != len(points):
        raise RuntimeError("Yükseklik sayısı nokta sayısıyla uyuşmuyor")
    return [float(x) for x in out]


def daily_temp(lat, lon, year):
    q = urllib.parse.urlencode({"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "start_date": f"{year}-01-01",
                                "end_date": f"{year}-12-31", "daily": "temperature_2m_mean", "timezone": "Europe/Istanbul"})
    d = get_json(f"https://archive-api.open-meteo.com/v1/archive?{q}")["daily"]
    time.sleep(1.0)
    return pd.Series(d["temperature_2m_mean"], index=pd.to_datetime(d["time"]), dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    a = ap.parse_args()
    rows = []
    for f in sorted(Path("data/networks").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        pts = [tuple(d["origin"]), tuple(d["dest"])] + [(s["lat"], s["lon"]) for s in d["stations"]]
        d["elev_m"] = elevations(pts)
        d.setdefault("meta", {})["elevation"] = {"source": "Open-Meteo Elevation API (Copernicus DEM GLO-90)",
                                                 "fetched_at": datetime.now(timezone.utc).isoformat()}
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f.stem, "yükseklik:", round(min(d["elev_m"])), "–", round(max(d["elev_m"])), "m")
        # rota ortası: başlangıca ve varışa uzaklıkları en dengeli istasyon
        km = d["km"]
        mid = min(range(2, len(pts)), key=lambda i: abs(km[0][i] - km[i][1])) if len(pts) > 2 else 0
        series = [daily_temp(*p, a.year) for p in (pts[0], pts[1], pts[mid])]
        temp = pd.concat(series, axis=1).mean(axis=1)
        for m, v in temp.groupby(temp.index.month).mean().items():
            rows.append({"scenario": f.stem, "year": a.year, "month": int(m), "temp_c": round(float(v), 2)})
    out = Path("data/climate")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "monthly_temp.csv", index=False)
    (out / "monthly_temp.manifest.json").write_text(json.dumps({
        "source": "Open-Meteo Historical Weather API (ERA5), temperature_2m_mean", "year": a.year,
        "points": "başlangıç, varış, rota ortası istasyon (ortalama)", "license": "CC BY 4.0",
        "fetched_at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).pivot(index="month", columns="scenario", values="temp_c"))


if __name__ == "__main__":
    main()
