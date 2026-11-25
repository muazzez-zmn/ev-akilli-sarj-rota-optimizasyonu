"""OpenStreetMap (Overpass API) → data/stations/osm_TR_<tarih>.csv + manifest (issue #2, #3).

Kullanım:  python scripts/fetch_osm.py
Anahtar gerekmez. Overpass kamu sunucularının kullanım kurallarına uyulur (tek sorgu, zaman aşımı,
User-Agent). Veri © OpenStreetMap katkıcıları, ODbL lisansı; türetilen tablolarda atıf korunur.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.stations import normalize_osm  # noqa: E402

ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
QUERY = """[out:json][timeout:300];
area["ISO3166-1"="TR"][admin_level=2]->.tr;
(node["amenity"="charging_station"](area.tr);
 way["amenity"="charging_station"](area.tr););
out center meta;"""


def fetch():
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    last = None
    for url in ENDPOINTS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=body, headers={"User-Agent": "yolenerji-bitirme/0.1 (akademik)"})
                with urllib.request.urlopen(req, timeout=360) as r:
                    return url, json.load(r)
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"{url} deneme {attempt + 1}: {e}")
                time.sleep(15 * (attempt + 1))
    raise SystemExit(f"Overpass erişilemedi: {last}")


def main():
    out = Path("data/stations")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    url, data = fetch()
    elements = data.get("elements", [])
    raw = out / f"osm_TR_{stamp:%Y%m%d}.json"
    raw.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    table, report = normalize_osm(elements, fetched_at=stamp)
    csv = out / f"osm_TR_{stamp:%Y%m%d}.csv"
    table.to_csv(csv, index=False)
    manifest = {
        "source": "OpenStreetMap (Overpass API)", "endpoint": url, "query": QUERY,
        "osm_base": (data.get("osm3s") or {}).get("timestamp_osm_base"),
        "fetched_at": stamp.isoformat(), "raw_records": len(elements), "kept": len(table),
        "dc_stations": int(table.dc.sum()), "quality": report,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (raw, csv)},
        "license": "© OpenStreetMap katkıcıları, ODbL 1.0 — https://www.openstreetmap.org/copyright",
    }
    (out / f"osm_TR_{stamp:%Y%m%d}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("raw_records", "kept", "dc_stations", "quality")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
