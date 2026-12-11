"""OpenStreetMap Overpass API'den koridor şarj istasyonları çevresindeki mekânları (POI) çeker (v4 #22).

Kullanım:
    python scripts/fetch_poi.py
    python scripts/fetch_poi.py --scenario ankara-antalya --radius-m 1500

Anahtar gerektirmez. Veri © OpenStreetMap katkıcıları, ODbL 1.0 lisansı.
Çıktılar `data/poi/<senaryo>_poi.json` ve `.manifest.json` olarak kaydedilir.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.poi import DEFAULT_POI_DIR, normalize_osm_poi, save_pois  # noqa: E402

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
NETWORK_DIR = Path(__file__).resolve().parents[1] / "data" / "networks"


def build_query(stations: list[dict], radius_m: int = 1500) -> str:
    """İstasyon koordinatlarının çevresindeki kafe, restoran, dinlenme ve turistik POI'ler."""
    # Yük azaltmak için DC istasyonlara öncelik ver, en fazla 40 odak noktası seç
    dc_first = sorted(stations, key=lambda s: (not s.get("dc", False), s.get("corridor_km", 99)))[:40]
    parts = []
    for s in dc_first:
        lat, lon = float(s["lat"]), float(s["lon"])
        parts.append(f'  nwr["amenity"~"^(restaurant|cafe|fast_food|bakery|fuel|services|rest_area)$"](around:{radius_m},{lat:.5f},{lon:.5f});')
        parts.append(f'  nwr["tourism"~"^(attraction|museum|viewpoint|picnic_site)$"](around:{radius_m},{lat:.5f},{lon:.5f});')
        parts.append(f'  nwr["shop"~"^(mall|supermarket)$"](around:{radius_m},{lat:.5f},{lon:.5f});')
    joined = "\n".join(parts)
    return f"[out:json][timeout:180];\n(\n{joined}\n);\nout center tags;"


def query_overpass(query: str) -> tuple[str, dict]:
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err = None
    for url in ENDPOINTS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=body, headers={"User-Agent": "yolenerji-v4-poi/0.1 (akademik)"})
                with urllib.request.urlopen(req, timeout=200) as resp:
                    return url, json.load(resp)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"{url} deneme {attempt + 1} hata: {exc}")
                time.sleep(10 * (attempt + 1))
    raise SystemExit(f"Overpass erişilemedi: {last_err}")


def fetch_for_scenario(scenario: str, radius_m: int = 1500, out_dir: Path = DEFAULT_POI_DIR) -> dict:
    net_path = NETWORK_DIR / f"{scenario}.json"
    if not net_path.exists():
        raise FileNotFoundError(f"Ağ dosyası bulunamadı: {net_path}")
    net_data = json.loads(net_path.read_text(encoding="utf-8"))
    query = build_query(net_data["stations"], radius_m=radius_m)
    stamp = datetime.now(timezone.utc)
    endpoint, data = query_overpass(query)

    seen = {}
    for el in data.get("elements", []):
        poi = normalize_osm_poi(el)
        if poi is not None and poi.poi_id not in seen:
            seen[poi.poi_id] = poi
    pois = list(seen.values())
    out_file = out_dir / f"{scenario}_poi.json"
    save_pois(
        pois,
        out_file,
        meta={
            "scenario": scenario,
            "fetched_at": stamp.isoformat(),
            "endpoint": endpoint,
            "radius_m": radius_m,
            "count": len(pois),
            "license": "© OpenStreetMap katkıcıları, ODbL 1.0",
        },
    )
    manifest = {
        "scenario": scenario,
        "source": "OpenStreetMap (Overpass API)",
        "endpoint": endpoint,
        "fetched_at": stamp.isoformat(),
        "radius_m": radius_m,
        "raw_elements": len(data.get("elements", [])),
        "kept_pois": len(pois),
        "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "license": "© OpenStreetMap katkıcıları, ODbL 1.0",
    }
    (out_dir / f"{scenario}_poi.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Koridor şarj istasyonları çevresindeki OSM POI verilerini çeker.")
    parser.add_argument("--scenario", default="all", help="Senaryo adı veya 'all'")
    parser.add_argument("--radius-m", type=int, default=1500, help="Arama yarıçapı (metre)")
    args = parser.parse_args()

    scenarios = sorted(p.stem for p in NETWORK_DIR.glob("*.json")) if args.scenario == "all" else [args.scenario]
    for idx, scen in enumerate(scenarios):
        print(f"[{idx + 1}/{len(scenarios)}] {scen} için OSM POI çekiliyor...")
        report = fetch_for_scenario(scen, radius_m=args.radius_m)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if idx + 1 < len(scenarios):
            time.sleep(5)


if __name__ == "__main__":
    main()
