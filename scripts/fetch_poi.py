"""OpenStreetMap Overpass API (+ OSM API v0.6 yedekli) koridor POI çekicisi (v4 #22).

Kullanım:
    python scripts/fetch_poi.py
    python scripts/fetch_poi.py --scenario ankara-antalya --radius-m 1200

Optimizasyonlar (GitHub Actions / Overpass kararlılığı için):
  * IPv4 zorlaması (Ubuntu bulut koşucularında IPv6 `[Errno 101]` hatasını önler).
  * Yakın istasyonların (2,5 km içi) kümelenmesi ve mekânsal B-tree indeksini kullanan
    hızlı sınırlayıcı kutu (`bbox`) + `nwr` + `out center;` sorguları.
  * `overpass.openstreetmap.fr` öncelikli çoklu Overpass sunucusu ve tüm Overpass
    sunucuları meşgulse resmî `api.openstreetmap.org/api/0.6/map.json` otomatik yedeği.

Anahtar gerektirmez. Veri © OpenStreetMap katkıcıları, ODbL 1.0 lisansı.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.poi import DEFAULT_POI_DIR, haversine_km, normalize_osm_poi, save_pois  # noqa: E402

ENDPOINTS = [
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OSM_MAP_API = "https://api.openstreetmap.org/api/0.6/map.json"
NETWORK_DIR = Path(__file__).resolve().parents[1] / "data" / "networks"
USER_AGENT = "yolenerji-v4-poi/0.3 (akademik; +https://github.com/muazzez-zmn/ev-akilli-sarj-rota-optimizasyonu)"

# GitHub Actions Ubuntu koşucularında IPv6 'Network is unreachable' hatasını önlemek için IPv4 tercih et
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo


def cluster_stations(stations: list[dict], min_sep_km: float = 2.5, max_clusters: int = 18) -> list[tuple[float, float]]:
    """Yakın şarj istasyonlarını birleştirerek Overpass sorgusunu küçük ve hızlı tutar."""
    ordered = sorted(stations, key=lambda s: (not s.get("dc", False), float(s.get("corridor_km", 99.0))))
    centers: list[tuple[float, float]] = []
    for s in ordered:
        lat, lon = float(s["lat"]), float(s["lon"])
        if all(haversine_km(lat, lon, clat, clon) >= min_sep_km for clat, clon in centers):
            centers.append((lat, lon))
            if len(centers) >= max_clusters:
                break
    return centers


def _bbox_for_point(lat: float, lon: float, radius_m: int) -> tuple[float, float, float, float]:
    """(lat, lon) merkezli `radius_m` yarıçaplı WGS84 sınırlayıcı kutusu: (south, west, north, east)."""
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    return (lat - dlat, lon - dlon, lat + dlat, lon + dlon)


def build_batch_query(centers: list[tuple[float, float]], radius_m: int = 1200) -> str:
    """Küçük bir koordinat grubu için mekânsal indeksli hızlı Overpass `bbox` sorgusu."""
    parts = []
    for lat, lon in centers:
        s, w, n, e = _bbox_for_point(lat, lon, radius_m)
        box = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
        parts.append(f'  nwr["amenity"~"^(restaurant|cafe|fast_food|bakery|fuel|services)$"]{box};')
        parts.append(f'  nwr["tourism"~"^(attraction|museum|viewpoint|picnic_site)$"]{box};')
        parts.append(f'  nwr["shop"~"^(mall|supermarket)$"]{box};')
    return "[out:json][timeout:30];\n(\n" + "\n".join(parts) + "\n);\nout center;"


def query_overpass(query: str) -> tuple[str, dict]:
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err = None
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    for url in ENDPOINTS:
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw.startswith("{"):
                snippet = raw[:120].replace("\n", " ")
                raise ValueError(f"JSON olmayan yanıt: {snippet!r}")
            return url, json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  {url} hata: {exc}", flush=True)
            time.sleep(1.5)
    raise RuntimeError(f"Overpass erişilemedi: {last_err}")


def query_osm_map_fallback(centers: list[tuple[float, float]], radius_m: int = 600) -> tuple[str, dict]:
    """Tüm Overpass sunucuları meşgulse resmî OSM API v0.6 map.json üzerinden yedek çekim yapar."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    all_elements: list[dict] = []
    capped_m = min(radius_m, 650)  # OSM 0.6 map API kutu boyut sınırına saygılı ol
    for lat, lon in centers:
        s, w, n, e = _bbox_for_point(lat, lon, capped_m)
        url = f"{OSM_MAP_API}?bbox={w:.5f},{s:.5f},{e:.5f},{n:.5f}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            elems = payload.get("elements", [])
            nodes = {el["id"]: (el["lat"], el["lon"]) for el in elems if el.get("type") == "node" and "lat" in el}
            for el in elems:
                if not el.get("tags"):
                    continue
                if el.get("type") == "node":
                    all_elements.append(el)
                elif el.get("type") == "way":
                    pts = [nodes[nid] for nid in (el.get("nodes") or []) if nid in nodes]
                    if pts:
                        el = dict(el)
                        el["center"] = {
                            "lat": sum(p[0] for p in pts) / len(pts),
                            "lon": sum(p[1] for p in pts) / len(pts),
                        }
                        all_elements.append(el)
            time.sleep(0.5)
        except Exception as exc:  # noqa: BLE001
            print(f"  OSM 0.6 yedek kutu hata ({lat:.3f},{lon:.3f}): {exc}", flush=True)
    return OSM_MAP_API, {"elements": all_elements}


def fetch_for_scenario(scenario: str, radius_m: int = 1200, out_dir: Path = DEFAULT_POI_DIR, batch_size: int = 6) -> dict:
    net_path = NETWORK_DIR / f"{scenario}.json"
    if not net_path.exists():
        raise FileNotFoundError(f"Ağ dosyası bulunamadı: {net_path}")
    net_data = json.loads(net_path.read_text(encoding="utf-8"))
    centers = cluster_stations(net_data["stations"])
    stamp = datetime.now(timezone.utc)

    seen = {}
    raw_total = 0
    used_endpoint = ENDPOINTS[0]
    for i in range(0, len(centers), batch_size):
        batch = centers[i: i + batch_size]
        q = build_batch_query(batch, radius_m=radius_m)
        try:
            endpoint, data = query_overpass(q)
        except RuntimeError:
            print("  Overpass yedekleri yanıt vermedi; OSM API v0.6 yedeğine geçiliyor...", flush=True)
            endpoint, data = query_osm_map_fallback(batch, radius_m=radius_m)
        used_endpoint = endpoint
        elements = data.get("elements", [])
        raw_total += len(elements)
        for el in elements:
            poi = normalize_osm_poi(el)
            if poi is not None and poi.poi_id not in seen:
                seen[poi.poi_id] = poi
        if i + batch_size < len(centers):
            time.sleep(3.0)

    pois = list(seen.values())
    out_file = out_dir / f"{scenario}_poi.json"
    save_pois(
        pois,
        out_file,
        meta={
            "scenario": scenario,
            "fetched_at": stamp.isoformat(),
            "endpoint": used_endpoint,
            "radius_m": radius_m,
            "clusters_queried": len(centers),
            "count": len(pois),
            "license": "© OpenStreetMap katkıcıları, ODbL 1.0",
        },
    )
    manifest = {
        "scenario": scenario,
        "source": "OpenStreetMap (Overpass API)",
        "endpoint": used_endpoint,
        "fetched_at": stamp.isoformat(),
        "radius_m": radius_m,
        "clusters_queried": len(centers),
        "raw_elements": raw_total,
        "kept_pois": len(pois),
        "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "license": "© OpenStreetMap katkıcıları, ODbL 1.0",
    }
    (out_dir / f"{scenario}_poi.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Koridor şarj istasyonları çevresindeki OSM POI verilerini çeker.")
    parser.add_argument("--scenario", default="all", help="Senaryo adı veya 'all'")
    parser.add_argument("--radius-m", type=int, default=1200, help="Arama yarıçapı (metre)")
    args = parser.parse_args()

    scenarios = sorted(p.stem for p in NETWORK_DIR.glob("*.json")) if args.scenario == "all" else [args.scenario]
    for idx, scen in enumerate(scenarios):
        print(f"[{idx + 1}/{len(scenarios)}] {scen} için OSM POI çekiliyor...", flush=True)
        report = fetch_for_scenario(scen, radius_m=args.radius_m)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if idx + 1 < len(scenarios):
            time.sleep(1.5)


if __name__ == "__main__":
    main()
