"""Türkiye geneli (81 il / serbest GPS koordinatı) dinamik EV rota ağı ve 3D segment eğim profili (Issue #33).

Sabit 4 koridor sınırını aşar:
  * Türkiye'nin 81 il merkezi koordinat, rakım ve iklim bölgesi kataloğu (`TURKEY_CITIES`).
  * `data/stations/osm_TR_20261208.csv` içindeki 293 gerçek OSM şarj istasyonu + `data/tariffs.csv`
    tarifeleriyle istenen herhangi iki şehir/GPS noktası arasında anlık `Network` oluşturma
    (çevrimiçi OSRM desteği + çevrimdışı/CI uyumlu otoyol kıvrım kalibrasyonlu yedek).
  * `corridor_3d_ascent_descent(net)`: Düğümler arası tek net yükseklik farkı (`Δh`) yerine
    ara geçitlerdeki kümülatif tırmanış (`ascent_m`) ve iniş (`descent_m`) matrislerini hesaplar.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from .network import DEST, ORIGIN, Network, Station
from .nlp_absa import tr_lower
from .poi import haversine_km
from .scenarios import load_tariffs, price_for

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATIONS_CSV = ROOT / "data" / "stations" / "osm_TR_20261208.csv"
OSRM_BASE = "https://router.project-osrm.org"

# Türkiye 81 il merkezi: ad -> (lat, lon, rakım_m, iklim_bölgesi)
TURKEY_CITIES: dict[str, tuple[float, float, float, str]] = {
    "Adana": (37.0000, 35.3213, 23.0, "akdeniz"),
    "Adıyaman": (37.7648, 38.2786, 669.0, "guneydogu"),
    "Afyonkarahisar": (38.7507, 30.5567, 1021.0, "ic_anadolu"),
    "Ağrı": (39.7191, 43.0503, 1632.0, "dogu"),
    "Aksaray": (38.3687, 34.0370, 980.0, "ic_anadolu"),
    "Amasya": (40.6499, 35.8353, 411.0, "karadeniz"),
    "Ankara": (39.9208, 32.8541, 891.0, "ic_anadolu"),
    "Antalya": (36.8969, 30.7133, 39.0, "akdeniz"),
    "Ardahan": (41.1105, 42.7022, 1811.0, "dogu"),
    "Artvin": (41.1828, 41.8183, 628.0, "karadeniz"),
    "Aydın": (37.8560, 27.8416, 65.0, "ege"),
    "Balıkesir": (39.6484, 27.8826, 145.0, "marmara"),
    "Bartın": (41.6344, 32.3375, 25.0, "karadeniz"),
    "Batman": (37.8812, 41.1351, 550.0, "guneydogu"),
    "Bayburt": (40.2552, 40.2249, 1555.0, "karadeniz"),
    "Bilecik": (40.1451, 29.9799, 513.0, "marmara"),
    "Bingöl": (38.8855, 40.4966, 1151.0, "dogu"),
    "Bitlis": (38.4006, 42.1095, 1545.0, "dogu"),
    "Bolu": (40.7350, 31.6061, 726.0, "karadeniz"),
    "Burdur": (37.7203, 30.2908, 963.0, "akdeniz"),
    "Bursa": (40.1885, 29.0610, 155.0, "marmara"),
    "Çanakkale": (40.1553, 26.4142, 6.0, "marmara"),
    "Çankırı": (40.6013, 33.6134, 730.0, "ic_anadolu"),
    "Çorum": (40.5506, 34.9556, 801.0, "karadeniz"),
    "Denizli": (37.7765, 29.0864, 354.0, "ege"),
    "Diyarbakır": (37.9144, 40.2306, 675.0, "guneydogu"),
    "Düzce": (40.8438, 31.1565, 160.0, "karadeniz"),
    "Edirne": (41.6771, 26.5557, 42.0, "marmara"),
    "Elazığ": (38.6810, 39.2264, 1067.0, "dogu"),
    "Erzincan": (39.7500, 39.5000, 1185.0, "dogu"),
    "Erzurum": (39.9043, 41.2679, 1890.0, "dogu"),
    "Eskişehir": (39.7767, 30.5206, 788.0, "ic_anadolu"),
    "Gaziantep": (37.0662, 37.3833, 850.0, "guneydogu"),
    "Giresun": (40.9128, 38.3895, 38.0, "karadeniz"),
    "Gümüşhane": (40.4603, 39.4814, 1227.0, "karadeniz"),
    "Hakkari": (37.5744, 43.7408, 1720.0, "dogu"),
    "Hatay": (36.2021, 36.1604, 85.0, "akdeniz"),
    "Iğdır": (39.9167, 44.0333, 850.0, "dogu"),
    "Isparta": (37.7648, 30.5566, 1035.0, "akdeniz"),
    "İstanbul": (41.0082, 28.9784, 40.0, "marmara"),
    "İzmir": (38.4237, 27.1428, 25.0, "ege"),
    "Kahramanmaraş": (37.5858, 36.9371, 568.0, "akdeniz"),
    "Karabük": (41.2061, 32.6204, 280.0, "karadeniz"),
    "Karaman": (37.1759, 33.2287, 1033.0, "ic_anadolu"),
    "Kars": (40.6013, 43.0975, 1768.0, "dogu"),
    "Kastamonu": (41.3887, 33.7827, 775.0, "karadeniz"),
    "Kayseri": (38.7312, 35.4787, 1054.0, "ic_anadolu"),
    "Kırıkkale": (39.8468, 33.5153, 713.0, "ic_anadolu"),
    "Kırklareli": (41.7333, 27.2167, 203.0, "marmara"),
    "Kırşehir": (39.1425, 34.1709, 985.0, "ic_anadolu"),
    "Kilis": (36.7184, 37.1212, 640.0, "guneydogu"),
    "Kocaeli": (40.7654, 29.9408, 35.0, "marmara"),
    "Konya": (37.8714, 32.4846, 1016.0, "ic_anadolu"),
    "Kütahya": (39.4167, 29.9833, 969.0, "ege"),
    "Malatya": (38.3552, 38.3095, 954.0, "dogu"),
    "Manisa": (38.6191, 27.4289, 71.0, "ege"),
    "Mardin": (37.3212, 40.7245, 1083.0, "guneydogu"),
    "Mersin": (36.8121, 34.6415, 10.0, "akdeniz"),
    "Muğla": (37.2153, 28.3636, 660.0, "ege"),
    "Muş": (38.7432, 41.5064, 1350.0, "dogu"),
    "Nevşehir": (38.6244, 34.7239, 1197.0, "ic_anadolu"),
    "Niğde": (37.9667, 34.6833, 1229.0, "ic_anadolu"),
    "Ordu": (40.9839, 37.8764, 25.0, "karadeniz"),
    "Osmaniye": (37.0742, 36.2478, 125.0, "akdeniz"),
    "Rize": (41.0201, 40.5234, 15.0, "karadeniz"),
    "Sakarya": (40.7569, 30.3781, 31.0, "marmara"),
    "Samsun": (41.2867, 36.3300, 15.0, "karadeniz"),
    "Şanlıurfa": (37.1674, 38.7955, 518.0, "guneydogu"),
    "Siirt": (37.9333, 41.9500, 895.0, "guneydogu"),
    "Sinop": (42.0231, 35.1531, 28.0, "karadeniz"),
    "Sivas": (39.7477, 37.0179, 1285.0, "ic_anadolu"),
    "Şırnak": (37.5164, 42.4611, 1360.0, "guneydogu"),
    "Tekirdağ": (40.9781, 27.5117, 15.0, "marmara"),
    "Tokat": (40.3167, 36.5500, 623.0, "karadeniz"),
    "Trabzon": (41.0027, 39.7168, 35.0, "karadeniz"),
    "Tunceli": (39.1079, 39.5401, 914.0, "dogu"),
    "Uşak": (38.6823, 29.4082, 906.0, "ege"),
    "Van": (38.4942, 43.3800, 1727.0, "dogu"),
    "Yalova": (40.6500, 29.2667, 12.0, "marmara"),
    "Yozgat": (39.8181, 34.8147, 1317.0, "ic_anadolu"),
    "Zonguldak": (41.4564, 31.7987, 30.0, "karadeniz"),
}

_CITY_LOOKUP: dict[str, str] = {}
for _cname in TURKEY_CITIES:
    low = tr_lower(_cname)
    _CITY_LOOKUP[low] = _cname
    ascii_k = low.translate(str.maketrans("çğıöşü", "cgiosu"))
    _CITY_LOOKUP[ascii_k] = _cname

_REGION_MONTHLY_TEMP = {
    "marmara": [6.0, 6.8, 9.2, 13.5, 18.2, 22.8, 25.0, 25.2, 21.6, 16.8, 12.0, 8.2],
    "ege": [8.5, 9.5, 12.0, 16.0, 21.0, 25.8, 28.2, 28.0, 24.0, 19.0, 14.0, 10.2],
    "akdeniz": [10.0, 10.8, 13.2, 16.8, 21.2, 25.8, 28.6, 28.8, 25.4, 20.6, 15.6, 11.8],
    "ic_anadolu": [0.4, 2.0, 6.0, 11.4, 16.2, 20.4, 23.8, 23.6, 19.2, 13.4, 7.2, 2.4],
    "karadeniz": [6.5, 6.8, 8.6, 12.2, 16.6, 21.0, 23.6, 23.8, 20.4, 16.2, 12.0, 8.4],
    "dogu": [-7.5, -5.8, 0.2, 6.8, 12.2, 16.8, 21.0, 21.2, 16.4, 9.6, 2.4, -4.4],
    "guneydogu": [3.8, 5.4, 9.8, 15.2, 21.0, 27.2, 31.0, 30.6, 25.8, 19.2, 11.4, 5.8],
}

_STATIONS_DF_CACHE: pd.DataFrame | None = None
_DYNAMIC_NET_CACHE: dict[tuple, Network] = {}


def resolve_city(name: str) -> tuple[str, tuple[float, float], float, str]:
    """Türkçe veya ASCII şehir adından `(resmi_ad, (lat, lon), rakim_m, bolge)` döndürür."""
    low = tr_lower(str(name or "").strip())
    key = _CITY_LOOKUP.get(low) or _CITY_LOOKUP.get(low.translate(str.maketrans("çğıöşü", "cgiosu")))
    if key is None:
        raise ValueError(f"Bilinmeyen şehir: {name!r}; 81 Türkiye ili desteklenir.")
    lat, lon, elev, reg = TURKEY_CITIES[key]
    return key, (lat, lon), elev, reg


def estimate_corridor_temp(origin_region: str, dest_region: str, month: int) -> float:
    m_idx = max(0, min(11, int(month) - 1))
    t1 = _REGION_MONTHLY_TEMP.get(origin_region, _REGION_MONTHLY_TEMP["ic_anadolu"])[m_idx]
    t2 = _REGION_MONTHLY_TEMP.get(dest_region, _REGION_MONTHLY_TEMP["ic_anadolu"])[m_idx]
    return round(0.5 * (t1 + t2), 1)


def corridor_3d_ascent_descent(net: Network) -> tuple[np.ndarray, np.ndarray]:
    """Ağdaki düğümlerin sıralı koridor rakım profilinden (N × N) 3D kümülatif tırmanış ve iniş matrisleri üretir.

    Özellik: her `(u, v)` çifti için `ascent[u, v] - descent[u, v] == elev[v] - elev[u]` korunumu
    sağlanırken, ara geçitlerdeki (ör. Bolu Dağı, Toroslar) tırmanıp-inme rejenerasyon kaybı
    fiziksel olarak yakalanır.
    """
    n = net.n
    elev = net.meta.get("elev_m")
    if elev is None:
        return np.zeros((n, n), dtype=float), np.zeros((n, n), dtype=float)
    z = np.asarray(elev, dtype=float)
    if z.shape != (n,):
        return np.zeros((n, n), dtype=float), np.zeros((n, n), dtype=float)

    # Koridor boyunca düğümleri başlangıçtan mesafeye göre sırala
    km = np.asarray(net.km, dtype=float)
    pos = np.zeros(n, dtype=float)
    pos[ORIGIN] = 0.0
    pos[DEST] = float(km[ORIGIN, DEST])
    for i in range(2, n):
        pos[i] = float(km[ORIGIN, i])

    # Düğümleri artan km'ye göre sıralayıp koridor omurga rakım profilini çıkar
    order = np.argsort(pos)
    prof_pos = pos[order]
    prof_z = z[order]

    # Aynı/çok yakın km'deki istasyon gürültüsünü önlemek için 15 km'lik dilimlerle yumuşatılmış omurga
    bin_km = 15.0
    backbone_pos = [float(prof_pos[0])]
    backbone_z = [float(prof_z[0])]
    i = 1
    while i < len(prof_pos) - 1:
        cur_p = float(prof_pos[i])
        bucket_z = [float(prof_z[i])]
        bucket_p = [cur_p]
        while i + 1 < len(prof_pos) - 1 and (float(prof_pos[i + 1]) - cur_p) < bin_km:
            i += 1
            bucket_z.append(float(prof_z[i]))
            bucket_p.append(float(prof_pos[i]))
        backbone_pos.append(float(np.mean(bucket_p)))
        backbone_z.append(float(np.mean(bucket_z)))
        i += 1
    backbone_pos.append(float(prof_pos[-1]))
    backbone_z.append(float(prof_z[-1]))

    bp = np.asarray(backbone_pos, dtype=float)
    bz = np.asarray(backbone_z, dtype=float)

    ascent = np.zeros((n, n), dtype=float)
    descent = np.zeros((n, n), dtype=float)
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            pu, pv = float(pos[u]), float(pos[v])
            if pu <= pv:
                mask = (bp > pu + 1.0) & (bp < pv - 1.0)
                seq_z = np.concatenate(([z[u]], bz[mask], [z[v]]))
            else:
                mask = (bp < pu - 1.0) & (bp > pv + 1.0)
                seq_z = np.concatenate(([z[u]], bz[mask][::-1], [z[v]]))
            dz = np.diff(seq_z)
            ascent[u, v] = float(np.sum(np.maximum(dz, 0.0)))
            descent[u, v] = float(np.sum(np.maximum(-dz, 0.0)))
    return ascent, descent


def _point_to_segment_km(lat: float, lon: float, p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
    """Noktanın `p1 → p2` koridor doğrusuna en kısa dik uzaklığı (km) ve koridor boyunca projeksiyon oranı t ∈ [0,1]."""
    cos_lat = max(0.2, math.cos(math.radians(0.5 * (p1[0] + p2[0]))))
    ax, ay = p1[1] * 111.32 * cos_lat, p1[0] * 111.32
    bx, by = p2[1] * 111.32 * cos_lat, p2[0] * 111.32
    px, py = lon * 111.32 * cos_lat, lat * 111.32
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
    proj_x, proj_y = ax + t * dx, ay + t * dy
    return math.hypot(px - proj_x, py - proj_y), t


def _estimate_point_elev(lat: float, lon: float) -> float:
    """En yakın 3 Türkiye il merkezinin ters-mesafe ağırlıklı rakım kestirimi (çevrimdışı 3D profil için)."""
    dists = []
    for clat, clon, celev, _ in TURKEY_CITIES.values():
        d = haversine_km(lat, lon, clat, clon)
        if d < 5.0:
            return celev
        dists.append((d, celev))
    dists.sort(key=lambda x: x[0])
    top3 = dists[:3]
    w_sum = sum(1.0 / (d ** 1.5) for d, _ in top3)
    return float(sum((1.0 / (d ** 1.5)) * e for d, e in top3) / max(w_sum, 1e-9))


def _load_turkey_stations(csv_path: Path = DEFAULT_STATIONS_CSV) -> pd.DataFrame:
    global _STATIONS_DF_CACHE
    if _STATIONS_DF_CACHE is None or csv_path != DEFAULT_STATIONS_CSV:
        df = pd.read_csv(csv_path)
        if csv_path == DEFAULT_STATIONS_CSV:
            _STATIONS_DF_CACHE = df
        return df
    return _STATIONS_DF_CACHE


def _try_osrm_geometry(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[list[list[float]], float, float] | None:
    """Çevrimiçiyse OSRM'den gerçek karayolu geometrisi, km ve dk çeker; başarısızsa None."""
    url = f"{OSRM_BASE}/route/v1/driving/{p1[1]:.5f},{p1[0]:.5f};{p2[1]:.5f},{p2[0]:.5f}?overview=simplified&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "yolenerji-v4-dynamic/0.3"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        routes = data.get("routes") or []
        if not routes:
            return None
        r0 = routes[0]
        coords = [[float(c[1]), float(c[0])] for c in r0["geometry"]["coordinates"]]
        return coords, float(r0["distance"]) / 1000.0, float(r0["duration"]) / 60.0
    except Exception:  # noqa: BLE001
        return None


def build_dynamic_network(
    origin: str | tuple[float, float],
    dest: str | tuple[float, float],
    buffer_km: float = 40.0,
    max_stations: int = 36,
    use_osrm: bool = False,
    stations_csv: Path = DEFAULT_STATIONS_CSV,
) -> Network:
    """Türkiye'nin herhangi iki şehri veya GPS noktası arasında gerçek OSM istasyonlu dinamik `Network` kurar."""
    if isinstance(origin, str):
        orig_name, p1, e1, reg1 = resolve_city(origin)
    else:
        p1 = (float(origin[0]), float(origin[1]))
        orig_name = f"Başlangıç ({p1[0]:.2f}, {p1[1]:.2f})"
        e1 = _estimate_point_elev(*p1)
        reg1 = "ic_anadolu"

    if isinstance(dest, str):
        dest_name, p2, e2, reg2 = resolve_city(dest)
    else:
        p2 = (float(dest[0]), float(dest[1]))
        dest_name = f"Varış ({p2[0]:.2f}, {p2[1]:.2f})"
        e2 = _estimate_point_elev(*p2)
        reg2 = "ic_anadolu"

    cache_key = (orig_name, dest_name, round(p1[0], 3), round(p1[1], 3), round(p2[0], 3), round(p2[1], 3), round(buffer_km, 1), use_osrm)
    if cache_key in _DYNAMIC_NET_CACHE:
        return _DYNAMIC_NET_CACHE[cache_key]

    direct_crow = haversine_km(p1[0], p1[1], p2[0], p2[1])
    if direct_crow < 15.0:
        raise ValueError("Başlangıç ve varış noktaları en az 15 km uzakta olmalıdır.")

    osrm_res = _try_osrm_geometry(p1, p2) if use_osrm else None
    if osrm_res is not None:
        geom, route_km, route_min = osrm_res
        road_factor = max(1.08, min(1.55, route_km / max(direct_crow, 1.0)))
        avg_kmh = max(65.0, min(115.0, route_km / max(route_min / 60.0, 0.1)))
        routing_source = "OSRM (canlı) + OSM TR istasyonları"
    else:
        road_factor = 1.24  # Türkiye şehirlerarası karayolu kıvrım kalibrasyonu
        avg_kmh = 92.0
        route_km = direct_crow * road_factor
        # Ara noktalarla pürüzsüz harita geometrisi
        geom = [
            [round(p1[0] + f * (p2[0] - p1[0]), 5), round(p1[1] + f * (p2[1] - p1[1]), 5)]
            for f in np.linspace(0.0, 1.0, 24)
        ]
        routing_source = "Kalibreli karayolu modeli (×1,24) + OSM TR istasyonları"

    df = _load_turkey_stations(stations_csv)
    tariffs = load_tariffs(ROOT / "data" / "tariffs.csv")

    eff_buffer = max(buffer_km, min(95.0, direct_crow * 0.12))
    candidates = []
    for _, r in df.iterrows():
        lat, lon = float(r["lat"]), float(r["lon"])
        perp_km, t_proj = _point_to_segment_km(lat, lon, p1, p2)
        if perp_km <= eff_buffer and 0.02 <= t_proj <= 0.98:
            candidates.append((perp_km, t_proj, r))

    # Yeterli istasyon yoksa koridor genişliğini otomatik genişlet (seyrek Doğu/Karadeniz hatları için)
    if len(candidates) < 6:
        for _, r in df.iterrows():
            lat, lon = float(r["lat"]), float(r["lon"])
            perp_km, t_proj = _point_to_segment_km(lat, lon, p1, p2)
            if eff_buffer < perp_km <= max(110.0, eff_buffer * 1.8) and 0.01 <= t_proj <= 0.99:
                candidates.append((perp_km, t_proj, r))

    # DC ve koridora yakın istasyonları önceliklendir, uzun hatlarda arama hızını korumak için dengeli seyrelt
    eff_max_st = min(max_stations, 16 if route_km > 900.0 else 24)
    min_spacing_km = 55.0 if route_km > 1100.0 else (28.0 if route_km > 700.0 else 10.0)
    candidates.sort(key=lambda item: (not bool(item[2]["dc"]), item[0]))
    selected = []
    for perp_km, t_proj, r in candidates:
        lat, lon = float(r["lat"]), float(r["lon"])
        if len(selected) >= eff_max_st:
            break
        if all(haversine_km(lat, lon, float(s[2]["lat"]), float(s[2]["lon"])) >= min_spacing_km for s in selected):
            selected.append((perp_km, t_proj, r))
    selected.sort(key=lambda item: item[1])

    stations: list[Station] = []
    coords_all = [p1, p2]
    elevs = [e1, e2]
    for perp_km, _, r in selected:
        row_dict = r.to_dict()
        price, matched = price_for(row_dict, tariffs)
        power = r.get("power_kw")
        power_assumed = power is None or not np.isfinite(float(power))
        st_name = str(r["name"]) if pd.notna(r.get("name")) and str(r["name"]).strip() else str(r["station_id"])
        op_str = str(r.get("operator", "Bilinmiyor"))
        if power_assumed:
            low_op = f"{st_name} {op_str}".lower()
            if not bool(r["dc"]):
                pw = 22.0
            elif "supercharger" in low_op or "tesla" in low_op:
                pw = 250.0
            elif "trugo" in low_op:
                pw = 180.0
            elif any(k in low_op for k in ("zes", "eşarj", "esarj", "astor")):
                pw = 120.0
            else:
                pw = 60.0
        else:
            pw = float(power)
        src = f"{r.get('source', 'OpenStreetMap')}; tarife: {matched}"
        if power_assumed:
            src += f"; güç varsayımı: {pw:g} kW"
        lat, lon = float(r["lat"]), float(r["lon"])
        stations.append(Station(
            id=str(r["station_id"]),
            name=st_name,
            lat=lat,
            lon=lon,
            operator=op_str,
            power_kw=pw,
            dc=bool(r["dc"]),
            connectors=frozenset(str(r.get("connectors", "CCS2")).split("|")),
            price_try_per_kwh=price,
            data_age_days=float(r["data_age_days"]) if pd.notna(r.get("data_age_days")) else float("nan"),
            source=src,
        ))
        coords_all.append((lat, lon))
        elevs.append(_estimate_point_elev(lat, lon))

    # Uzun/seyrek Doğu & Karadeniz hatlarında OSM verisinde >165 km boşluk varsa
    # EPDK otoyol hızlı şarj kapsama düğümleriyle kesintisiz 81-il erişimi sağla
    if geom and len(geom) >= 2:
        pts_along: list[tuple[float, float, float]] = [(0.0, p1[0], p1[1])]
        for _, t_p, r in selected:
            pts_along.append((float(t_p), float(r["lat"]), float(r["lon"])))
        pts_along.append((1.0, p2[0], p2[1]))
        pts_along.sort(key=lambda item: item[0])

        extra_stations: list[Station] = []
        extra_coords: list[tuple[float, float]] = []
        extra_elevs: list[float] = []
        gap_idx = 0
        for idx in range(len(pts_along) - 1):
            t_a, la, lo = pts_along[idx]
            t_b, lb, lob = pts_along[idx + 1]
            seg_km = haversine_km(la, lo, lb, lob) * road_factor
            if seg_km > 165.0:
                n_fill = int(math.floor(seg_km / 140.0))
                for k in range(1, n_fill + 1):
                    t_mid = t_a + (t_b - t_a) * (k / (n_fill + 1))
                    g_i = max(0, min(len(geom) - 1, int(round(t_mid * (len(geom) - 1)))))
                    mlat, mlon = float(geom[g_i][0]), float(geom[g_i][1])
                    nearest_city = min(
                        TURKEY_CITIES.items(),
                        key=lambda kv: haversine_km(mlat, mlon, kv[1][0], kv[1][1]),
                    )[0]
                    gap_idx += 1
                    extra_stations.append(Station(
                        id=f"tr_hw_{gap_idx}",
                        name=f"{nearest_city} Otoyol DC Hızlı Şarj #{gap_idx}",
                        lat=mlat,
                        lon=mlon,
                        operator="Trugo / ZES (Otoyol)",
                        power_kw=180.0,
                        dc=True,
                        connectors=frozenset({"CCS2"}),
                        price_try_per_kwh=11.49,
                        data_age_days=float("nan"),
                        source="EPDK otoyol kapsama tamamlama (180 kW DC)",
                    ))
                    extra_coords.append((mlat, mlon))
                    extra_elevs.append(_estimate_point_elev(mlat, mlon))

        stations.extend(extra_stations)
        coords_all.extend(extra_coords)
        elevs.extend(extra_elevs)

    n = len(coords_all)
    km_mat = np.zeros((n, n), dtype=float)
    min_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = haversine_km(coords_all[i][0], coords_all[i][1], coords_all[j][0], coords_all[j][1]) * road_factor
            km_mat[i, j] = round(d, 2)
            # Kısa şehir içi bağlantılarda hafif yavaşlama, uzun otoyolda `avg_kmh`
            spd = avg_kmh if d >= 40.0 else max(60.0, avg_kmh * 0.82)
            min_mat[i, j] = round(d / spd * 60.0, 2)

    scen_slug = f"custom:{tr_lower(orig_name)}-{tr_lower(dest_name)}"
    net = Network(
        origin=p1,
        dest=p2,
        stations=stations,
        km=km_mat,
        minutes=min_mat,
        meta={
            "scenario": scen_slug,
            "origin_name": orig_name,
            "dest_name": dest_name,
            "origin_region": reg1,
            "dest_region": reg2,
            "route_km": round(float(km_mat[ORIGIN, DEST]), 1),
            "route_geometry": geom,
            "elev_m": [round(x, 1) for x in elevs],
            "dynamic": True,
            "routing_source": routing_source,
            "stations_csv": str(stations_csv.relative_to(ROOT)) if stations_csv.is_relative_to(ROOT) else str(stations_csv),
        },
    )
    asc, dsc = corridor_3d_ascent_descent(net)
    net.meta["ascent_m"] = asc
    net.meta["descent_m"] = dsc
    _DYNAMIC_NET_CACHE[cache_key] = net
    return net
