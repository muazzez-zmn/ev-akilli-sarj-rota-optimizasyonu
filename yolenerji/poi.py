"""İstasyon çevresi mekân (POI) veri modeli, OSM normalizasyonu ve Türkçe yorum yükleyici (v4 #22).

Veri kaynakları:
  1. Gerçek OpenStreetMap mekânları: `scripts/fetch_poi.py` tarafından Overpass API'den çekilip
     `data/poi/<senaryo>_poi.json` dosyalarına kaydedilir (ODbL atıflı).
  2. Açık kaynak Türkçe Turizm ABSA veri seti yükleyicisi:
     `salurumut/Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism` CSV/TSV dosyaları.
  3. Çevrimdışı / sentetik test yedeği: Gerçek POI dosyası henüz çekilmemişse, istasyonun
     konumu ve adına dayalı kararlı (deterministik) Türkiye otoyol tesisi/mekân kataloğu üretir
     ve kaynağı açıkça `katalog-sentez` olarak etiketler.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import pandas as pd

POI_CATEGORIES = ("yemek", "kahve", "dinlenme", "turizm", "alisveris")

DEFAULT_DURATION_MIN = {
    "dinlenme": 15,
    "kahve": 20,
    "yemek": 35,
    "alisveris": 40,
    "turizm": 50,
}

OSM_TAG_TO_CATEGORY = {
    "restaurant": "yemek",
    "fast_food": "yemek",
    "food_court": "yemek",
    "cafe": "kahve",
    "bakery": "kahve",
    "fuel": "dinlenme",
    "services": "dinlenme",
    "rest_area": "dinlenme",
    "toilets": "dinlenme",
    "attraction": "turizm",
    "museum": "turizm",
    "viewpoint": "turizm",
    "park": "turizm",
    "picnic_site": "turizm",
    "castle": "turizm",
    "ruins": "turizm",
    "mall": "alisveris",
    "supermarket": "alisveris",
    "department_store": "alisveris",
    "marketplace": "alisveris",
}

DEFAULT_POI_DIR = Path(__file__).resolve().parents[1] / "data" / "poi"


@dataclass(frozen=True)
class POI:
    """Bir şarj istasyonu çevresindeki mola/turizm noktası."""

    poi_id: str
    name: str
    category: str
    lat: float
    lon: float
    typical_min: int = 25
    open_24h: bool = False
    open_hour: float = 8.0
    close_hour: float = 23.0
    family_friendly: bool = True
    price_tier: int = 2  # 1: ekonomik, 2: orta, 3: yüksek
    star_rating: float = 4.0
    reviews: tuple[str, ...] = ()
    source: str = "OpenStreetMap"
    wheelchair: bool = False
    wifi: bool = False
    outdoor_seating: bool = False
    cuisine: str = ""
    brand: str = ""
    osm_tag_count: int = 0

    def __post_init__(self):
        if self.category not in POI_CATEGORIES:
            raise ValueError(f"Geçersiz POI kategorisi: {self.category!r}; beklenen: {POI_CATEGORIES}")
        if self.typical_min <= 0:
            raise ValueError("typical_min pozitif olmalı")

    def is_open_at(self, hour: float) -> bool:
        """Günün `hour` (0–24) saatinde mekân açık mı?"""
        if self.open_24h:
            return True
        h = hour % 24.0
        if self.open_hour <= self.close_hour:
            return self.open_hour <= h <= self.close_hour
        return h >= self.open_hour or h <= self.close_hour


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki WGS84 koordinatı arasındaki büyük daire mesafesi (km)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def normalize_osm_poi(element: dict) -> POI | None:
    """Overpass JSON elemanını POI nesnesine çevirir; isim/koordinat/kategori yoksa None."""
    tags = element.get("tags") or {}
    name = (tags.get("name") or tags.get("brand") or "").strip()
    if not name:
        return None
    lat = element.get("lat") if "lat" in element else (element.get("center") or {}).get("lat")
    lon = element.get("lon") if "lon" in element else (element.get("center") or {}).get("lon")
    if lat is None or lon is None:
        return None

    raw_tag = None
    for key in ("amenity", "tourism", "shop", "highway", "leisure"):
        val = tags.get(key)
        if val in OSM_TAG_TO_CATEGORY:
            raw_tag = val
            break
    if raw_tag is None:
        return None
    cat = OSM_TAG_TO_CATEGORY[raw_tag]
    opening = str(tags.get("opening_hours", "")).lower()
    open_24h = "24/7" in opening or cat == "dinlenme"
    prefix = "n" if element.get("type") == "node" else "w"
    wc_val = str(tags.get("wheelchair", "")).lower()
    wifi_val = str(tags.get("internet_access", "")).lower()
    out_val = str(tags.get("outdoor_seating", "")).lower()
    cuisine = str(tags.get("cuisine", "")).strip()
    brand = str(tags.get("brand", "")).strip()
    return POI(
        poi_id=f"OSM-POI-{prefix}{element.get('id')}",
        name=name,
        category=cat,
        lat=float(lat),
        lon=float(lon),
        typical_min=DEFAULT_DURATION_MIN[cat],
        open_24h=open_24h,
        open_hour=0.0 if open_24h else (7.0 if cat == "kahve" else 9.0),
        close_hour=24.0 if open_24h else (22.0 if cat in ("alisveris", "turizm") else 23.0),
        family_friendly=cat in ("yemek", "kahve", "alisveris", "turizm", "dinlenme"),
        price_tier=2,
        star_rating=4.0,
        reviews=(),
        source="OpenStreetMap (Overpass API)",
        wheelchair=wc_val in ("yes", "limited", "designated"),
        wifi=wifi_val in ("yes", "wlan", "free", "customers"),
        outdoor_seating=out_val in ("yes", "terrace", "garden"),
        cuisine=cuisine,
        brand=brand,
        osm_tag_count=len(tags),
    )


def save_pois(pois: Iterable[POI], path: str | Path, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta or {},
        "pois": [
            {
                "poi_id": x.poi_id,
                "name": x.name,
                "category": x.category,
                "lat": x.lat,
                "lon": x.lon,
                "typical_min": x.typical_min,
                "open_24h": x.open_24h,
                "open_hour": x.open_hour,
                "close_hour": x.close_hour,
                "family_friendly": x.family_friendly,
                "price_tier": x.price_tier,
                "star_rating": x.star_rating,
                "reviews": list(x.reviews),
                "source": x.source,
                "wheelchair": x.wheelchair,
                "wifi": x.wifi,
                "outdoor_seating": x.outdoor_seating,
                "cuisine": x.cuisine,
                "brand": x.brand,
                "osm_tag_count": x.osm_tag_count,
            }
            for x in pois
        ],
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_poi_file(path: str | Path) -> list[POI]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("pois", raw) if isinstance(raw, dict) else raw
    out = []
    for r in items:
        out.append(
            POI(
                poi_id=str(r["poi_id"]),
                name=str(r["name"]),
                category=str(r["category"]),
                lat=float(r["lat"]),
                lon=float(r["lon"]),
                typical_min=int(r.get("typical_min", DEFAULT_DURATION_MIN.get(r["category"], 25))),
                open_24h=bool(r.get("open_24h", False)),
                open_hour=float(r.get("open_hour", 8.0)),
                close_hour=float(r.get("close_hour", 23.0)),
                family_friendly=bool(r.get("family_friendly", True)),
                price_tier=int(r.get("price_tier", 2)),
                star_rating=float(r.get("star_rating", 4.0)),
                reviews=tuple(r.get("reviews") or ()),
                source=str(r.get("source", "OpenStreetMap")),
                wheelchair=bool(r.get("wheelchair", False)),
                wifi=bool(r.get("wifi", False)),
                outdoor_seating=bool(r.get("outdoor_seating", False)),
                cuisine=str(r.get("cuisine", "")),
                brand=str(r.get("brand", "")),
                osm_tag_count=int(r.get("osm_tag_count", 0)),
            )
        )
    return out


def load_smart_tourism_absa(path: str | Path) -> pd.DataFrame:
    """Açık kaynak Turkish Smart Tourism ABSA korpusunu (CSV/TSV) ortak şemaya yükler.

    Beklenen çıktıda sütunlar: `text`, `aspect`, `polarity` (`positive` | `neutral` | `negative`).
    """
    p = Path(path)
    sep = "\t" if p.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(p, sep=sep)
    cols = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols[k] for k in ("text", "review", "sentence", "yorum", "comment") if k in cols), None)
    aspect_col = next((cols[k] for k in ("aspect", "category", "ozellik", "target") if k in cols), None)
    pol_col = next((cols[k] for k in ("polarity", "sentiment", "label", "duygu") if k in cols), None)
    if text_col is None or pol_col is None:
        raise ValueError(f"Beklenen metin/duygu sütunları bulunamadı; mevcut sütunlar: {list(df.columns)}")

    pol_map = {
        "pos": "positive", "positive": "positive", "olumlu": "positive", "1": "positive", "2": "positive",
        "neg": "negative", "negative": "negative", "olumsuz": "negative", "-1": "negative", "0": "negative",
        "neu": "neutral", "neutral": "neutral", "notr": "neutral", "nötr": "neutral",
    }
    out = pd.DataFrame({
        "text": df[text_col].astype(str).str.strip(),
        "aspect": df[aspect_col].astype(str).str.strip().str.lower() if aspect_col else "genel",
        "polarity": df[pol_col].astype(str).str.strip().str.lower().map(lambda x: pol_map.get(x, "neutral")),
    })
    return out[out["text"].str.len() > 0].reset_index(drop=True)


# ---------------------------------------------------------------- çevrimdışı koridor POI kataloğu
# Gerçek OSM POI dosyası çekilmeden önce de öneri ve NLP motorunun 4 koridorda kararlı ve
# şeffaf biçimde çalışması için şablonlar (kaynak alanında açıkça sentez olarak belirtilir).
_TEMPLATES = (
    {
        "suffix": "Otoyol Dinlenme & Kahve",
        "category": "kahve",
        "typical_min": 20,
        "open_24h": True,
        "price_tier": 2,
        "star_rating": 4.4,
        "dlat": 0.0011,
        "dlon": 0.0014,
        "reviews": (
            "Kahvesi taze ve çok güzeldi, personel hızlı ve güler yüzlü. Tuvaletler de gayet temizdi.",
            "Şarj molası için ideal, ortam ferah ve güvenli ama tatlı fiyatları biraz pahalı.",
            "Gece yarısı uğradık, servis hızlıydı ve sıcak çay çok iyi geldi.",
        ),
    },
    {
        "suffix": "Yöresel Mutfak & Lokanta",
        "category": "yemek",
        "typical_min": 35,
        "open_24h": False,
        "open_hour": 7.5,
        "close_hour": 22.5,
        "price_tier": 2,
        "star_rating": 4.3,
        "dlat": -0.0018,
        "dlon": 0.0021,
        "reviews": (
            "Yemekler çok lezzetli ve porsiyonlar doyurucu, ailece rahat ettik, fiyatlar makul.",
            "Çorba ve ızgara harikaydı ama yoğun saatte servis biraz yavaş kaldı.",
            "Ortam temiz ve çocuk alanı var, uzun yolda yemek molası için çok uygun.",
        ),
    },
    {
        "suffix": "Hızlı Market & Dinlenme Noktası",
        "category": "dinlenme",
        "typical_min": 15,
        "open_24h": True,
        "price_tier": 1,
        "star_rating": 3.7,
        "dlat": 0.0005,
        "dlon": -0.0006,
        "reviews": (
            "Kısa mola için pratik, otopark geniş ve 24 saat açık, fiyatlar uygun.",
            "Hızlı kahve alıp çıktık ama tuvaletler yeterince temiz değildi.",
            "Gece aydınlatması iyi ve güvenli, personel ilgili.",
        ),
    },
    {
        "suffix": "Seyir & Doğa Mola Parkı",
        "category": "turizm",
        "typical_min": 45,
        "open_24h": False,
        "open_hour": 8.0,
        "close_hour": 20.5,
        "price_tier": 1,
        "star_rating": 4.6,
        "dlat": 0.0042,
        "dlon": -0.0038,
        "reviews": (
            "Manzara muhteşem, yürüyüş yolu çok ferah ve temiz; uzun yolda nefes almak için harika.",
            "Aile ve çocuklar için güvenli açık alan, ücretsiz giriş ve sakin ortam.",
            "Kısa şarjda yetmez ama 40 dakikalık molada mutlaka uğranmalı, fotoğraf çekmek çok keyifli.",
        ),
    },
    {
        "suffix": "Outlet & Yaşam Alanı",
        "category": "alisveris",
        "typical_min": 40,
        "open_24h": False,
        "open_hour": 10.0,
        "close_hour": 22.0,
        "price_tier": 3,
        "star_rating": 4.1,
        "dlat": -0.0024,
        "dlon": -0.0019,
        "reviews": (
            "Çok çeşitli kafe ve mağaza var, tuvaletler tertemiz ve otopark güvenli.",
            "Ortam modern ve çocuk dostu fakat kafe fiyatları oldukça pahalı.",
            "Şarj olurken gezmek keyifli, servis kalitesi genel olarak iyi.",
        ),
    },
)

_WEAK_REVIEW_SET = (
    "Tuvaletler çok kirli ve bakımsızdı, hiç memnun kalmadık.",
    "Fiyatlar aşırı pahalı, kahve soğuk geldi ve personel ilgisizdi.",
    "Otopark dar ve karanlık, gece durmak güvenli hissettirmedi.",
)


def _station_seed(station_id: str) -> int:
    digest = hashlib.sha256(station_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def synthetic_pois_for_station(station) -> list[POI]:
    """Bir şarj istasyonu çevresi için deterministik, şeffaf etiketli örnek POI listesi üretir."""
    seed = _station_seed(station.id)
    low_name = station.name.lower()
    is_mall = any(k in low_name for k in ("avm", "mall", "outlet", "highway", "plaza", "square", "watergarden"))
    is_fuel = any(k in low_name for k in ("petrol", "opet", "shell", "bp", "lukoil", "aytemiz", "tp"))

    chosen_idx = [0, 1, 2]
    if is_mall or seed % 3 == 0:
        chosen_idx.append(4)
    if (not is_fuel) or seed % 2 == 0:
        chosen_idx.append(3)

    # İstasyonlar arasında gerçekçi mola kalitesi farkı (AVM/Outlet vs küçük yol kenarı istasyon)
    weak_station = (seed % 3 == 0) and not is_mall
    pois = []
    # Operatör markasını ("ZES", "Trugo", "Eşarj", "SHARZ") tesis adı öneki olarak kullanma
    op_noise = {"zes", "trugo", "esarj", "eşarj", "sharz", "voltrun", "astor", "tesla", "dc", "ac", "-", "–", "hızlı", "şarj"}
    clean_tokens = [
        t.strip(",.-()")
        for t in station.name.split()
        if t.strip(",.-()").lower() not in op_noise and not t.strip("#").isdigit()
    ]
    short_label = (clean_tokens[0] if clean_tokens else "Otoyol")[:18]
    for rank, idx in enumerate(chosen_idx):
        tpl = _TEMPLATES[idx]
        reviews = tpl["reviews"]
        rating = tpl["star_rating"]
        if weak_station:
            if rank in (0, 1, 2):
                reviews = _WEAK_REVIEW_SET
                rating = 2.4
        elif is_mall and tpl["category"] in ("alisveris", "kahve"):
            rating = min(4.9, rating + 0.3)
        pois.append(
            POI(
                poi_id=f"SYN-{station.id}-{idx}",
                name=f"{short_label} {tpl['suffix']}",
                category=tpl["category"],
                lat=station.lat + tpl["dlat"],
                lon=station.lon + tpl["dlon"],
                typical_min=tpl["typical_min"],
                open_24h=tpl.get("open_24h", False),
                open_hour=tpl.get("open_hour", 8.0),
                close_hour=tpl.get("close_hour", 23.0),
                family_friendly=True,
                price_tier=tpl["price_tier"],
                star_rating=round(rating, 1),
                reviews=reviews,
                source="katalog-sentez (OSM çekimi öncesi demo)",
            )
        )
    return pois


_ALL_REAL_POIS_CACHE: dict[str, list[POI]] = {}


def _load_all_real_pois(data_dir: str | Path = DEFAULT_POI_DIR) -> list[POI]:
    key = str(Path(data_dir).resolve())
    if key not in _ALL_REAL_POIS_CACHE:
        merged: list[POI] = []
        seen_ids: set[str] = set()
        d = Path(data_dir)
        if d.exists():
            for fp in sorted(d.glob("*_poi.json")):
                for p in load_poi_file(fp):
                    if p.poi_id not in seen_ids:
                        seen_ids.add(p.poi_id)
                        merged.append(p)
        _ALL_REAL_POIS_CACHE[key] = merged
    return _ALL_REAL_POIS_CACHE[key]


def corridor_pois(
    net,
    scenario: str | None = None,
    radius_km: float = 2.0,
    data_dir: str | Path = DEFAULT_POI_DIR,
) -> dict[str, list[tuple[POI, float]]]:
    """Ağdaki her istasyon için çevresindeki `(POI, mesafe_km)` listesini döndürür."""
    scen = scenario or net.meta.get("scenario")
    real_pois: list[POI] = []
    if scen:
        candidate = Path(data_dir) / f"{scen}_poi.json"
        if candidate.exists():
            real_pois = load_poi_file(candidate)
    if not real_pois:
        real_pois = _load_all_real_pois(data_dir)

    by_station: dict[str, list[tuple[POI, float]]] = {}
    for st in net.stations:
        matched: list[tuple[POI, float]] = []
        if real_pois:
            for p in real_pois:
                d = haversine_km(st.lat, st.lon, p.lat, p.lon)
                if d <= radius_km:
                    matched.append((p, round(d, 3)))
            matched.sort(key=lambda item: item[1])
        if not matched:
            for p in synthetic_pois_for_station(st):
                d = haversine_km(st.lat, st.lon, p.lat, p.lon)
                matched.append((p, round(d, 3)))
            matched.sort(key=lambda item: item[1])
        by_station[st.id] = matched
    return by_station
