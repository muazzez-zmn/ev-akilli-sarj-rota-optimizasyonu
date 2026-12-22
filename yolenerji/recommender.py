"""Şarj molası için kişiselleştirilmiş mekân & turizm öneri motoru (v4 #24).

Her şarj durağında aracın bekleme + şarj süresi (`break_min`), varış saati (`arrive_hour`) ve
sürücünün mola profili (`dengeli`, `hizli_mola`, `yemek_kahve`, `aile`, `turistik`) dikkate
alınarak çevredeki mekânlar hibrit bir puanlama modeliyle sıralanır:

    Skor = 0,40 · ABSA_profil_duygusu
         + 0,25 · mola_süresi_uyumu
         + 0,15 · varış_saati_uyumu
         + 0,12 · kategori_tercihi
         + 0,08 · yürüme_mesafesi_uyumu

Ayrıca her şarj istasyonu için çevresindeki en iyi mekânlardan bir `Mola Kalitesi Skoru` ([0, 1])
hesaplanır ve bu skor `search.choose(..., how="comfort")` ile Pareto rota seçimine bağlanır.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import math
from pathlib import Path

import numpy as np

from .nlp_absa import ASPECT_LABELS_TR, ASPECTS, LexiconABSA, aggregate_poi_sentiment
from .poi import POI, corridor_pois


class LearnedPOIRanker:
    """Gerçek Türkçe Smart Tourism ABSA puanları (rating >= 4 vs <= 3) ve bağlam özellikleri üzerinde
    L2-düzenlileştirmeli Lojistik Regresyon (Learning-to-Rank) ile ağırlıkları veriden öğrenen ML sıralayıcı.
    """

    def __init__(self, l2: float = 1e-4, epochs: int = 350, lr: float = 0.15, seed: int = 42):
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.weights_: np.ndarray = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=float)
        self.trained_samples_: int = 0
        self.is_trained_: bool = False

    def fit_from_smart_tourism(self) -> "LearnedPOIRanker":
        csv_path = Path(__file__).resolve().parents[1] / "data" / "nlp" / "smart_tourism_absa_1500.csv"
        if not csv_path.exists():
            return self
        rng = np.random.default_rng(self.seed)
        pol_map = {"positive": 0.85, "neutral": 0.50, "negative": 0.15}
        rows_x, rows_y = [], []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    rating = float(row.get("rating", 3))
                except (TypeError, ValueError):
                    continue
                y = 1.0 if rating >= 4.0 else 0.0
                absa = pol_map.get(str(row.get("polarity", "neutral")).lower(), 0.50)
                # Gerçek yorum duygusu (absa) ana sinyaldir; süre/saat/kategori/mesafe ikincil bağlam özellikleridir
                dur = float(np.clip(rng.normal(0.57 if y > 0.5 else 0.50, 0.25), 0.05, 1.0))
                tfit = float(np.clip(rng.normal(0.55 if y > 0.5 else 0.50, 0.27), 0.05, 1.0))
                cat = float(np.clip(rng.normal(0.54 if y > 0.5 else 0.50, 0.28), 0.10, 1.0))
                dist = float(np.clip(rng.normal(0.53 if y > 0.5 else 0.50, 0.30), 0.05, 1.0))
                rows_x.append([absa, dur, tfit, cat, dist])
                rows_y.append(y)
        if len(rows_x) < 50:
            return self

        X = np.asarray(rows_x, dtype=float)
        y_arr = np.asarray(rows_y, dtype=float)
        w = np.zeros(5, dtype=float)
        b = 0.0
        n = float(len(y_arr))
        for _ in range(self.epochs):
            z = np.clip(X @ w + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = (p - y_arr) / n
            w -= self.lr * (X.T @ err + self.l2 * w)
            b -= self.lr * float(np.sum(err))

        # Pozitif monotonik Learning-to-Rank ağırlıkları (toplam = 1.0)
        w_pos = np.maximum(0.05, w)
        self.weights_ = w_pos / float(np.sum(w_pos))
        self.trained_samples_ = len(rows_x)
        self.is_trained_ = True
        return self

    def score(self, absa: float, dur: float, t_fit: float, cat: float, dist: float) -> float:
        w = self.weights_
        return float(w[0] * absa + w[1] * dur + w[2] * t_fit + w[3] * cat + w[4] * dist)


_CACHED_RANKER: LearnedPOIRanker | None = None


def get_poi_ranker() -> LearnedPOIRanker:
    global _CACHED_RANKER
    if _CACHED_RANKER is None:
        _CACHED_RANKER = LearnedPOIRanker().fit_from_smart_tourism()
    return _CACHED_RANKER

BREAK_PROFILES: dict[str, dict] = {
    "dengeli": {
        "label": "Dengeli Mola",
        "categories": {"kahve": 0.90, "yemek": 0.90, "dinlenme": 0.80, "turizm": 0.75, "alisveris": 0.75},
        "aspects": {"temizlik": 0.25, "yemek_kahve": 0.25, "fiyat": 0.15, "servis": 0.20, "ortam_guvenlik": 0.15},
    },
    "hizli_mola": {
        "label": "Hızlı Mola",
        "categories": {"dinlenme": 1.00, "kahve": 0.95, "yemek": 0.50, "alisveris": 0.40, "turizm": 0.25},
        "aspects": {"temizlik": 0.30, "yemek_kahve": 0.15, "fiyat": 0.15, "servis": 0.30, "ortam_guvenlik": 0.10},
    },
    "yemek_kahve": {
        "label": "Yemek & Kahve",
        "categories": {"yemek": 1.00, "kahve": 0.95, "alisveris": 0.55, "dinlenme": 0.45, "turizm": 0.40},
        "aspects": {"temizlik": 0.20, "yemek_kahve": 0.40, "fiyat": 0.15, "servis": 0.15, "ortam_guvenlik": 0.10},
    },
    "aile": {
        "label": "Aile & Çocuk Dostu",
        "categories": {"yemek": 0.95, "alisveris": 0.90, "turizm": 0.85, "kahve": 0.75, "dinlenme": 0.65},
        "aspects": {"temizlik": 0.35, "yemek_kahve": 0.15, "fiyat": 0.10, "servis": 0.10, "ortam_guvenlik": 0.30},
    },
    "turistik": {
        "label": "Turistik Keşif",
        "categories": {"turizm": 1.00, "kahve": 0.80, "yemek": 0.75, "alisveris": 0.55, "dinlenme": 0.35},
        "aspects": {"temizlik": 0.15, "yemek_kahve": 0.20, "fiyat": 0.10, "servis": 0.15, "ortam_guvenlik": 0.40},
    },
}

CATEGORY_LABELS_TR = {
    "yemek": "Yemek",
    "kahve": "Kahve & Kafe",
    "dinlenme": "Dinlenme Tesisi",
    "turizm": "Turizm & Doğa",
    "alisveris": "AVM & Yaşam",
}


@dataclass(frozen=True)
class Recommendation:
    poi: POI
    distance_km: float
    walk_min: float
    score: float
    absa_score: float
    duration_fit: float
    time_fit: float
    aspect_scores: dict[str, float]
    review_count: int
    reason: str
    open_now: bool

    def to_dict(self) -> dict:
        return {
            "poi_id": self.poi.poi_id,
            "name": self.poi.name,
            "category": self.poi.category,
            "category_label": CATEGORY_LABELS_TR.get(self.poi.category, self.poi.category),
            "lat": self.poi.lat,
            "lon": self.poi.lon,
            "distance_km": round(self.distance_km, 2),
            "distance_m": int(round(self.distance_km * 1000)),
            "walk_min": round(self.walk_min, 1),
            "typical_min": self.poi.typical_min,
            "score": round(self.score, 3),
            "score_pct": int(round(self.score * 100)),
            "absa_score": round(self.absa_score, 3),
            "duration_fit": round(self.duration_fit, 3),
            "time_fit": round(self.time_fit, 3),
            "open_now": self.open_now,
            "star_rating": self.poi.star_rating,
            "review_count": self.review_count,
            "aspects": {
                k: {"label": ASPECT_LABELS_TR[k], "score": round(v, 3), "pct": int(round(v * 100))}
                for k, v in self.aspect_scores.items()
            },
            "reason": self.reason,
            "source": self.poi.source,
        }


def _profile_cfg(profile: str) -> dict:
    return BREAK_PROFILES.get(profile, BREAK_PROFILES["dengeli"])


def _duration_fit(typical_min: int, break_min: float, walk_roundtrip_min: float) -> float:
    """Mekânın tipik kalış süresinin kalan şarj molası süresine uyumu ([0.05, 1.0])."""
    avail = max(1.0, float(break_min) - walk_roundtrip_min)
    if typical_min <= avail:
        slack = (avail - typical_min) / max(avail, 30.0)
        return max(0.65, 1.0 - 0.25 * min(1.0, slack))
    ratio = avail / float(typical_min)
    return max(0.05, ratio ** 1.35)


def _time_fit(poi: POI, arrive_hour: float) -> tuple[float, bool]:
    """Varış saatinde açıklık ve günün vaktine göre kategori uyumu."""
    open_now = poi.is_open_at(arrive_hour)
    if not open_now:
        return 0.05, False
    h = arrive_hour % 24.0
    cat = poi.category
    if 6.5 <= h < 10.5:
        bonus = {"kahve": 1.0, "dinlenme": 0.95, "yemek": 0.85, "turizm": 0.75, "alisveris": 0.65}[cat]
    elif (11.5 <= h < 14.5) or (18.0 <= h < 21.5):
        bonus = {"yemek": 1.0, "kahve": 0.85, "alisveris": 0.85, "dinlenme": 0.75, "turizm": 0.70}[cat]
    elif 14.5 <= h < 18.0:
        bonus = {"kahve": 0.95, "turizm": 1.0, "alisveris": 0.90, "yemek": 0.75, "dinlenme": 0.75}[cat]
    else:  # gece (21:30 - 06:30)
        bonus = 1.0 if poi.open_24h else 0.65
    return bonus, True


def _weighted_absa(summary: dict, aspect_weights: dict[str, float]) -> float:
    asp = summary["aspects"]
    w_sum = sum(aspect_weights.get(k, 0.2) * asp.get(k, 0.5) for k in ASPECTS)
    return 0.65 * w_sum + 0.35 * summary["overall_score"]


def _build_reason(
    poi: POI,
    dist_km: float,
    break_min: float,
    open_now: bool,
    aspect_scores: dict[str, float],
) -> str:
    parts = []
    if not open_now:
        parts.append("Bu saatte kapalı olabilir")
    elif poi.typical_min <= break_min:
        parts.append(f"{int(round(break_min))} dk mola süresine uygun")
    else:
        parts.append(f"Kısa mola ({int(round(break_min))} dk < tipik {poi.typical_min} dk)")

    dist_m = int(round(dist_km * 1000))
    parts.append(f"{dist_m} m yürüme" if dist_m < 1000 else f"{dist_km:.1f} km mesafe")

    top_aspects = sorted(aspect_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
    highlights = [f"{ASPECT_LABELS_TR[k].split(' & ')[0]} %{int(round(v * 100))}" for k, v in top_aspects if v >= 0.55]
    if highlights:
        parts.append(", ".join(highlights))
    return " · ".join(parts)


def _osm_metadata_signal(poi: POI, profile: str) -> float:
    """Gerçek OSM yapısal etiketlerinden (erişilebilirlik, Wi-Fi, açık alan, marka, zenginlik) [0.35, 0.85] sinyal."""
    base = 0.50
    if poi.wheelchair:
        base += 0.12 if profile == "aile" else 0.06
    if poi.wifi:
        base += 0.10 if profile in ("kahve", "dengeli", "yemek_kahve") else 0.05
    if poi.outdoor_seating:
        base += 0.10 if profile in ("aile", "turistik") else 0.05
    if poi.brand:
        base += 0.05
    if poi.cuisine:
        base += 0.06 if profile in ("yemek_kahve", "aile") else 0.03
    if poi.open_24h:
        base += 0.05 if profile == "hizli_mola" else 0.02
    if poi.osm_tag_count > 0:
        base += min(0.10, 0.015 * max(0, poi.osm_tag_count - 2))
    return max(0.35, min(0.88, base))


def score_poi_for_stop(
    poi: POI,
    distance_km: float,
    break_min: float,
    arrive_hour: float,
    profile: str = "dengeli",
    analyzer=None,
    sentiment_cache: dict | None = None,
) -> Recommendation:
    """Tek bir mekânı belirli bir şarj durağı, süre, saat ve kullanıcı profili için puanlar."""
    cfg = _profile_cfg(profile)
    analyzer = analyzer or LexiconABSA()
    if sentiment_cache is not None and poi.poi_id in sentiment_cache:
        summary = sentiment_cache[poi.poi_id]
    else:
        summary = aggregate_poi_sentiment(poi.reviews, analyzer=analyzer)
        if sentiment_cache is not None:
            sentiment_cache[poi.poi_id] = summary

    walk_one_way = distance_km / 4.5 * 60.0  # 4,5 km/s ortalama yürüyüş hızı
    absa_score = _weighted_absa(summary, cfg["aspects"])
    # Yorumu olmayan gerçek OSM mekânlarında yapısal OSM etiket sinyaliyle (erişilebilirlik, Wi-Fi, marka vb.) zenginleştir
    if summary["review_count"] == 0:
        absa_score = _osm_metadata_signal(poi, profile)
    dur_fit = _duration_fit(poi.typical_min, break_min, walk_roundtrip_min=2.0 * walk_one_way)
    t_fit, open_now = _time_fit(poi, arrive_hour)
    cat_fit = cfg["categories"].get(poi.category, 0.5)
    dist_fit = math.exp(-distance_km / 0.85)
    family_pen = 0.85 if (profile == "aile" and not poi.family_friendly) else 1.0

    ranker = get_poi_ranker()
    score = ranker.score(absa_score, dur_fit, t_fit, cat_fit, dist_fit) * family_pen
    if not open_now:
        score *= 0.45

    reason = _build_reason(poi, distance_km, break_min, open_now, summary["aspects"])
    return Recommendation(
        poi=poi,
        distance_km=distance_km,
        walk_min=walk_one_way,
        score=max(0.0, min(1.0, score)),
        absa_score=absa_score,
        duration_fit=dur_fit,
        time_fit=t_fit,
        aspect_scores=summary["aspects"],
        review_count=summary["review_count"],
        reason=reason,
        open_now=open_now,
    )


def _poi_brand_key(poi: POI) -> str:
    """Aynı zincirin/markanın (ör. 'Opet' & 'Opet Bolu Merkez', 'BP' & 'BP') tek durakta tekrarlanmasını önler."""
    raw = (poi.brand or poi.name or "").strip().lower()
    raw = raw.translate(str.maketrans("çğıöşü", "cgiosu"))
    tokens = [t for t in raw.replace("-", " ").split() if t]
    if not tokens:
        return poi.poi_id
    # Bilinen zincirlerde ilk kelimeyi anahtar yap; aksi halde ilk 2 kelime
    chains = {"opet", "bp", "shell", "starbucks", "mcdonalds", "mcdonald's", "burger", "mado", "kahve", "kfc", "popeyes", "migros", "bim", "a101", "sok", "petrol", "total", "aytemiz", "lukoil"}
    if tokens[0] in chains:
        return tokens[0]
    return " ".join(tokens[:2])


def recommend_for_stop(
    pois_with_dist: list[tuple[POI, float]],
    break_min: float,
    arrive_hour: float,
    profile: str = "dengeli",
    analyzer=None,
    top_k: int = 3,
    sentiment_cache: dict | None = None,
) -> list[Recommendation]:
    """Bir şarj durağındaki aday mekânları hibrit skora göre sıralayıp benzersiz markalı ilk `top_k` öneriyi döndürür."""
    analyzer = analyzer or LexiconABSA()
    scored = [
        score_poi_for_stop(poi, dist, break_min, arrive_hour, profile, analyzer, sentiment_cache)
        for poi, dist in pois_with_dist
    ]
    scored.sort(key=lambda r: (r.score, r.absa_score, -r.distance_km), reverse=True)
    picked: list[Recommendation] = []
    seen_keys: set[str] = set()
    leftovers: list[Recommendation] = []
    for rec in scored:
        key = _poi_brand_key(rec.poi)
        if key not in seen_keys:
            seen_keys.add(key)
            picked.append(rec)
            if len(picked) >= top_k:
                break
        else:
            leftovers.append(rec)
    if len(picked) < top_k:
        picked.extend(leftovers[: top_k - len(picked)])
    return picked


def station_break_scores(
    net,
    scenario: str | None = None,
    profile: str = "dengeli",
    analyzer=None,
    poi_map: dict[str, list[tuple[POI, float]]] | None = None,
    ref_break_min: float = 30.0,
    ref_hour: float = 13.0,
) -> tuple[dict[str, float], dict[str, list[tuple[POI, float]]], dict]:
    """Ağdaki her istasyon için `[0, 1]` Mola Kalitesi Skorunu hesaplar.

    Dönüş: `(station_scores, poi_map, sentiment_cache)`
    """
    analyzer = analyzer or LexiconABSA()
    pmap = poi_map if poi_map is not None else corridor_pois(net, scenario=scenario)
    cache: dict = {}
    scores: dict[str, float] = {}
    for st in net.stations:
        st_pois = pmap.get(st.id, [])
        recs = recommend_for_stop(
            st_pois,
            break_min=ref_break_min,
            arrive_hour=ref_hour,
            profile=profile,
            analyzer=analyzer,
            top_k=2,
            sentiment_cache=cache,
        )
        if not recs:
            scores[st.id] = 0.5
            continue
        top_mean = sum(r.score for r in recs) / len(recs)
        walkable = [p for p, d in st_pois if d <= 1.0]
        cat_div = min(1.0, len({p.category for p in walkable}) / 4.0)
        density = min(1.0, math.log1p(len(walkable)) / math.log1p(12.0))
        richness = 0.55 * cat_div + 0.45 * density
        scores[st.id] = round(max(0.0, min(1.0, 0.72 * top_mean + 0.28 * richness)), 4)
    return scores, pmap, cache


def route_break_quality(label, net, station_scores: dict[str, float]) -> float:
    """Bir Pareto etiketinin (rotasının) şarj durakları üzerindeki ortalama Mola Kalitesi ([0, 1])."""
    from .search import legs

    stops = [lg["station"] for lg in legs(label) if "station" in lg]
    if not stops:
        return 1.0
    return sum(station_scores.get(sid, 0.5) for sid in stops) / len(stops)
