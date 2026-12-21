"""Gerçek zamanlı yol hasarı takibi, perspektif şerit ROI filtresi, mesafe/öncelik motoru,
görüntü kalitesi denetimi, GPS rota eşleştirme (map-matching) ve kapalı-döngü SoC değerlendiricisi.

Issue kapsamı:
  * #47 — Çoklu kare takibi (IoU), yamuk (trapezoid) şerit ROI, mesafe bölgesi & hız levhası konsensüsü
  * #49 — GPS rota eşleştirme (point-to-polyline) ve ileriye dönük proaktif tehlike uyarısı (look-ahead)
  * #50 — Kayan pencere segment RDI toplayıcı ve kapalı-döngü dinamik SoC / yeniden rotalama değerlendiricisi
  * #51 — Düşük ışık / bulanıklık / parlama (visibility) algılayıcısı
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np

from .road_risk import RoadConditions, RoadSegmentRisk, apply_road_conditions
from .road_vision import DAMAGE_CLASSES, Detection, compute_rdi, extract_speed_limit, risk_level_from_rdi

# Mesafe bölgesi ağırlıkları (yakın tehlike daha yüksek öncelik)
DISTANCE_ZONE_WEIGHTS: dict[str, float] = {
    "kritik": 1.35,  # < 15 m
    "orta": 1.00,    # 15 - 35 m
    "uzak": 0.65,    # > 35 m
}

# Sesli/görsel uyarı öncelik seviyeleri (büyük sayı = daha acil)
ALERT_PRIORITY_RANK: dict[str, int] = {
    "D40": 100,          # Kritik Çukur
    "SPEED_OVER": 90,    # Hız Sınırı Aşımı
    "LOOKAHEAD": 80,     # Haritada Kayıtlı Yaklaşan Ağır Hasar
    "D20": 70,           # Timsah Çatlağı
    "D10": 50,           # Enine Çatlak
    "D00": 40,           # Boyuna Çatlak
}


# ---------------------------------------------------------------------------
# 1. Perspektif Şerit ROI (Region of Interest) — Issue #47
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoadROI:
    """Dashcam görüntüsünde aktif sürüş şeridini kapsayan kalibre edilebilir yamuk (trapezoid) ROI.

    Koordinatlar [0, 1] normalize görüntü uzayındadır.
    """

    top_y: float = 0.48
    bottom_y: float = 0.99
    top_left_x: float = 0.34
    top_right_x: float = 0.66
    bottom_left_x: float = 0.06
    bottom_right_x: float = 0.94

    def x_bounds_at(self, y: float) -> tuple[float, float]:
        """Belirli bir normalize `y` satırında yamuğun [x_sol, x_sağ] sınırlarını döndürür."""
        span = max(1e-6, self.bottom_y - self.top_y)
        t = max(0.0, min(1.0, (y - self.top_y) / span))
        lx = self.top_left_x + t * (self.bottom_left_x - self.top_left_x)
        rx = self.top_right_x + t * (self.bottom_right_x - self.top_right_x)
        return lx, rx

    def contains_bbox(self, bbox: Sequence[float]) -> bool:
        """Tespit kutusunun alt-orta noktası `(cx, y2)` aktif şerit yamuğunun içinde mi?"""
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = 0.5 * (x1 + x2)
        cy = max(y1, y2)
        if cy < self.top_y or cy > self.bottom_y:
            return False
        lx, rx = self.x_bounds_at(cy)
        return lx <= cx <= rx

    def polygon_norm(self) -> list[list[float]]:
        """Frontend `<canvas>` çizimi için 4 köşe normalize poligon."""
        return [
            [round(self.top_left_x, 4), round(self.top_y, 4)],
            [round(self.top_right_x, 4), round(self.top_y, 4)],
            [round(self.bottom_right_x, 4), round(self.bottom_y, 4)],
            [round(self.bottom_left_x, 4), round(self.bottom_y, 4)],
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_y": self.top_y,
            "bottom_y": self.bottom_y,
            "top_left_x": self.top_left_x,
            "top_right_x": self.top_right_x,
            "bottom_left_x": self.bottom_left_x,
            "bottom_right_x": self.bottom_right_x,
            "polygon": self.polygon_norm(),
        }


# ---------------------------------------------------------------------------
# 2. Mesafe Bölgesi & Birleşik Öncelik Skoru — Issue #47
# ---------------------------------------------------------------------------
def estimate_distance_zone(bbox: Sequence[float]) -> tuple[str, float]:
    """Kutunun alt kenar y koordinatından (perspektif yaklaşımı) kaba mesafe bölgesi ve metre kestirimi.

    Dashcam montajında `y2` görüntü tabanına yaklaştıkça nesne araca yaklaşır:
      - `y2 >= 0.78`: "kritik" (< 15 m, yaklaşık 4–14 m)
      - `0.62 <= y2 < 0.78`: "orta" (15–35 m)
      - `y2 < 0.62`: "uzak" (> 35 m)
    """
    y2 = max(0.0, min(1.0, float(bbox[3])))
    if y2 >= 0.78:
        est_m = max(4.0, 15.0 - ((y2 - 0.78) / 0.22) * 11.0)
        return "kritik", round(est_m, 1)
    if y2 >= 0.62:
        est_m = 35.0 - ((y2 - 0.62) / 0.16) * 20.0
        return "orta", round(est_m, 1)
    est_m = 60.0 - max(0.0, (y2 - 0.45) / 0.17) * 25.0
    return "uzak", round(max(35.0, est_m), 1)


def compute_priority_score(det: Detection, in_roi: bool, distance_zone: str) -> float:
    """Hasar şiddeti × güven × mesafe aciliyeti × şerit içi çarpanı ∈ [0, 1.5]."""
    sev = float(DAMAGE_CLASSES.get(det.code, {"severity": 0.4})["severity"]) if det.kind == "damage" else 0.5
    dist_w = DISTANCE_ZONE_WEIGHTS.get(distance_zone, 0.8)
    roi_w = 1.0 if in_roi else 0.35
    return round(float(sev * float(det.confidence) * dist_w * roi_w), 3)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """İki normalize [x1, y1, x2, y2] kutusu arasındaki Intersection-over-Union."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, abs(float(a[2]) - float(a[0])) * abs(float(a[3]) - float(a[1])))
    area_b = max(1e-9, abs(float(b[2]) - float(b[0])) * abs(float(b[3]) - float(b[1])))
    return float(inter / max(1e-9, area_a + area_b - inter))


def bbox_center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = 0.5 * (float(a[0]) + float(a[2])), 0.5 * (float(a[1]) + float(a[3]))
    bx, by = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
    return math.hypot(ax - bx, ay - by)


# ---------------------------------------------------------------------------
# 3. Çoklu Kare Takipçisi (N-of-M) & Hız Levhası Konsensüsü — Issue #47
# ---------------------------------------------------------------------------
@dataclass
class TrackedHazard:
    track_id: int
    code: str
    label_tr: str
    bbox: tuple[float, float, float, float]
    confidence: float
    in_roi: bool
    distance_zone: str
    est_distance_m: float
    priority_score: float
    hits: int = 1
    missed: int = 0
    history: deque[int] = field(default_factory=lambda: deque([1], maxlen=5))
    confirmed: bool = False
    alerted: bool = False
    last_frame_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "code": self.code,
            "label_tr": self.label_tr,
            "bbox": [round(float(x), 4) for x in self.bbox],
            "confidence": round(float(self.confidence), 3),
            "in_roi": self.in_roi,
            "zone": "ego_lane" if self.in_roi else "side_lane",
            "distance_zone": self.distance_zone,
            "est_distance_m": self.est_distance_m,
            "priority_score": self.priority_score,
            "hits": self.hits,
            "confirmed": self.confirmed,
            "alerted": self.alerted,
        }


class SpeedLimitConsensus:
    """Ardışık karelerde tespit edilen hız levhalarını çoğunluk oylamasıyla (temporal voting) kararlı kılar."""

    def __init__(self, window: int = 5, min_votes: int = 2):
        self.window = max(2, int(window))
        self.min_votes = max(1, int(min_votes))
        self._buf: deque[float] = deque(maxlen=self.window)
        self.current_limit_kmh: float | None = None

    def update(self, detected_limit: float | None) -> float | None:
        if detected_limit is not None:
            self._buf.append(float(detected_limit))
            counts = Counter(self._buf)
            top_val, top_cnt = counts.most_common(1)[0]
            if top_cnt >= self.min_votes:
                self.current_limit_kmh = float(top_val)
        return self.current_limit_kmh

    def reset(self) -> None:
        self._buf.clear()
        self.current_limit_kmh = None


class RoadHazardTracker:
    """Hafif IoU + merkez mesafesi tabanlı çoklu kare yol hasarı takipçisi (Issue #47).

    Özellikler:
      * Yamuk şerit ROI filtresi (`RoadROI`): ROI dışı hasarlar sürücü uyarısı tetiklemez.
      * N-of-M onay kuralı (varsayılan son 5 karede ≥ 3 eşleşme) -> tek karelik gürültüyü eler.
      * Her `track_id` için tekil uyarı + sınıf bazlı bekleme süresi (cooldown) -> spam önleme.
    """

    def __init__(
        self,
        roi: RoadROI | None = None,
        min_hits: int = 3,
        window_size: int = 5,
        max_missed: int = 3,
        iou_threshold: float = 0.20,
        center_dist_threshold: float = 0.16,
        cooldown_sec: float = 5.0,
    ):
        self.roi = roi or RoadROI()
        self.min_hits = max(1, int(min_hits))
        self.window_size = max(self.min_hits, int(window_size))
        self.max_missed = max(1, int(max_missed))
        self.iou_threshold = float(iou_threshold)
        self.center_dist_threshold = float(center_dist_threshold)
        self.cooldown_sec = float(cooldown_sec)

        self._tracks: dict[int, TrackedHazard] = {}
        self._next_id = 1
        self._frame_idx = 0
        self._last_alert_ts: dict[str, float] = {}
        self.speed_consensus = SpeedLimitConsensus(window=5, min_votes=2)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame_idx = 0
        self._last_alert_ts.clear()
        self.speed_consensus.reset()

    def update(
        self,
        detections: Sequence[Detection],
        timestamp_sec: float | None = None,
    ) -> dict[str, Any]:
        """Tek bir karenin tespitlerini işler; güncel izleri ve yeni onaylı sürücü uyarılarını döndürür."""
        now = time.monotonic() if timestamp_sec is None else float(timestamp_sec)
        self._frame_idx += 1

        # Trafik işareti hız sınırı zamansal konsensüsü
        raw_speed = extract_speed_limit(detections)
        stable_speed = self.speed_consensus.update(raw_speed)

        dmg_dets = [d for d in detections if d.kind == "damage"]
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # 1) Mevcut aktif izlerle açgözlü (greedy) IoU + merkez mesafesi eşleştirme
        candidates: list[tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            for di, det in enumerate(dmg_dets):
                if det.code != tr.code:
                    continue
                iou = bbox_iou(tr.bbox, det.bbox)
                cdist = bbox_center_dist(tr.bbox, det.bbox)
                if iou >= self.iou_threshold or cdist <= self.center_dist_threshold:
                    score = iou + max(0.0, 0.30 - cdist)
                    candidates.append((score, tid, di))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _score, tid, di in candidates:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            tr = self._tracks[tid]
            det = dmg_dets[di]
            in_roi = self.roi.contains_bbox(det.bbox)
            dzone, est_m = estimate_distance_zone(det.bbox)
            tr.bbox = tuple(float(v) for v in det.bbox)  # type: ignore[assignment]
            tr.confidence = 0.6 * float(det.confidence) + 0.4 * tr.confidence
            tr.in_roi = in_roi
            tr.distance_zone = dzone
            tr.est_distance_m = est_m
            tr.priority_score = compute_priority_score(det, in_roi, dzone)
            tr.hits += 1
            tr.missed = 0
            tr.history.append(1)
            tr.last_frame_idx = self._frame_idx
            if sum(tr.history) >= self.min_hits:
                tr.confirmed = True

        # 2) Eşleşmeyen izleri yaşlandır ve süresi dolanları sil
        expired_ids: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                tr.history.append(0)
                if tr.missed > self.max_missed:
                    expired_ids.append(tid)
        for tid in expired_ids:
            self._tracks.pop(tid, None)

        # 3) Eşleşmeyen yeni tespitler için yeni iz oluştur
        for di, det in enumerate(dmg_dets):
            if di in matched_dets:
                continue
            in_roi = self.roi.contains_bbox(det.bbox)
            dzone, est_m = estimate_distance_zone(det.bbox)
            prio = compute_priority_score(det, in_roi, dzone)
            tid = self._next_id
            self._next_id += 1
            hist: deque[int] = deque([1], maxlen=self.window_size)
            tr = TrackedHazard(
                track_id=tid,
                code=det.code,
                label_tr=det.label_tr,
                bbox=tuple(float(v) for v in det.bbox),  # type: ignore[assignment]
                confidence=float(det.confidence),
                in_roi=in_roi,
                distance_zone=dzone,
                est_distance_m=est_m,
                priority_score=prio,
                hits=1,
                missed=0,
                history=hist,
                confirmed=(self.min_hits <= 1),
                alerted=False,
                last_frame_idx=self._frame_idx,
            )
            self._tracks[tid] = tr

        # 4) Onaylı + ROI içi + henüz uyarılmamış izlerden öncelikli uyarı üret (cooldown korumalı)
        new_alerts: list[dict[str, Any]] = []
        active_tracks = sorted(self._tracks.values(), key=lambda t: t.priority_score, reverse=True)
        for tr in active_tracks:
            if not tr.confirmed or not tr.in_roi or tr.alerted:
                continue
            last_t = self._last_alert_ts.get(tr.code, -1e9)
            if (now - last_t) < self.cooldown_sec:
                # Cooldown içindeyse yine de bu track'i uyarılmış işaretle ki spam yapmasın
                tr.alerted = True
                continue
            tr.alerted = True
            self._last_alert_ts[tr.code] = now
            new_alerts.append({
                "track_id": tr.track_id,
                "code": tr.code,
                "label_tr": tr.label_tr,
                "distance_zone": tr.distance_zone,
                "est_distance_m": tr.est_distance_m,
                "priority_score": tr.priority_score,
                "priority_rank": ALERT_PRIORITY_RANK.get(tr.code, 30),
                "message_tr": self._alert_sentence_tr(tr),
            })

        new_alerts.sort(key=lambda a: (a["priority_rank"], a["priority_score"]), reverse=True)

        # Yalnızca onaylı ROI içi tespitlerden kararlı RDI hesapla
        confirmed_dets = [
            Detection("damage", t.code, t.label_tr, t.confidence, t.bbox)
            for t in active_tracks
            if t.confirmed and t.in_roi and t.missed == 0
        ]
        confirmed_rdi = compute_rdi(confirmed_dets)
        raw_rdi = compute_rdi(detections)

        return {
            "frame_index": self._frame_idx,
            "raw_rdi": round(raw_rdi, 3),
            "confirmed_rdi": round(confirmed_rdi, 3),
            "confirmed_risk_level": risk_level_from_rdi(confirmed_rdi),
            "stable_speed_limit_kmh": stable_speed,
            "roi": self.roi.to_dict(),
            "tracks": [t.to_dict() for t in active_tracks if t.missed == 0],
            "confirmed_count": sum(1 for t in active_tracks if t.confirmed and t.in_roi and t.missed == 0),
            "new_alerts": new_alerts,
        }

    @staticmethod
    def _alert_sentence_tr(tr: TrackedHazard) -> str:
        # Kalibrasyonsuz monoküler kamerada kesin metre yerine bilimsel olarak dürüst mesafe bölgesi kullanılır
        zone_txt = (
            "Çok yakın mesafede" if tr.distance_zone == "kritik"
            else ("Orta mesafede" if tr.distance_zone == "orta" else "İleride")
        )
        if tr.code == "D40":
            return f"Dikkat! {zone_txt} derin çukur tespit edildi, hızınızı düşürün."
        if tr.code == "D20":
            return f"Uyarı! {zone_txt} bozuk zemin ve timsah çatlağı var."
        if tr.code == "D10":
            return f"Bilgi: {zone_txt} enine asfalt çatlağı tespit edildi."
        return f"Bilgi: {zone_txt} yüzey çatlağı mevcut."


# ---------------------------------------------------------------------------
# 4. Görüntü Görüş / Kalite Denetimi (Gece / Bulanıklık / Parlama) — Issue #51
# ---------------------------------------------------------------------------
def assess_frame_quality(gray_arr: np.ndarray) -> dict[str, Any]:
    """Gri tonlamalı kareden parlaklık, kontrast ve Laplacian keskinlik skoru hesaplar.

    Görüş bozulduğunda (`low_light`, `blurry`, `glare`) `degraded_visibility=True` döndürerek
    HUD'un "Kitle Haritası Uyarı Moduna Geçildi" bilgisini göstermesini sağlar.
    """
    arr = np.asarray(gray_arr, dtype=float)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    # Alt %60 (yol bölgesi) üzerinden ölçüm
    roi = arr[int(h * 0.40):, :] if h >= 10 else arr
    mean_lum = float(np.mean(roi))
    std_lum = float(np.std(roi))
    # Basit ayrık 2B Laplacian varyansı (keskinlik / bulanıklık ölçütü)
    if roi.shape[0] >= 3 and roi.shape[1] >= 3:
        lap = (
            -4.0 * roi[1:-1, 1:-1]
            + roi[:-2, 1:-1]
            + roi[2:, 1:-1]
            + roi[1:-1, :-2]
            + roi[1:-1, 2:]
        )
        sharpness = float(np.var(lap))
    else:
        sharpness = 100.0

    condition = "normal"
    degraded = False
    notice_tr = "Görüş normal — Aktif kamera + kitle haritası devrede"

    if mean_lum < 42.0:
        condition = "low_light"
        degraded = True
        notice_tr = "Görüş düşük (gece/karanlık) — Kitle haritası erken uyarı moduna öncelik verildi"
    elif mean_lum > 228.0 and std_lum < 28.0:
        condition = "glare"
        degraded = True
        notice_tr = "Yoğun parlama/sis algılandı — Kitle haritası erken uyarı moduna öncelik verildi"
    elif sharpness < 18.0 and std_lum < 14.0:
        condition = "blurry"
        degraded = True
        notice_tr = "Kamera görüntüsü bulanık — Kitle haritası erken uyarı moduna öncelik verildi"

    return {
        "condition": condition,
        "degraded_visibility": degraded,
        "luminance": round(mean_lum, 1),
        "contrast": round(std_lum, 1),
        "sharpness": round(sharpness, 1),
        "notice_tr": notice_tr,
    }


# ---------------------------------------------------------------------------
# 5. GPS Rota Eşleştirme (Map-Matching) & Look-Ahead Geofencing — Issue #49
# ---------------------------------------------------------------------------
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki WGS-84 GPS koordinatı arasındaki büyük daire mesafesi (metre)."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki GPS noktası arasındaki pusula yön açısı [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return float((math.degrees(math.atan2(y, x)) + 360.0) % 360.0)


def heading_diff_deg(a: float, b: float) -> float:
    d = abs((float(a) - float(b)) % 360.0)
    return min(d, 360.0 - d)


def project_gps_to_route(
    lat: float,
    lon: float,
    route_geometry: Sequence[Sequence[float]],
    total_route_km: float | None = None,
) -> dict[str, Any]:
    """Anlık GPS koordinatını aktif rota polilini üzerine izdüşürerek `matched_km` ve sapma (m) döndürür."""
    if not route_geometry or len(route_geometry) < 2:
        return {"matched_km": 0.0, "lateral_error_m": 0.0, "snapped_lat": float(lat), "snapped_lon": float(lon)}

    # Kümülatif polilin uzunluklarını hesapla
    cum_m = [0.0]
    for i in range(1, len(route_geometry)):
        d = haversine_m(
            float(route_geometry[i - 1][0]), float(route_geometry[i - 1][1]),
            float(route_geometry[i][0]), float(route_geometry[i][1]),
        )
        cum_m.append(cum_m[-1] + d)
    poly_total_m = max(1.0, cum_m[-1])

    best_dist = float("inf")
    best_along_m = 0.0
    best_lat, best_lon = float(route_geometry[0][0]), float(route_geometry[0][1])

    for i in range(len(route_geometry) - 1):
        ax, ay = float(route_geometry[i][0]), float(route_geometry[i][1])
        bx, by = float(route_geometry[i + 1][0]), float(route_geometry[i + 1][1])
        dx, dy = bx - ax, by - ay
        seg_sq = dx * dx + dy * dy
        if seg_sq <= 1e-12:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((lat - ax) * dx + (lon - ay) * dy) / seg_sq))
        px, py = ax + t * dx, ay + t * dy
        err = haversine_m(lat, lon, px, py)
        if err < best_dist:
            best_dist = err
            seg_len_m = cum_m[i + 1] - cum_m[i]
            best_along_m = cum_m[i] + t * seg_len_m
            best_lat, best_lon = px, py

    if total_route_km and total_route_km > 0:
        matched_km = (best_along_m / poly_total_m) * float(total_route_km)
    else:
        matched_km = best_along_m / 1000.0

    return {
        "matched_km": round(float(matched_km), 2),
        "lateral_error_m": round(float(best_dist), 1),
        "snapped_lat": round(float(best_lat), 6),
        "snapped_lon": round(float(best_lon), 6),
    }


def find_lookahead_hazards(
    hazards: Sequence[dict[str, Any]],
    lat: float | None = None,
    lon: float | None = None,
    heading: float | None = None,
    current_km: float | None = None,
    lookahead_min_m: float = 100.0,
    lookahead_max_m: float = 550.0,
) -> list[dict[str, Any]]:
    """Aracın ilerisinde (varsayılan 100–550 m) bulunan kayıtlı kitle kaynaklı yol hasarlarını döndürür."""
    upcoming: list[dict[str, Any]] = []
    for h in hazards:
        dist_m: float | None = None
        # 1) GPS koordinatı varsa Haversine + yön konisi (heading cone ≤ 65°) ile kontrol
        if lat is not None and lon is not None and h.get("lat") is not None and h.get("lon") is not None:
            d = haversine_m(float(lat), float(lon), float(h["lat"]), float(h["lon"]))
            if lookahead_min_m <= d <= lookahead_max_m:
                if heading is not None:
                    brg = bearing_deg(float(lat), float(lon), float(h["lat"]), float(h["lon"]))
                    if heading_diff_deg(float(heading), brg) <= 65.0:
                        dist_m = d
                else:
                    dist_m = d
        # 2) GPS yoksa veya koridor km biliniyorsa rota km farkı ile kontrol
        if dist_m is None and current_km is not None and h.get("start_km") is not None:
            delta_m = (float(h["start_km"]) - float(current_km)) * 1000.0
            if lookahead_min_m <= delta_m <= lookahead_max_m:
                dist_m = delta_m

        if dist_m is not None:
            rdi = float(h.get("rdi", 0.0))
            sev = "yüksek" if rdi >= 0.52 else ("orta" if rdi >= 0.22 else "düşük")
            upcoming.append({
                "id": h.get("id"),
                "label": h.get("label") or "Kayıtlı Yol Hasarı",
                "rdi": round(rdi, 3),
                "severity": sev,
                "damage_classes": h.get("damage_classes", ""),
                "report_count": int(h.get("report_count", 1)),
                "confidence": round(float(h.get("confidence", 0.75)), 2),
                "distance_m": round(dist_m, 0),
                "lat": h.get("lat"),
                "lon": h.get("lon"),
                "start_km": h.get("start_km"),
                "end_km": h.get("end_km"),
                "message_tr": f"Dikkat! {int(round(dist_m))} metre ileride haritada kayıtlı {sev} riskli yol hasarı var.",
            })

    upcoming.sort(key=lambda x: (x["distance_m"], -x["rdi"]))
    return upcoming


# ---------------------------------------------------------------------------
# 6. Kayan Pencere Segment RDI & Kapalı-Döngü SoC Değerlendirici — Issue #50
# ---------------------------------------------------------------------------
class RollingSegmentMonitor:
    """Canlı kamera akışından gelen onaylı RDI değerlerini kayan pencerede toplayıp `RoadSegmentRisk` üretir."""

    def __init__(self, window_samples: int = 20, min_rdi_trigger: float = 0.25):
        self.window_samples = max(3, int(window_samples))
        self.min_rdi_trigger = float(min_rdi_trigger)
        self._rdis: deque[float] = deque(maxlen=self.window_samples)
        self._limits: deque[float] = deque(maxlen=self.window_samples)

    def push(self, rdi: float, speed_limit_kmh: float | None = None) -> dict[str, Any]:
        self._rdis.append(max(0.0, min(1.0, float(rdi))))
        if speed_limit_kmh is not None:
            self._limits.append(float(speed_limit_kmh))
        arr = np.asarray(self._rdis, dtype=float)
        agg = float(np.clip(0.5 * float(np.mean(arr)) + 0.5 * float(np.percentile(arr, 75)), 0.0, 1.0))
        lim = min(self._limits) if self._limits else None
        return {
            "sample_count": len(self._rdis),
            "rolling_rdi": round(agg, 3),
            "risk_level": risk_level_from_rdi(agg),
            "speed_limit_kmh": lim,
            "exceeds_threshold": agg >= self.min_rdi_trigger,
        }


def evaluate_closed_loop_reroute(
    net,
    vehicle,
    body,
    current_soc: float,
    arrival_floor: float,
    live_segments: Sequence[RoadSegmentRisk],
    base_arrival_soc: float | None = None,
    last_reroute_ts: float | None = None,
    now_ts: float | None = None,
    cooldown_sec: float = 60.0,
    min_soc_delta_pct: float = 2.5,
) -> dict[str, Any]:
    """Canlı tespit edilen segmentlerin kalan enerji/SoC etkisini hesaplar ve histerezisli yeniden rotalama önerir."""
    from .energy import EnergyModel
    from .network import DEST, ORIGIN

    now = time.monotonic() if now_ts is None else float(now_ts)
    base_em = EnergyModel(net, vehicle, body)
    base_kwh = float(base_em.kwh[ORIGIN, DEST])
    base_min = float(net.minutes[ORIGIN, DEST])

    segs = tuple(live_segments)
    if not segs:
        return {
            "delta_kwh": 0.0,
            "delta_soc_pct": 0.0,
            "delta_drive_min": 0.0,
            "crr_multiplier": 1.0,
            "estimated_arrival_soc": base_arrival_soc if base_arrival_soc is not None else round(current_soc - (base_kwh / vehicle.usable_kwh) * 100.0, 1),
            "reroute_recommended": False,
            "cooldown_active": False,
            "reason_tr": "Aktif yol hasarı segmenti yok; mevcut rota optimal.",
        }

    rc = RoadConditions(segments=segs)
    mod_net = apply_road_conditions(net, rc)
    mod_em = EnergyModel(mod_net, vehicle, body, road_conditions=rc)
    mod_kwh = float(mod_em.kwh[ORIGIN, DEST])
    mod_min = float(mod_net.minutes[ORIGIN, DEST])

    delta_kwh = mod_kwh - base_kwh
    delta_soc_pct = (delta_kwh / max(1.0, float(vehicle.usable_kwh))) * 100.0
    delta_min = mod_min - base_min

    est_base_arr = (
        float(base_arrival_soc)
        if base_arrival_soc is not None
        else max(0.0, float(current_soc) - (base_kwh / max(1.0, float(vehicle.usable_kwh))) * 100.0)
    )
    est_new_arr = max(0.0, est_base_arr - max(0.0, delta_soc_pct))

    cooldown_active = last_reroute_ts is not None and (now - float(last_reroute_ts)) < cooldown_sec
    max_seg_rdi = max(s.rdi for s in segs)
    safety_breach = est_new_arr < float(arrival_floor)
    heavy_impact = delta_soc_pct >= min_soc_delta_pct or (max_seg_rdi >= 0.55 and delta_min >= 4.0)

    reroute = (not cooldown_active) and (safety_breach or heavy_impact)
    if safety_breach:
        reason = (
            f"Bozuk yol nedeniyle tahmini varış şarjı %{est_new_arr:.1f} ile güvenlik alt sınırının "
            f"(%{arrival_floor:.0f}) altına düştü; alternatif rota / ek şarj önerilir."
        )
    elif heavy_impact:
        reason = (
            f"Sürekli yol hasarı (RDI %{int(round(max_seg_rdi * 100))}) tüketimi +{delta_kwh:.2f} kWh "
            f"(-%{delta_soc_pct:.1f} SoC) ve süreyi +{delta_min:.1f} dk artırıyor; daha akıcı alternatif önerilir."
        )
    elif cooldown_active:
        reason = "Yeniden rotalama bekleme süresi (histerezis) aktif; mevcut rota korunuyor."
    else:
        reason = f"Yol hasarı etkisi yönetilebilir seviyede (+{delta_kwh:.2f} kWh, +{delta_min:.1f} dk)."

    return {
        "delta_kwh": round(delta_kwh, 2),
        "delta_soc_pct": round(delta_soc_pct, 2),
        "delta_drive_min": round(delta_min, 1),
        "crr_multiplier": round(rc.crr_multiplier(), 3),
        "max_segment_rdi": round(max_seg_rdi, 3),
        "estimated_arrival_soc": round(est_new_arr, 1),
        "reroute_recommended": bool(reroute),
        "cooldown_active": bool(cooldown_active),
        "reason_tr": reason,
    }
