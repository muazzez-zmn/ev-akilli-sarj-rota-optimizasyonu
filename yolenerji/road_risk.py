"""Yol hasarı (RDI) ve trafik işareti hız sınırının fiziksel enerji/süre modeline köprüsü (v4 #26 & Issue #30).

İki çalışma kipini destekler:
  1. **GPS / Km-Segment Bazlı Risk (`segments` doluysa — Issue #30):**
     Hasarlı kesimler koridor boyunca kesin kilometre aralıkları (`[start_km, end_km]`) ve GPS
     koordinatlarıyla tanımlanır. Yalnızca o kesimle geometrik olarak örtüşen rota kenarlarının
     yuvarlanma direnci (`crr`) artar ve etkin hızı (`v_eff`) düşer; koridorun temiz kesimleri
     etkilenmez.
  2. **Küresel Skaler Kip (`segments` boşsa — geriye dönük uyumlu):**
     Tek bir `rdi` ve `speed_limit_kmh` değeri koridorun `affected_share` kesimine uygulanır.

`rdi = 0`, `speed_limit_kmh = None` ve `segments = ()` iken model v3 ile birebir özdeştir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import DEST, ORIGIN, Network


@dataclass(frozen=True)
class RoadSegmentRisk:
    """Koridor üzerindeki belirli bir km aralığına (ve opsiyonel GPS noktasına) bağlı yol riski."""

    start_km: float
    end_km: float
    rdi: float = 0.0
    speed_limit_kmh: float | None = None
    lat: float | None = None
    lon: float | None = None
    label: str = ""

    def __post_init__(self):
        if self.end_km <= self.start_km:
            raise ValueError("end_km, start_km'den büyük olmalıdır")
        if not 0.0 <= self.rdi <= 1.0:
            raise ValueError("rdi 0–1 aralığında olmalı")
        if self.speed_limit_kmh is not None and not 20.0 <= self.speed_limit_kmh <= 140.0:
            raise ValueError("speed_limit_kmh 20–140 km/s aralığında olmalı")

    def to_dict(self) -> dict:
        return {
            "start_km": round(float(self.start_km), 1),
            "end_km": round(float(self.end_km), 1),
            "rdi": round(float(self.rdi), 3),
            "speed_limit_kmh": self.speed_limit_kmh,
            "lat": self.lat,
            "lon": self.lon,
            "label": self.label,
        }


@dataclass(frozen=True)
class RoadConditions:
    """Bir koridorda algılanan yol yüzeyi hasarı ve hız sınırı koşulları (küresel veya GPS segment bazlı)."""

    rdi: float = 0.0
    speed_limit_kmh: float | None = None
    affected_share: float = 0.50
    alpha_crr: float = 0.45
    beta_speed: float = 0.25
    segments: tuple[RoadSegmentRisk, ...] = ()

    def __post_init__(self):
        if not 0.0 <= self.rdi <= 1.0:
            raise ValueError("rdi 0–1 aralığında olmalı")
        if not 0.0 <= self.affected_share <= 1.0:
            raise ValueError("affected_share 0–1 aralığında olmalı")
        if self.speed_limit_kmh is not None and not 20.0 <= self.speed_limit_kmh <= 140.0:
            raise ValueError("speed_limit_kmh 20–140 km/s aralığında olmalı")

    @property
    def is_neutral(self) -> bool:
        return self.rdi <= 1e-9 and self.speed_limit_kmh is None and len(self.segments) == 0

    def crr_multiplier(self) -> float:
        """Skaler/özet yuvarlanma direnci artış çarpanı (≥ 1,0); segment + küresel RDI birlikte işlenir."""
        global_crr = 1.0 + self.alpha_crr * self.rdi * self.affected_share
        if self.segments:
            total_span = sum(s.end_km - s.start_km for s in self.segments)
            avg_rdi = sum(s.rdi * (s.end_km - s.start_km) for s in self.segments) / max(total_span, 1e-6)
            return max(global_crr, 1.0 + self.alpha_crr * avg_rdi)
        return global_crr

    def effective_speed_kmh(self, v_osrm):
        """Skaler kipte hasar ve hız levhası sonrası etkin ortalama hız (km/s)."""
        v = np.asarray(v_osrm, dtype=float)
        if self.is_neutral or (not self.segments and self.affected_share <= 1e-9):
            return v
        v_aff = v * (1.0 - self.beta_speed * self.rdi)
        if self.speed_limit_kmh is not None:
            v_aff = np.minimum(v_aff, float(self.speed_limit_kmh))
        v_aff = np.maximum(v_aff, 20.0)
        s = self.affected_share
        with np.errstate(divide="ignore", invalid="ignore"):
            v_eff = np.where(v > 0, 1.0 / ((1.0 - s) / np.maximum(v, 1e-6) + s / v_aff), v)
        return np.clip(v_eff, 20.0, 140.0)

    def _node_positions_km(self, net: Network) -> np.ndarray:
        """Her düğümün başlangıçtan yaklaşık koridor km konumu."""
        km = np.asarray(net.km, dtype=float)
        pos = np.zeros(net.n, dtype=float)
        pos[ORIGIN] = 0.0
        pos[DEST] = float(km[ORIGIN, DEST])
        for i in range(2, net.n):
            pos[i] = float(km[ORIGIN, i])
        return pos

    def crr_multiplier_matrix(self, net: Network) -> float | np.ndarray:
        """Kenar bazlı (N × N) yuvarlanma direnci çarpanı (segment yoksa skaler döndürür)."""
        if not self.segments:
            return self.crr_multiplier()
        pos = self._node_positions_km(net)
        mat = np.ones((net.n, net.n), dtype=float)
        for u in range(net.n):
            for v in range(net.n):
                if u == v:
                    continue
                lo, hi = (pos[u], pos[v]) if pos[u] <= pos[v] else (pos[v], pos[u])
                span = max(1e-6, hi - lo)
                extra = 0.0
                for seg in self.segments:
                    ov = max(0.0, min(hi, seg.end_km) - max(lo, seg.start_km))
                    if ov > 0.0:
                        share = min(1.0, ov / span)
                        extra += self.alpha_crr * seg.rdi * share
                mat[u, v] = 1.0 + extra
        if self.rdi > 1e-9 and self.affected_share > 1e-9:
            global_crr = 1.0 + self.alpha_crr * self.rdi * self.affected_share
            mat = np.maximum(mat, global_crr)
            np.fill_diagonal(mat, 1.0)
        return mat

    def effective_speed_matrix(self, net: Network, v_osrm: np.ndarray) -> np.ndarray:
        """Kenar bazlı (N × N) etkin hız matrisi (segment varsa yalnız örtüşen kenarlar yavaşlar)."""
        v_arr = np.asarray(v_osrm, dtype=float)
        if not self.segments:
            return self.effective_speed_kmh(v_arr)
        pos = self._node_positions_km(net)
        out = v_arr.copy()
        for u in range(net.n):
            for v in range(net.n):
                if u == v or v_arr[u, v] <= 0.0:
                    continue
                lo, hi = (pos[u], pos[v]) if pos[u] <= pos[v] else (pos[v], pos[u])
                span = max(1e-6, hi - lo)
                base_v = float(v_arr[u, v])
                inv_v_sum = 0.0
                covered = 0.0
                for seg in self.segments:
                    ov = max(0.0, min(hi, seg.end_km) - max(lo, seg.start_km))
                    if ov <= 0.0:
                        continue
                    sh = min(1.0 - covered, ov / span)
                    if sh <= 0.0:
                        continue
                    v_seg = base_v * (1.0 - self.beta_speed * seg.rdi)
                    if seg.speed_limit_kmh is not None:
                        v_seg = min(v_seg, float(seg.speed_limit_kmh))
                    v_seg = max(20.0, v_seg)
                    inv_v_sum += sh / v_seg
                    covered += sh
                if covered > 0.0:
                    inv_v_sum += (1.0 - covered) / max(base_v, 1e-6)
                    out[u, v] = float(np.clip(1.0 / max(inv_v_sum, 1e-6), 20.0, 140.0))
        if (self.rdi > 1e-9 or self.speed_limit_kmh is not None) and self.affected_share > 1e-9:
            global_v = self.effective_speed_kmh(v_arr)
            out = np.minimum(out, global_v)
        return out

    def to_dict(self) -> dict:
        return {
            "rdi": round(self.rdi, 3),
            "speed_limit_kmh": self.speed_limit_kmh,
            "affected_share": round(self.affected_share, 2),
            "crr_multiplier": round(self.crr_multiplier(), 3),
            "segments": [s.to_dict() for s in self.segments],
        }


def apply_road_conditions(net: Network, rc: RoadConditions | None) -> Network:
    """Yol koşullarına göre güncellenmiş sürüş süresi matrisli yeni bir `Network` görünümü döndürür."""
    if rc is None or rc.is_neutral:
        return net
    km = np.asarray(net.km, dtype=float)
    mins = np.asarray(net.minutes, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_osrm = np.where(mins > 0, km / (mins / 60.0), 90.0)
    v_eff = rc.effective_speed_matrix(net, v_osrm)
    with np.errstate(divide="ignore", invalid="ignore"):
        new_mins = np.where((km > 0) & (mins > 0), km / v_eff * 60.0, mins)
    np.fill_diagonal(new_mins, 0.0)
    return Network(
        net.origin,
        net.dest,
        list(net.stations),
        km,
        new_mins,
        meta={**net.meta, "road_conditions": rc.to_dict()},
    )


def corridor_risk_markers(net: Network, rc: RoadConditions | None) -> list[dict]:
    """Haritada gösterilecek GPS/km-segment veya küresel yol riski işaretçilerini üretir."""
    if rc is None or rc.is_neutral:
        return []
    geom = net.meta.get("route_geometry") or []
    route_km = max(1.0, float(net.km[ORIGIN, DEST]))

    if rc.segments:
        markers = []
        for idx, seg in enumerate(rc.segments, start=1):
            mid_km = 0.5 * (seg.start_km + seg.end_km)
            if seg.lat is not None and seg.lon is not None:
                lat, lon = float(seg.lat), float(seg.lon)
            elif len(geom) >= 2:
                frac = max(0.0, min(1.0, mid_km / route_km))
                pt = geom[min(len(geom) - 1, int(round(frac * (len(geom) - 1))))]
                lat, lon = float(pt[0]), float(pt[1])
            else:
                frac = max(0.0, min(1.0, mid_km / route_km))
                lat = net.origin[0] + frac * (net.dest[0] - net.origin[0])
                lon = net.origin[1] + frac * (net.dest[1] - net.origin[1])
            sev = "yüksek" if seg.rdi >= 0.52 else ("orta" if seg.rdi >= 0.22 else "düşük")
            parts = [f"{seg.start_km:.0f}–{seg.end_km:.0f} km"]
            if seg.label:
                parts.append(seg.label)
            if seg.rdi > 0:
                parts.append(f"RDI %{int(round(seg.rdi * 100))} ({sev})")
            if seg.speed_limit_kmh is not None:
                parts.append(f"{int(round(seg.speed_limit_kmh))} km/s")
            markers.append({
                "id": f"SEG-RISK-{idx}",
                "lat": lat,
                "lon": lon,
                "start_km": round(seg.start_km, 1),
                "end_km": round(seg.end_km, 1),
                "severity": sev,
                "rdi": round(seg.rdi, 3),
                "speed_limit_kmh": seg.speed_limit_kmh,
                "crr_multiplier": round(1.0 + rc.alpha_crr * seg.rdi, 3),
                "label": " · ".join(parts),
            })
        return markers

    if len(geom) < 4:
        pts = [((net.origin[0] + net.dest[0]) / 2.0, (net.origin[1] + net.dest[1]) / 2.0)]
    else:
        fractions = (0.28, 0.55, 0.78) if rc.rdi >= 0.45 else (0.42, 0.68)
        pts = [tuple(geom[min(len(geom) - 1, int(len(geom) * f))]) for f in fractions]

    markers = []
    severity = "yüksek" if rc.rdi >= 0.52 else ("orta" if rc.rdi >= 0.22 else "düşük")
    for idx, (lat, lon) in enumerate(pts, start=1):
        label_parts = []
        if rc.rdi > 0:
            label_parts.append(f"Yol Hasarı RDI %{int(round(rc.rdi * 100))} ({severity})")
        if rc.speed_limit_kmh is not None:
            label_parts.append(f"Hız Levhası {int(round(rc.speed_limit_kmh))} km/s")
        markers.append({
            "id": f"RISK-{idx}",
            "lat": float(lat),
            "lon": float(lon),
            "severity": severity,
            "rdi": round(rc.rdi, 3),
            "speed_limit_kmh": rc.speed_limit_kmh,
            "crr_multiplier": round(rc.crr_multiplier(), 3),
            "label": " · ".join(label_parts),
        })
    return markers
