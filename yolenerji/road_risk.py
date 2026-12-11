"""Yol hasarı (RDI) ve trafik işareti hız sınırının fiziksel enerji/süre modeline köprüsü (v4 #26).

`road_vision.py` çıktısı olan Yol Hasar İndeksi (`rdi ∈ [0, 1]`) ve tespit edilen hız sınırı
(`speed_limit_kmh`), `EnergyModel` ve `Network` üzerindeki kenar hızı ile yuvarlanma direncine
yansıtılır:

  * Bozuk zeminde yuvarlanma direnci çarpanı:
        crr_mult = 1 + alpha_crr · rdi · affected_share
  * Hasarlı kesimdeki güvenli hız:
        v_aff = min(v_osrm · (1 − beta_speed · rdi), speed_limit_kmh)
  * Tüm kenar ortalama hızı (harmonik ortalama):
        v_eff = 1 / ((1 − s) / v_osrm + s / v_aff)

`rdi = 0` ve `speed_limit_kmh = None` durumunda model v3 ile birebir aynı sonucu verir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import Network


@dataclass(frozen=True)
class RoadConditions:
    """Bir koridorda algılanan yol yüzeyi hasarı ve hız sınırı koşulları."""

    rdi: float = 0.0
    speed_limit_kmh: float | None = None
    affected_share: float = 0.50
    alpha_crr: float = 0.45
    beta_speed: float = 0.25

    def __post_init__(self):
        if not 0.0 <= self.rdi <= 1.0:
            raise ValueError("rdi 0–1 aralığında olmalı")
        if not 0.0 <= self.affected_share <= 1.0:
            raise ValueError("affected_share 0–1 aralığında olmalı")
        if self.speed_limit_kmh is not None and not 20.0 <= self.speed_limit_kmh <= 140.0:
            raise ValueError("speed_limit_kmh 20–140 km/s aralığında olmalı")

    @property
    def is_neutral(self) -> bool:
        return self.rdi <= 1e-9 and self.speed_limit_kmh is None

    def crr_multiplier(self) -> float:
        """Yuvarlanma direnci artış çarpanı (≥ 1,0)."""
        return 1.0 + self.alpha_crr * self.rdi * self.affected_share

    def effective_speed_kmh(self, v_osrm):
        """Hasar ve hız levhası sonrası etkin ortalama hız (km/s)."""
        v = np.asarray(v_osrm, dtype=float)
        if self.is_neutral or self.affected_share <= 1e-9:
            return v
        v_aff = v * (1.0 - self.beta_speed * self.rdi)
        if self.speed_limit_kmh is not None:
            v_aff = np.minimum(v_aff, float(self.speed_limit_kmh))
        v_aff = np.maximum(v_aff, 20.0)
        s = self.affected_share
        with np.errstate(divide="ignore", invalid="ignore"):
            v_eff = np.where(v > 0, 1.0 / ((1.0 - s) / np.maximum(v, 1e-6) + s / v_aff), v)
        return np.clip(v_eff, 20.0, 140.0)

    def to_dict(self) -> dict:
        return {
            "rdi": round(self.rdi, 3),
            "speed_limit_kmh": self.speed_limit_kmh,
            "affected_share": round(self.affected_share, 2),
            "crr_multiplier": round(self.crr_multiplier(), 3),
        }


def apply_road_conditions(net: Network, rc: RoadConditions | None) -> Network:
    """Yol koşullarına göre güncellenmiş sürüş süresi matrisli yeni bir `Network` görünümü döndürür."""
    if rc is None or rc.is_neutral:
        return net
    km = np.asarray(net.km, dtype=float)
    mins = np.asarray(net.minutes, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_osrm = np.where(mins > 0, km / (mins / 60.0), 90.0)
    v_eff = rc.effective_speed_kmh(v_osrm)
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
    """Haritada gösterilecek yol hasarı / hız sınırı uyarı işaretçilerini koridor geometrisinden üretir."""
    if rc is None or rc.is_neutral:
        return []
    geom = net.meta.get("route_geometry") or []
    if len(geom) < 4:
        pts = [
            ((net.origin[0] + net.dest[0]) / 2.0, (net.origin[1] + net.dest[1]) / 2.0),
        ]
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
