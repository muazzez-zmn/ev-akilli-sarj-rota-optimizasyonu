"""İstasyon ve yol ağı (issue #3, #6).

Ağ, bir senaryonun aday düğümlerinden oluşan tam bir mesafe/süre matrisidir:
düğüm 0 = başlangıç, düğüm 1 = varış, 2.. = aday şarj istasyonları. Gerçek veride matris
OSRM `table` servisinden gelir (scripts/build_network.py). Testler ve çevrimdışı gösterim için
`synthetic_corridor` AÇIKÇA SENTETİK bir koridor üretir; bu veriyle sonuç raporlanmaz.
"""
from dataclasses import dataclass, field
import math

import numpy as np

ORIGIN, DEST = 0, 1


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    lat: float
    lon: float
    operator: str
    power_kw: float
    dc: bool
    connectors: frozenset
    price_try_per_kwh: float
    data_age_days: float = float("nan")
    source: str = "sentetik"

    def __post_init__(self):
        if not (0 < self.power_kw <= 400):
            raise ValueError(f"{self.id}: fiziksel olmayan güç {self.power_kw}")
        if not self.price_try_per_kwh > 0:
            raise ValueError(f"{self.id}: fiyat pozitif olmalı")
        if not self.connectors:
            raise ValueError(f"{self.id}: konektör yok")


@dataclass
class Network:
    """Düğüm koordinatları + km ve dakika matrisleri. stations[i] ↔ düğüm i+2."""
    origin: tuple
    dest: tuple
    stations: list
    km: np.ndarray
    minutes: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.stations) + 2
        if self.km.shape != (n, n) or self.minutes.shape != (n, n):
            raise ValueError("Matris boyutu düğüm sayısıyla uyuşmuyor")
        if (self.km < 0).any() or (self.minutes < 0).any():
            raise ValueError("Negatif mesafe/süre")

    @property
    def n(self):
        return len(self.stations) + 2

    def station(self, node: int) -> Station | None:
        return self.stations[node - 2] if node >= 2 else None

    def label(self, node: int) -> str:
        return {ORIGIN: "Başlangıç", DEST: "Varış"}.get(node) or self.stations[node - 2].name

    def coords(self, node: int):
        if node == ORIGIN:
            return self.origin
        if node == DEST:
            return self.dest
        s = self.stations[node - 2]
        return (s.lat, s.lon)


def haversine_km(a, b):
    r = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def synthetic_corridor(length_km=450, n_stations=14, seed=0, road_factor=1.2, speed_kmh=95):
    """Test/gösterim için SENTETİK koridor: başlangıç (0,0) → varış (0, length) civarı.

    İstasyonlar koridor boyunca rastgele konumlarda, küçük yanal sapmalarla; mesafe =
    kuş uçuşu × road_factor. Güç, fiyat ve konektörler gerçekçi aralıklardan seçilir.
    """
    rng = np.random.default_rng(seed)
    deg = length_km / 111.0
    origin, dest = (39.0, 30.0), (39.0, 30.0 + deg / math.cos(math.radians(39.0)))
    stations = []
    for i, pos in enumerate(np.sort(rng.uniform(0.08, 0.92, n_stations))):
        lat = 39.0 + rng.normal(0, 0.05)
        lon = origin[1] + pos * (dest[1] - origin[1])
        dc = rng.random() < 0.8
        power = float(rng.choice([50, 60, 120, 180])) if dc else 22.0
        price = float(rng.uniform(9.5, 12.5)) if dc else float(rng.uniform(6.5, 8.5))
        conn = frozenset({"CCS2"} | ({"CHADEMO"} if rng.random() < 0.3 else set())) if dc else frozenset({"TYPE2"})
        stations.append(Station(f"S{i:02d}", f"İstasyon {i:02d}", lat, lon, f"Op{i % 4}", power, dc, conn,
                                round(price, 2), data_age_days=float(rng.integers(1, 400))))
    pts = [origin, dest] + [(s.lat, s.lon) for s in stations]
    n = len(pts)
    km = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                km[i, j] = haversine_km(pts[i], pts[j]) * road_factor
    minutes = km / speed_kmh * 60.0
    return Network(origin, dest, stations, km, minutes, meta={"source": "sentetik", "seed": seed})
