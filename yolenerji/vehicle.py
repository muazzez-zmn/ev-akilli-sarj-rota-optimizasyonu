"""Araç profili ve SoC'ye bağlı enerji/şarj modeli (issue #7).

Varsayımlar (raporda yazılır)
-----------------------------
* Tüketim sabittir (kWh/100 km). Hız/yol profiline bağlı tüketim sonraki adımdır.
* DC şarj gücü = min(istasyon gücü, araç azami DC gücü × e(SoC)); e(SoC) parçalı doğrusal
  bir "eğri katsayısıdır" (0–1). Profiller jeneriktir, belirli bir üretici modelini temsil etmez.
* AC istasyonlarda güç = min(istasyon gücü, araç dahili şarj cihazı gücü), SoC'den bağımsız.
* Şebekeden çekilen enerji = bataryaya giren enerji / verim. Ücret şebekeden çekilen kWh üzerinden.
* Her şarj durağına sabit bağlanma/ödeme süresi eklenir.
"""
from dataclasses import dataclass, field

import numpy as np

DC_CONNECTORS = {"CCS2", "CHADEMO"}
AC_CONNECTORS = {"TYPE2"}


@dataclass(frozen=True)
class Vehicle:
    name: str
    usable_kwh: float
    consumption_kwh_per_100km: float
    max_dc_kw: float
    max_ac_kw: float = 11.0
    connectors: frozenset = field(default_factory=lambda: frozenset({"CCS2", "TYPE2"}))
    # (SoC %, eğri katsayısı) — SoC arttıkça BMS gücü kısar
    curve: tuple = ((0, 0.80), (10, 1.0), (50, 1.0), (70, 0.75), (80, 0.55), (90, 0.30), (100, 0.10))
    charge_efficiency: float = 0.92
    plug_overhead_min: float = 3.0

    def __post_init__(self):
        if self.usable_kwh <= 0 or self.consumption_kwh_per_100km <= 0 or self.max_dc_kw <= 0:
            raise ValueError("Batarya, tüketim ve güç pozitif olmalı")
        socs = [p[0] for p in self.curve]
        if socs != sorted(socs) or socs[0] != 0 or socs[-1] != 100:
            raise ValueError("Eğri 0'dan 100'e artan SoC noktalarıyla tanımlanmalı")
        if not all(0 < p[1] <= 1 for p in self.curve):
            raise ValueError("Eğri katsayıları (0, 1] aralığında olmalı")

    # ---------------------------------------------------------------- sürüş
    def energy_kwh(self, km: float) -> float:
        return km * self.consumption_kwh_per_100km / 100.0

    def soc_used(self, km: float) -> float:
        """km yol için harcanan SoC (yüzde puan)."""
        return 100.0 * self.energy_kwh(km) / self.usable_kwh

    def range_km(self, soc_from: float, soc_floor: float) -> float:
        return max(0.0, soc_from - soc_floor) / 100.0 * self.usable_kwh / self.consumption_kwh_per_100km * 100.0

    # ---------------------------------------------------------------- şarj
    def compatible(self, station_connectors) -> bool:
        return bool(self.connectors & set(station_connectors))

    def power_kw(self, soc: float, station_kw: float, dc: bool) -> float:
        """Bataryaya giren anlık güç (kW)."""
        if not dc:
            return min(station_kw, self.max_ac_kw)
        xs, ys = zip(*self.curve)
        factor = float(np.interp(soc, xs, ys))
        return min(station_kw, self.max_dc_kw * factor)

    def _table(self, station_kw: float, dc: bool, step: float = 0.25):
        """0'dan her SoC'ye kümülatif şarj süresi (saat); istasyon gücü başına önbelleklenir."""
        key = (round(station_kw, 3), dc, step)
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            edges = np.arange(0.0, 100.0 + step / 2, step)
            mids = (edges[:-1] + edges[1:]) / 2
            powers = np.array([self.power_kw(s, station_kw, dc) for s in mids])
            hours = (step / 100.0 * self.usable_kwh) / powers
            cache[key] = (edges, np.concatenate([[0.0], np.cumsum(hours)]))
        return cache[key]

    def charge_fast(self, soc_from: float, soc_to: float, station_kw: float, dc: bool):
        """`charge` ile aynı sonuç; önceden hesaplanmış kümülatif tablodan doğrusal ara değerleme."""
        if soc_to <= soc_from + 1e-9:
            return 0.0, 0.0
        edges, cum = self._table(station_kw, dc)
        hours = float(np.interp(soc_to, edges, cum) - np.interp(soc_from, edges, cum))
        grid_kwh = (soc_to - soc_from) / 100.0 * self.usable_kwh / self.charge_efficiency
        return hours * 60.0 + self.plug_overhead_min, grid_kwh

    def charge(self, soc_from: float, soc_to: float, station_kw: float, dc: bool, step: float = 0.5):
        """soc_from → soc_to şarj. Dönüş: (dakika, şebekeden çekilen kWh). Bağlanma süresi dahil.

        Süre, SoC adımları boyunca dE / P(SoC) toplamıyla (sayısal integral, orta nokta) hesaplanır.
        """
        if soc_to <= soc_from + 1e-9:
            return 0.0, 0.0
        if not 0 <= soc_from <= 100 or not 0 <= soc_to <= 100:
            raise ValueError("SoC 0–100 aralığında olmalı")
        edges = np.append(np.arange(soc_from, soc_to, step), soc_to)
        mids = (edges[:-1] + edges[1:]) / 2
        dsoc = np.diff(edges)
        powers = np.array([self.power_kw(s, station_kw, dc) for s in mids])
        if (powers <= 0).any():
            raise ValueError("Şarj gücü sıfır")
        battery_kwh = dsoc / 100.0 * self.usable_kwh
        hours = float((battery_kwh / powers).sum())
        grid_kwh = float(battery_kwh.sum()) / self.charge_efficiency
        return hours * 60.0 + self.plug_overhead_min, grid_kwh


# Jenerik profiller — sınıf temsilcisi, belirli bir marka/model değildir.
PROFILES = {
    "kompakt": Vehicle("Kompakt (50 kWh)", usable_kwh=50, consumption_kwh_per_100km=16.0, max_dc_kw=100),
    "orta": Vehicle("Orta (72 kWh)", usable_kwh=72, consumption_kwh_per_100km=18.0, max_dc_kw=150),
    "uzun": Vehicle("Uzun menzil (85 kWh)", usable_kwh=85, consumption_kwh_per_100km=19.0, max_dc_kw=170),
}
