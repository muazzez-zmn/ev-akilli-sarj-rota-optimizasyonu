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


# Jenerik baz çizgi profiller (v2/v3 deney uyumluluğu) + Türkiye pazarı gerçek EV kataloğu (Issue #33).
# Gerçek araç verileri üretici teknik föyleri ve EV-Database (2025–2026) WLTP / DC şarj eğrilerinden derlenmiştir.
PROFILES = {
    "kompakt": Vehicle("Kompakt (50 kWh)", usable_kwh=50, consumption_kwh_per_100km=16.0, max_dc_kw=100),
    "orta": Vehicle("Orta (72 kWh)", usable_kwh=72, consumption_kwh_per_100km=18.0, max_dc_kw=150),
    "uzun": Vehicle("Uzun menzil (85 kWh)", usable_kwh=85, consumption_kwh_per_100km=19.0, max_dc_kw=170),
    "togg_t10x_v1": Vehicle(
        "Togg T10X V1 Standart (52,4 kWh)",
        usable_kwh=52.4, consumption_kwh_per_100km=16.7, max_dc_kw=180, max_ac_kw=11.0,
        curve=((0, 0.78), (15, 1.00), (45, 0.96), (65, 0.72), (80, 0.48), (90, 0.25), (100, 0.08)),
    ),
    "togg_t10x_v2": Vehicle(
        "Togg T10X V2 Uzun Menzil (88,5 kWh)",
        usable_kwh=88.5, consumption_kwh_per_100km=16.9, max_dc_kw=180, max_ac_kw=11.0,
        curve=((0, 0.80), (15, 1.00), (50, 0.98), (70, 0.74), (80, 0.52), (90, 0.28), (100, 0.09)),
    ),
    "tesla_model_y_rwd": Vehicle(
        "Tesla Model Y RWD LFP (57,5 kWh)",
        usable_kwh=57.5, consumption_kwh_per_100km=15.7, max_dc_kw=170, max_ac_kw=11.0,
        curve=((0, 0.85), (10, 1.00), (35, 0.92), (55, 0.65), (75, 0.45), (90, 0.24), (100, 0.09)),
    ),
    "tesla_model_y_lr": Vehicle(
        "Tesla Model Y Long Range (75,0 kWh)",
        usable_kwh=75.0, consumption_kwh_per_100km=16.9, max_dc_kw=250, max_ac_kw=11.0,
        curve=((0, 0.88), (10, 1.00), (30, 0.88), (50, 0.58), (70, 0.36), (80, 0.26), (90, 0.16), (100, 0.06)),
    ),
    "byd_atto3": Vehicle(
        "BYD Atto 3 Blade LFP (60,5 kWh)",
        usable_kwh=60.5, consumption_kwh_per_100km=15.6, max_dc_kw=88, max_ac_kw=11.0,
        curve=((0, 0.90), (10, 1.00), (55, 0.96), (75, 0.78), (85, 0.55), (95, 0.25), (100, 0.10)),
    ),
    "renault_megane_etech": Vehicle(
        "Renault Megane E-Tech EV60 (60,0 kWh)",
        usable_kwh=60.0, consumption_kwh_per_100km=16.1, max_dc_kw=130, max_ac_kw=22.0,
        curve=((0, 0.85), (15, 1.00), (40, 0.82), (65, 0.56), (80, 0.40), (90, 0.22), (100, 0.08)),
    ),
    "hyundai_ioniq5_lr": Vehicle(
        "Hyundai Ioniq 5 800V LR (77,4 kWh)",
        usable_kwh=77.4, consumption_kwh_per_100km=17.0, max_dc_kw=233, max_ac_kw=11.0,
        curve=((0, 0.85), (10, 1.00), (55, 0.96), (75, 0.78), (80, 0.62), (90, 0.22), (100, 0.08)),
    ),
    "volvo_ex30_er": Vehicle(
        "Volvo EX30 Extended Range (64,0 kWh)",
        usable_kwh=64.0, consumption_kwh_per_100km=17.0, max_dc_kw=153, max_ac_kw=11.0,
        curve=((0, 0.82), (10, 1.00), (45, 0.90), (65, 0.68), (80, 0.46), (90, 0.25), (100, 0.09)),
    ),
    "mg4_comfort": Vehicle(
        "MG4 Electric Comfort (61,7 kWh)",
        usable_kwh=61.7, consumption_kwh_per_100km=16.0, max_dc_kw=135, max_ac_kw=11.0,
        curve=((0, 0.85), (15, 1.00), (55, 0.92), (75, 0.66), (85, 0.42), (95, 0.18), (100, 0.08)),
    ),
}
