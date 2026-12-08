"""Batarya yıpranma maliyeti: şarj oturumunun batarya ömründen tükettiği payın TL karşılığı.

Model
-----
* Taban maliyet: bataryaya giren her kWh, paketin ömür boyu alabileceği toplam enerjinin bir
  payını tüketir: taban (TL/kWh) = paket birim fiyatı (TL/kWh) / ömür boyu eşdeğer tam döngü.
  Paket fiyatı BNEF 2025 anketinden (BEV paketleri ortalaması 99 $/kWh), döviz kuru Aralık 2026
  (≈51 TL/$). Ömür boyu eşdeğer döngü (varsayılan 1500, %80 kapasiteye kadar) duyarlılık
  analizinde değiştirilir.
* Şarj hızı (C-oranı) etkisi: Wang ve ark. (2011) yarı ampirik modelindeki C-oranı terimi
  Q_kayıp ∝ exp((−E_a + 370,3·C) / (R·T)). Bu terimden, referans C/2'ye göre göreli stres
  çarpanı s(C) = exp(370,3·(C − 0,5) / (R·T)) alınır; T = 298,15 K (25 °C batarya, varsayım).
  C anlık şarj gücünün kullanılabilir kapasiteye oranıdır (P / E_kullanılabilir).
* Oturum maliyeti = ∫ taban · s(C(SoC)) dE; SoC'ye bağlı şarj eğrisi boyunca sayısal integral.

Sınırlılık: Wang modeli LFP hücreler içindir; NMC paketlerde C-oranı etkisinin büyüklüğü farklı
olabilir. Model, mutlak ömür tahmini için değil, stratejileri aynı ölçekte karşılaştırmak içindir.
"""
from dataclasses import dataclass

import numpy as np

R = 8.314
WANG_CRATE_J = 370.3
C_REF = 0.5
PACK_USD_PER_KWH = 99.0     # BNEF 2025, BEV paket ortalaması
USD_TRY = 51.0              # Aralık 2026
EFC_TO_EOL = 1500.0         # %80 kapasiteye kadar eşdeğer tam döngü (varsayım)


def crate_stress(c_rate, temp_k: float = 298.15):
    return np.exp(WANG_CRATE_J * (np.asarray(c_rate, dtype=float) - C_REF) / (R * temp_k))


@dataclass(frozen=True)
class WearModel:
    pack_usd_per_kwh: float = PACK_USD_PER_KWH
    usd_try: float = USD_TRY
    efc_to_eol: float = EFC_TO_EOL
    temp_k: float = 298.15
    crate_effect: bool = True  # False: yalnız taban (hızdan bağımsız) yıpranma

    @property
    def base_try_per_kwh(self) -> float:
        return self.pack_usd_per_kwh * self.usd_try / self.efc_to_eol

    def _table(self, vehicle, station_kw: float, dc: bool, step: float = 0.25):
        """0'dan her SoC'ye kümülatif yıpranma (TL); araç × istasyon gücü başına önbelleklenir."""
        cache = _CACHE
        key = (id(self), vehicle.name, vehicle.usable_kwh, round(station_kw, 3), dc, step)
        if key not in cache:
            edges = np.arange(0.0, 100.0 + step / 2, step)
            mids = (edges[:-1] + edges[1:]) / 2
            kwh = np.full(len(mids), step / 100.0 * vehicle.usable_kwh)
            if self.crate_effect:
                power = np.array([vehicle.power_kw(s, station_kw, dc) for s in mids])
                stress = crate_stress(power / vehicle.usable_kwh, self.temp_k)
            else:
                stress = np.ones_like(kwh)
            cache[key] = (edges, np.concatenate([[0.0], np.cumsum(kwh * stress)]) * self.base_try_per_kwh)
        return cache[key]

    def session_try(self, vehicle, soc_from: float, soc_to: float, station_kw: float, dc: bool):
        """soc_from → soc_to şarjının yıpranma maliyeti (TL)."""
        if soc_to <= soc_from + 1e-9:
            return 0.0
        edges, cum = self._table(vehicle, station_kw, dc)
        return float(np.interp(soc_to, edges, cum) - np.interp(soc_from, edges, cum))


_CACHE: dict = {}
