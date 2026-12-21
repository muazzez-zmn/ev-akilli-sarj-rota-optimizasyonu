"""Şebeke karbon yoğunluğu ve şarjın CO2 salımı (karbon farkındalıklı şarj).

Bir şarj oturumunun salımı = şebekeden çekilen kWh × o saatteki ortalama şebeke yoğunluğu (gCO2e/kWh).
Yoğunluk, EPİAŞ Şeffaflık Platformu'nun kaynak bazında saatlik üretim verisinden
`scripts/fetch_epias.py` ile hesaplanır ve `data/carbon/tr_hourly.csv` (ay, saat, gCO2e/kWh) olarak saklanır.

Kaynak başına salım faktörleri IPCC AR5 WG3 Ek III (Tablo A.III.2) yaşam döngüsü medyanlarıdır.
Bu yaklaşım "ortalama" (attributional) yoğunluktur; ek bir yükün tetiklediği "marjinal" santralin
salımı değildir. Bu ayrım raporda sınırlılık olarak belirtilir.

Saatlik veri yoksa `ConstantCarbon` kullanılır: Türkiye elektrik sektörü için 2023 yılında
411 gCO2/kWh (Climate Analytics, 1.5°C ulusal yol haritası). Bu durumda saat seçimi salımı değiştirmez.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# IPCC AR5 WG3 Annex III, Table A.III.2 — yaşam döngüsü medyanı, gCO2e/kWh
IPCC_LIFECYCLE = {
    "coal": 820, "lignite": 820, "gas": 490, "biomass": 230, "solar": 48, "geothermal": 38,
    "hydro": 24, "nuclear": 12, "wind": 11,
    "oil": 650,  # IPCC tablosunda yok; fuel-oil için varsayım (payı çok küçük)
}
TR_2023_GCO2_PER_KWH = 411.0


class ConstantCarbon:
    """Saatten bağımsız sabit yoğunluk (saatlik veri yokken ve ablasyonda)."""

    def __init__(self, g_per_kwh: float = TR_2023_GCO2_PER_KWH, source="Climate Analytics (2023 TR ortalaması)"):
        self.value, self.source = float(g_per_kwh), source

    def intensity(self, hour: float, month: int | None = None) -> float:
        return self.value

    def mean(self) -> float:
        return self.value


class HourlyCarbon:
    """Ay × saat tablosu (gCO2e/kWh). `month` verilmezse yıllık saat ortalaması kullanılır."""

    def __init__(self, table: pd.DataFrame, source="EPİAŞ Şeffaflık Platformu + IPCC AR5"):
        need = {"month", "hour", "g_per_kwh"}
        if not need <= set(table.columns):
            raise ValueError(f"Karbon tablosunda {need} sütunları olmalı")
        t = table.copy()
        if not (t.g_per_kwh > 0).all():
            raise ValueError("Yoğunluk pozitif olmalı")
        self.by_month = t.pivot_table(index="month", columns="hour", values="g_per_kwh").reindex(columns=range(24))
        if self.by_month.isna().any().any():
            raise ValueError("Ay × saat tablosunda boşluk var")
        self.yearly = self.by_month.mean(axis=0).to_numpy()
        self.source = source

    @classmethod
    def load(cls, path="data/carbon/tr_hourly.csv"):
        return cls(pd.read_csv(path))

    def _row(self, month):
        return self.yearly if month is None else self.by_month.loc[int(month)].to_numpy()

    def intensity(self, hour: float, month: int | None = None) -> float:
        row = self._row(month)
        h = hour % 24
        lo, frac = int(h), h - int(h)
        return float(row[lo] * (1 - frac) + row[(lo + 1) % 24] * frac)

    def mean(self, month: int | None = None) -> float:
        return float(np.mean(self._row(month)))


DEFAULT_CARBON_PATH = Path(__file__).resolve().parents[1] / "data" / "carbon" / "tr_hourly.csv"


def load_carbon(path=None):
    """Saatlik tablo varsa onu, yoksa sabit 2023 ortalamasını döndürür (CWD'den bağımsız)."""
    p = DEFAULT_CARBON_PATH if path is None else Path(path)
    if not p.exists() and not p.is_absolute():
        alt = Path(__file__).resolve().parents[1] / p
        if alt.exists():
            p = alt
    return HourlyCarbon.load(p) if p.exists() else ConstantCarbon()


def mix_intensity(generation_mwh: dict) -> float:
    """Kaynak bazında üretimden (MWh) ortalama yoğunluk (gCO2e/kWh)."""
    total = sum(v for v in generation_mwh.values() if v and v > 0)
    if total <= 0:
        raise ValueError("Toplam üretim sıfır")
    emis = sum(IPCC_LIFECYCLE[k] * v for k, v in generation_mwh.items() if v and v > 0)
    return emis / total
