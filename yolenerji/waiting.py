"""Şarj istasyonunda bekleme modeli (issue #9 arayüzü).

`minutes(station, hour)` → beklenen bekleme (dk). ACN-Data'dan öğrenilen model (#9) aynı arayüzü
uygular. ACN verisi gelene kadar kullanılan `SyntheticHourly` AÇIKÇA SENTETİK bir senaryodur:
gün içi iki tepe (08–10, 17–20) ve yüksek güçlü DC istasyonlarda daha yüksek talep varsayar.
"""
import numpy as np

# 24 saatlik göreli yoğunluk (0–1); sentetik senaryo varsayımı
DEFAULT_PROFILE = np.array([0.05, 0.03, 0.02, 0.02, 0.03, 0.08, 0.2, 0.45, 0.75, 0.7, 0.5, 0.45,
                            0.55, 0.6, 0.55, 0.5, 0.65, 0.9, 1.0, 0.85, 0.6, 0.4, 0.2, 0.1])


class ConstantWaiting:
    """Saat bilgisiz sabit bekleme (baz çizgi c)."""

    def __init__(self, minutes: float):
        self.value = float(minutes)

    def minutes(self, station, hour: float) -> float:
        return self.value


class SyntheticHourly:
    """Saat ve istasyona bağlı sentetik bekleme: tepe dk × profil(saat) × istasyon çarpanı."""

    def __init__(self, peak_minutes=25.0, profile=DEFAULT_PROFILE, seed=0):
        self.peak = float(peak_minutes)
        self.profile = np.asarray(profile, dtype=float)
        if self.profile.shape != (24,):
            raise ValueError("Profil 24 saatlik olmalı")
        self.seed = seed

    def multiplier(self, station) -> float:
        # istasyon kimliğinden türetilen kararlı çarpan; yüksek güçlü DC daha talepli
        cache = self.__dict__.setdefault("_mult", {})
        key = (station.id, station.dc, station.power_kw)
        if key not in cache:
            h = sum(ord(c) for c in station.id) + self.seed * 7919
            base = 0.6 + (h % 61) / 60.0  # 0.6–1.6
            cache[key] = base * (1.2 if station.dc and station.power_kw >= 120 else 1.0)
        return cache[key]

    def minutes(self, station, hour: float) -> float:
        h = hour % 24
        lo, frac = int(h), h - int(h)
        level = self.profile[lo] * (1 - frac) + self.profile[(lo + 1) % 24] * frac
        return self.peak * level * self.multiplier(station)

    def mean_minutes(self, station) -> float:
        return self.peak * float(self.profile.mean()) * self.multiplier(station)
