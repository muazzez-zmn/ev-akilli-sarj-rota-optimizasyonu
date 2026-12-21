"""Fiziksel enerji modeli: yol eğimi, hız ve dış sıcaklığa bağlı kenar tüketimi.

v2'deki sabit tüketim (kWh/100 km) yerine her kenar (u → v) için tüketim hesaplanır:

    E = k · [ (m·g·C_rr + ½·ρ·C_dA·v²) · d / η_s ] · f_T(T)      (yuvarlanma + aerodinamik)
      + m·g·Δh / η_s          (Δh > 0, tırmanış)
      + m·g·Δh · η_rej        (Δh < 0, inişte rejeneratif frenle geri kazanım)
      + P_iklim(T) · t        (ısıtma / klima)

* v = kenarın ortalama hızı (OSRM mesafe / süre); d = mesafe; Δh = düğüm yükseklik farkı.
* k: kalibrasyon katsayısı. Düz yolda, `V_REF_KMH` hızında, 23,9 °C'de ve iklimlendirme kapalıyken
  tüketim aracın nominal değerine (Vehicle.consumption_kwh_per_100km) eşit olacak biçimde seçilir.
  Böylece fizik modeli, profillerin nominal tüketimiyle tutarlı kalır.
* Sıcaklık etkisi AAA (2019) menzil testinden kalibre edilmiştir (SAE J1634 birleşik döngüsü,
  75 °F = 23,9 °C taban):
    - iklimlendirme kapalı: 20 °F (−6,7 °C) menzil −%12, 95 °F (35 °C) menzil −%4
      → tüketim çarpanı f_T: 1/0,88 ve 1/0,96 (aradaki sıcaklıklarda doğrusal ara değer)
    - ısıtıcı açık 20 °F: menzil −%41; klima açık 95 °F: menzil −%17
      → iklimlendirme gücü, test döngüsünün ortalama hızında (≈45 km/s, varsayım) bu ek tüketimi
        veren sabit güç olarak çıkarılır ve sıcaklıkla doğrusal ölçeklenir.
  İklimlendirme gücü saat başına sabit olduğundan, yüksek hızda kilometre başına payı küçülür.

Sınırlılık: Δh yalnız düğümler (başlangıç, istasyonlar, varış) arasındaki net yükseklik farkıdır;
iki düğüm arasındaki geçitlerde tırmanıp inmenin rejenerasyon kaybı hesaba girmez.
"""
from dataclasses import dataclass

import numpy as np

G = 9.81
RHO_AIR = 1.2          # kg/m³
V_REF_KMH = 90.0       # nominal tüketimin tanımlandığı hız (varsayım)
T_REF_C = 23.9         # AAA taban sıcaklığı (75 °F)
T_COLD_C, T_HOT_C = -6.7, 35.0
AAA_RANGE_LOSS = {"cold": 0.12, "hot": 0.04, "cold_hvac": 0.41, "hot_hvac": 0.17}
AAA_CYCLE_KMH = 45.0   # SAE J1634 birleşik döngüsü ortalama hızı (yaklaşık; varsayım)


@dataclass(frozen=True)
class Body:
    """Aracın fiziksel parametreleri (jenerik; belirli bir modeli temsil etmez)."""
    mass_kg: float
    cda_m2: float           # sürtünme katsayısı × ön alan
    crr: float = 0.009      # yuvarlanma direnci katsayısı
    drive_eff: float = 0.88  # batarya → teker verimi
    regen_eff: float = 0.60  # inişte potansiyel enerjinin bataryaya geri kazanılan oranı


BODIES = {
    "kompakt": Body(mass_kg=1700, cda_m2=0.62),
    "orta": Body(mass_kg=2050, cda_m2=0.68),
    "uzun": Body(mass_kg=2250, cda_m2=0.70),
    # Türkiye pazarı gerçek EV kütle ve aerodinamik parametreleri (Issue #33; sürücü + bagaj +100 kg dahil)
    "togg_t10x_v1": Body(mass_kg=2050, cda_m2=0.73, crr=0.0092),
    "togg_t10x_v2": Body(mass_kg=2225, cda_m2=0.73, crr=0.0092),
    "tesla_model_y_rwd": Body(mass_kg=1985, cda_m2=0.60, crr=0.0085, drive_eff=0.90),
    "tesla_model_y_lr": Body(mass_kg=2080, cda_m2=0.60, crr=0.0085, drive_eff=0.90),
    "byd_atto3": Body(mass_kg=1850, cda_m2=0.69, crr=0.0090),
    "renault_megane_etech": Body(mass_kg=1780, cda_m2=0.66, crr=0.0088),
    "hyundai_ioniq5_lr": Body(mass_kg=2120, cda_m2=0.74, crr=0.0088, drive_eff=0.89),
    "volvo_ex30_er": Body(mass_kg=1930, cda_m2=0.65, crr=0.0089),
    "mg4_comfort": Body(mass_kg=1755, cda_m2=0.64, crr=0.0089),
}


def temperature_factor(t_c: float) -> float:
    """İklimlendirme hariç tüketim çarpanı (batarya ve aktarma organı verimi)."""
    cold = 1.0 / (1.0 - AAA_RANGE_LOSS["cold"])
    hot = 1.0 / (1.0 - AAA_RANGE_LOSS["hot"])
    return float(np.interp(t_c, [T_COLD_C, T_REF_C, T_HOT_C], [cold, 1.0, hot]))


def hvac_kw(t_c: float, base_kwh_per_100km: float) -> float:
    """Isıtma/klima gücü (kW). AAA'daki ek tüketim, test döngüsü hızında sabit güce çevrilir."""
    def power(loss_hvac, loss_plain):
        extra = 1.0 / (1.0 - loss_hvac) - 1.0 / (1.0 - loss_plain)  # tabana göre ek tüketim oranı
        return extra * base_kwh_per_100km / 100.0 * AAA_CYCLE_KMH
    if t_c < T_REF_C:
        p_cold = power(AAA_RANGE_LOSS["cold_hvac"], AAA_RANGE_LOSS["cold"])
        return p_cold * (T_REF_C - t_c) / (T_REF_C - T_COLD_C)
    p_hot = power(AAA_RANGE_LOSS["hot_hvac"], AAA_RANGE_LOSS["hot"])
    return p_hot * (t_c - T_REF_C) / (T_HOT_C - T_REF_C)


class EnergyModel:
    """Bir ağ, araç ve sıcaklık için kenar tüketim matrisi (kWh) ve SoC kullanımı (yüzde puan)."""

    def __init__(self, net, vehicle, body: Body, temp_c: float = T_REF_C, hvac: bool = True,
                 elevation=None, v_ref_kmh: float = V_REF_KMH, road_conditions=None,
                 ascent_m=None, descent_m=None):
        self.net, self.vehicle, self.body, self.temp_c, self.hvac = net, vehicle, body, float(temp_c), hvac
        self.v_ref = float(v_ref_kmh)
        self.road_conditions = road_conditions
        elev = elevation if elevation is not None else net.meta.get("elev_m")
        self.elev = None if elev is None else np.asarray(elev, dtype=float)
        if self.elev is not None and self.elev.shape != (net.n,):
            raise ValueError("Yükseklik dizisi düğüm sayısıyla uyuşmuyor")
        asc = ascent_m if ascent_m is not None else net.meta.get("ascent_m")
        dsc = descent_m if descent_m is not None else net.meta.get("descent_m")
        self.ascent_m = None if asc is None else np.asarray(asc, dtype=float)
        self.descent_m = None if dsc is None else np.asarray(dsc, dtype=float)
        if self.ascent_m is not None and self.ascent_m.shape != (net.n, net.n):
            raise ValueError("ascent_m matrisi (n, n) boyutunda olmalı")
        if self.descent_m is not None and self.descent_m.shape != (net.n, net.n):
            raise ValueError("descent_m matrisi (n, n) boyutunda olmalı")
        self.k = vehicle.consumption_kwh_per_100km / 100.0 / self._flat_kwh_per_km(self.v_ref)
        self.kwh = self._matrix()
        self.soc = 100.0 * self.kwh / vehicle.usable_kwh

    def _flat_kwh_per_km(self, v_kmh, crr_mult: float = 1.0):
        b, v = self.body, np.asarray(v_kmh, dtype=float) / 3.6
        force = b.mass_kg * G * (b.crr * crr_mult) + 0.5 * RHO_AIR * b.cda_m2 * v ** 2   # N = J/m
        return force * 1000.0 / b.drive_eff / 3.6e6                         # kWh/km

    def _matrix(self):
        km, minutes = self.net.km, self.net.minutes
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(minutes > 0, km / (minutes / 60.0), self.v_ref)
        v = np.clip(v, 20.0, 140.0)
        crr_mult = self.road_conditions.crr_multiplier_matrix(self.net) if self.road_conditions is not None else 1.0
        eff_minutes = minutes
        if self.road_conditions is not None and not self.road_conditions.is_neutral and "road_conditions" not in self.net.meta:
            v = self.road_conditions.effective_speed_matrix(self.net, v)
            with np.errstate(divide="ignore", invalid="ignore"):
                eff_minutes = np.where((km > 0) & (minutes > 0), km / v * 60.0, minutes)
        e = self.k * self._flat_kwh_per_km(v, crr_mult=crr_mult) * km * temperature_factor(self.temp_c)
        # Bozuk yolda fren-gaz (stop-and-go) ve süspansiyon sönümleme kaybı:
        # Hız düşüşünün aero kazancını gerçekçi biçimde dengeler (rdi == 0 iken 0).
        if self.road_conditions is not None and not self.road_conditions.is_neutral:
            crr_excess = np.maximum(0.0, np.asarray(crr_mult, dtype=float) - 1.0)
            damping_mult = 1.0 + 0.55 * crr_excess
            e = e * damping_mult
        if self.hvac:
            e = e + hvac_kw(self.temp_c, self.vehicle.consumption_kwh_per_100km) * eff_minutes / 60.0
        # Soğuk bataryada (<10 °C) BMS rejeneratif frenleme kısıtı (10 °C üstünde tam verim)
        regen_temp_scale = float(np.interp(self.temp_c, [T_COLD_C, 10.0], [0.70, 1.0]))
        eff_regen = self.body.regen_eff * regen_temp_scale
        if self.ascent_m is not None and self.descent_m is not None:
            # 3D segment bazlı kümülatif tırmanış + iniş rejenerasyonu (Issue #33)
            e_climb = (self.body.mass_kg * G * np.maximum(self.ascent_m, 0.0) / 3.6e6) / self.body.drive_eff
            e_regen = (self.body.mass_kg * G * np.maximum(self.descent_m, 0.0) / 3.6e6) * eff_regen
            e = e + e_climb - e_regen
        elif self.elev is not None:
            dh = self.elev[None, :] - self.elev[:, None]                        # v − u
            pot = self.body.mass_kg * G * dh / 3.6e6                             # kWh
            e = e + np.where(dh > 0, pot / self.body.drive_eff, pot * eff_regen)
        e = np.maximum(e, 0.0)
        np.fill_diagonal(e, 0.0)
        return e

    def soc_used(self, u: int, v: int) -> float:
        return float(self.soc[u, v])


class ConstantEnergy:
    """v2 davranışı: sabit tüketim (kWh/100 km). Ablasyonda 'fizik modeli yok' durumu."""

    def __init__(self, net, vehicle):
        self.vehicle = vehicle
        self.kwh = np.asarray(net.km) * vehicle.consumption_kwh_per_100km / 100.0
        self.soc = 100.0 * self.kwh / vehicle.usable_kwh

    def soc_used(self, u: int, v: int) -> float:
        return float(self.soc[u, v])
