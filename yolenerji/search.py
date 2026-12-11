"""SoC durum grafiğinde çok duraklı, çok ölçütlü rota araması (issue #8).

Durum: (düğüm, SoC, zaman). Her etiket (label) bir kısmi rotayı temsil eder: geçen süre, ücret,
mevcut SoC, durak sayısı. Geçişler:
  * Başlangıçtan bir düğüme sürüş: SoC = SoC0 − tüketim.
  * Bir istasyonda şarj + sonraki düğüme sürüş: istasyonda hedef SoC t'ye şarj edilir
    (bekleme + SoC'ye bağlı şarj süresi + ücret), sonra sürülür. Bir istasyona yalnızca şarj
    etmek için uğranır; t ayrık seviyelerden seçilir: sonraki kenar için GEREKEN asgari düzey ve
    onun üstündeki 10'luk adımlar (azami hedefe kadar). v1'deki "her durakta %80" zorunluluğu yoktur.
Kısıtlar: her düğüme varışta SoC ≥ güvenlik payı; varışta SoC ≥ varış tabanı; konektör uyumu;
azami durak; bir istasyon en fazla bir kez.
Baskınlık: aynı düğümde süre ≤, ücret ≤ ve SoC ≥ olan etiket diğerini eler. Varışta (süre, ücret)
Pareto cephesi döner. Süre ve ücret yalnız artabildiği için varış cephesiyle budama güvenlidir.
"""
from dataclasses import dataclass, field, replace
import heapq
import itertools
import math

import numpy as np

from .network import DEST, ORIGIN


@dataclass(frozen=True)
class Params:
    reserve_soc: float = 10.0      # ara düğümlere varışta asgari SoC (%)
    arrival_floor: float = 15.0    # varış noktasında asgari SoC (%)
    max_target: float = 90.0       # bir durakta çıkılabilecek azami SoC (%)
    level_step: float = 10.0       # gerekenin üstündeki ek şarj seviyeleri adımı
    max_stops: int = 4
    depart_hour: float = 9.0
    eps_min: float = 1.0           # ε-baskınlık: bu kadar dakikadan küçük farklar ayrı seçenek sayılmaz
    eps_try: float = 5.0           # ... ve bu kadar TL'den küçük farklar
    progress_only: bool = True     # hedefe (km olarak) yaklaşmayan geçişler elenir; False = tam arama
    progress_slack_km: float = 10.0
    co2_objective: bool = False    # True: CO2, Pareto baskınlığında üçüncü ölçüt olur
    eps_co2: float = 0.5           # ε-baskınlık: bu kadar kg CO2'den küçük farklar ayrı seçenek sayılmaz
    eps_soc: float = 1.0           # ε-baskınlık: SoC'si bu kadar puan düşük ama süre/ücreti daha iyi etiket baskın sayılır
    eps_break: float = 0.04        # ε-baskınlık: mola kalitesi cezası (1 - Q) eşiği (4. ölçüt; comfort modu)
    backup: bool = False           # True: her şarj durağına, oradan bir yedek istasyona ulaşabilecek SoC ile varılır
    month: int | None = None       # karbon yoğunluğu için ay (None: yıllık saat ortalaması)


@dataclass
class Label:
    time: float
    cost: float
    soc: float
    node: int
    stops: int
    path: frozenset
    parent: "Label | None" = None
    leg: dict = field(default_factory=dict)
    alive: bool = True
    co2: float = 0.0     # kg CO2e (şarjların şebeke salımı)
    fee: float = 0.0     # TL, yalnız şarj ücreti (cost = fee + yıpranma)
    wear: float = 0.0    # TL, batarya yıpranma maliyeti
    break_pen: float = 0.0  # durak başı (1 - mola_kalitesi) birikimli cezası (monoton artan, ≥ 0)


def _dominates(a, b, et=1e-9, ec=1e-9, eco2=None):
    """a, b'yi (ε-)baskılar mı? ε=0'da klasik Pareto baskınlığı. eco2 verilirse CO2 de ölçüttür."""
    ok = a.time <= b.time + et and a.cost <= b.cost + ec and a.soc >= b.soc - 1e-9
    return ok and (eco2 is None or a.co2 <= b.co2 + eco2)


def _covers(r, new, et, ec, eco2, ebrk=None):
    """Varışa ulaşmış r, kısmi etiket new'i (ε-)kapsar mı? (süre, maliyet, CO2 ve mola cezası yalnız artabilir)"""
    ok = r.time <= new.time + et and r.cost <= new.cost + ec
    if eco2 is not None and r.co2 > new.co2 + eco2:
        return False
    if ebrk is not None and r.break_pen > new.break_pen + ebrk:
        return False
    return ok


class _Bucket:
    """Bir düğümdeki canlı etiketler; baskınlık denetimi numpy dizileriyle (vektörel) yapılır."""

    def __init__(self, cap=64):
        self.n = 0
        self.a = np.empty((cap, 5))   # süre, maliyet, SoC, CO2, mola_cezası
        self.alive = np.zeros(cap, dtype=bool)
        self.labels = []

    def dominated(self, lab, et, ec, es, eco2, ebrk=None):
        if self.n == 0:
            return False
        a, m = self.a[:self.n], self.alive[:self.n]
        ok = m & (a[:, 0] <= lab.time + et) & (a[:, 1] <= lab.cost + ec) & (a[:, 2] >= lab.soc - es - 1e-9)
        if eco2 is not None:
            ok &= a[:, 3] <= lab.co2 + eco2
        if ebrk is not None:
            ok &= a[:, 4] <= lab.break_pen + ebrk
        return bool(ok.any())

    def add(self, lab, use_co2, use_break=False):
        if self.n:
            a, m = self.a[:self.n], self.alive[:self.n]
            kill = m & (lab.time <= a[:, 0] + 1e-9) & (lab.cost <= a[:, 1] + 1e-9) & (lab.soc >= a[:, 2] - 1e-9)
            if use_co2:
                kill &= lab.co2 <= a[:, 3] + 1e-9
            if use_break:
                kill &= lab.break_pen <= a[:, 4] + 1e-9
            for i in np.flatnonzero(kill):
                self.labels[i].alive = False
            self.alive[:self.n][kill] = False
        if self.n == len(self.alive):
            self.a = np.vstack([self.a, np.empty_like(self.a)])
            self.alive = np.concatenate([self.alive, np.zeros_like(self.alive)])
        self.a[self.n] = (lab.time, lab.cost, lab.soc, lab.co2, lab.break_pen)
        self.alive[self.n] = True
        self.labels.append(lab)
        self.n += 1


def search(net, vehicle, soc0, waiting, params=Params(), price_of=None, energy=None, carbon=None, wear=None,
           break_scores=None):
    """Varışa ulaşan Pareto-optimal etiketleri süreye göre sıralı döndürür.

    price_of(station) → TL/kWh; verilmezse istasyon fiyatı. (Ablasyonlarda fiyatı yok saymak için.)
    energy: kenar tüketim modeli (energy.EnergyModel); verilmezse sabit kWh/100 km.
    carbon: şebeke yoğunluğu (carbon.*Carbon); verilirse her şarjın CO2'si hesaplanır.
    wear:   yıpranma modeli (wear.WearModel); verilirse maliyet = şarj ücreti + yıpranma.
    """
    if not 0 < soc0 <= 100:
        raise ValueError("Başlangıç SoC 0–100 aralığında olmalı")
    price_of = price_of or (lambda s: s.price_try_per_kwh)
    usable = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    max_soc_leg = params.max_target - params.reserve_soc
    used = (lambda u, v: energy.soc_used(u, v)) if energy is not None else (lambda u, v: vehicle.soc_used(float(net.km[u, v])))
    if params.backup:
        from .robust import backup_need
        bneed = backup_need(net, vehicle, energy, params.progress_slack_km)
    eco2 = params.eps_co2 if params.co2_objective else None
    ebrk = params.eps_break if break_scores is not None else None
    counter = itertools.count()
    start = Label(0.0, 0.0, float(soc0), ORIGIN, 0, frozenset({ORIGIN}))
    heap = [(0.0, 0.0, next(counter), start)]
    at = {}
    results = []

    et, ec, es = params.eps_min, params.eps_try, params.eps_soc

    def admit(new):
        if any(_covers(r, new, et, ec, eco2, ebrk) for r in results):
            return
        bucket = at.get(new.node)
        if bucket is None:
            bucket = at[new.node] = _Bucket()
        if bucket.dominated(new, et, ec, es, eco2, ebrk):
            return
        bucket.add(new, eco2 is not None, ebrk is not None)
        heapq.heappush(heap, (new.time, new.cost, next(counter), new))

    while heap:
        _, _, _, lab = heapq.heappop(heap)
        if not lab.alive:
            continue
        if lab.node == DEST:
            if not any(_covers(r, lab, et, ec, eco2, ebrk) for r in results):
                results = [
                    r for r in results
                    if not _covers(lab, r, 0.0, 0.0, 0.0 if eco2 is not None else None, 0.0 if ebrk is not None else None)
                ] + [lab]
            continue
        if any(_covers(r, lab, et, ec, eco2, ebrk) for r in results):
            continue
        u = lab.node
        st = net.station(u)
        memo = {}  # bu etiketten aynı hedef SoC'ye şarj: süre/enerji/ücret/salım bir kez hesaplanır
        if st is not None:
            clock0 = params.depart_hour + lab.time / 60.0
            wait0 = waiting.minutes(st, clock0)
            price0 = price_of(st)
        for v in [DEST] + usable:
            if v in lab.path or v == u:
                continue
            if params.progress_only and v != DEST and net.km[v, DEST] > net.km[u, DEST] + params.progress_slack_km:
                continue
            km = float(net.km[u, v])
            e = used(u, v)
            if e > max_soc_leg + 1e-9 and u != ORIGIN:
                continue
            floor = params.arrival_floor if v == DEST else params.reserve_soc
            if params.backup and v != DEST:
                floor = max(floor, params.reserve_soc + bneed[v])
            need = e + floor
            if u == ORIGIN:
                options = [(lab.soc, None)] if lab.soc >= need - 1e-9 else []
            else:
                if lab.stops >= params.max_stops:
                    continue
                tmin = math.ceil(max(need, lab.soc + 1.0) - 1e-9)
                if tmin > params.max_target:
                    continue
                first = math.ceil(tmin / params.level_step) * params.level_step
                levels = [tmin] + [x for x in _frange(first, params.max_target, params.level_step) if x > tmin]
                options = [(float(t), st) for t in levels]
            for t, charge_at in options:
                time, cost, leg = lab.time, lab.cost, {}
                co2, fee, wr, bpen = lab.co2, lab.fee, lab.wear, lab.break_pen
                if charge_at is not None:
                    clock, wait, price = clock0, wait0, price0
                    if t not in memo:
                        cm, kw = vehicle.charge_fast(lab.soc, t, charge_at.power_kw, charge_at.dc)
                        wt = wear.session_try(vehicle, lab.soc, t, charge_at.power_kw, charge_at.dc) if wear else 0.0
                        gg = carbon.intensity(clock + (wait + cm / 2.0) / 60.0, params.month) if carbon is not None else 0.0
                        memo[t] = (cm, kw, wt, gg)
                    cmin, kwh, w_try, g = memo[t]
                    time += wait + cmin
                    cost += kwh * price + w_try
                    fee += kwh * price
                    wr += w_try
                    co2 += kwh * g / 1000.0
                    if break_scores is not None:
                        q_stop = max(0.0, min(1.0, float(break_scores.get(charge_at.id, 0.5))))
                        bpen += 1.0 - q_stop
                    leg = {"station": charge_at.id, "arrive_soc": lab.soc, "depart_soc": t, "wait_min": wait,
                           "charge_min": cmin, "grid_kwh": kwh, "price": price, "charge_cost": kwh * price,
                           "wear_try": w_try, "g_per_kwh": g, "co2_kg": kwh * g / 1000.0}
                drive = float(net.minutes[u, v])
                leg.update({"from": u, "to": v, "km": km, "drive_min": drive, "soc_used": e})
                new = Label(time + drive, cost, t - e, v, lab.stops + (charge_at is not None),
                            lab.path | {v}, lab, leg, co2=co2, fee=fee, wear=wr, break_pen=bpen)
                admit(new)
    return sorted(results, key=lambda r: (r.time, r.cost))


def search_relaxed(net, vehicle, soc0, waiting, params=Params(), **kw):
    """`search`; cephe boşsa durak başına azami hedefi %100'e çıkararak bir kez daha dener.

    %90 sınırı konfor/hız tercihidir (DC şarj %90 üstünde çok yavaşlar). Soğukta ya da uzun ayaklarda
    tek ayak %90'dan fazlasını gerektirebilir; sürücü o durumda %100'e şarj eder. Baz çizgiler
    (açgözlü, en ucuz) zaten gerekeni %100'e kadar şarj ettiğinden adil karşılaştırma için gereklidir.
    """
    front = search(net, vehicle, soc0, waiting, params, **kw)
    if not front and params.max_target < 100.0:
        front = search(net, vehicle, soc0, waiting, replace(params, max_target=100.0), **kw)
    return front


def _frange(a, b, step):
    x = a
    while x <= b + 1e-9:
        yield x
        x += step


def legs(label):
    """Etiketten başlangıçtan varışa ayak listesi."""
    out = []
    while label is not None and label.leg:
        out.append(label.leg)
        label = label.parent
    return out[::-1]


def summarize(label, net):
    lg = legs(label)
    stops = [l for l in lg if "station" in l]
    return {
        "total_min": label.time, "cost_try": label.cost, "arrival_soc": label.soc, "stops": len(stops),
        "drive_min": sum(l["drive_min"] for l in lg), "wait_min": sum(l.get("wait_min", 0) for l in lg),
        "charge_min": sum(l.get("charge_min", 0) for l in lg), "km": sum(l["km"] for l in lg),
        "grid_kwh": sum(l.get("grid_kwh", 0) for l in lg),
        "fee_try": label.fee, "wear_try": label.wear, "co2_kg": label.co2,
        "plan": [(l["station"], l["depart_soc"]) for l in stops],
        "route": [net.label(lg[0]["from"])] + [net.label(l["to"]) for l in lg] if lg else [],
    }


def choose(front, how="balanced", vot_try_per_hour=300.0, carbon_try_per_kg=0.0,
           break_scores=None, net=None, break_value_try=450.0):
    """Pareto cephesinden seçim: 'fastest', 'cheapest', 'greenest', 'comfort' ya da 'balanced'.

    balanced: maliyet + süre × zaman değeri + CO2 × karbon fiyatı (TL/kg; varsayılan 0).
    comfort:  balanced maliyeti − break_value_try × rota_mola_kalitesi (0–1; v4 #24).
    """
    if not front:
        return None
    if how == "fastest":
        return min(front, key=lambda r: (r.time, r.cost))
    if how == "cheapest":
        return min(front, key=lambda r: (r.cost, r.time))
    if how == "greenest":
        return min(front, key=lambda r: (r.co2, r.time))
    if how == "comfort" and break_scores is not None:
        from .recommender import route_break_quality

        return min(
            front,
            key=lambda r: (
                r.cost + r.time / 60.0 * vot_try_per_hour + r.co2 * carbon_try_per_kg
                - break_value_try * route_break_quality(r, net, break_scores)
            ),
        )
    return min(front, key=lambda r: r.cost + r.time / 60.0 * vot_try_per_hour + r.co2 * carbon_try_per_kg)
