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
from dataclasses import dataclass, field
import heapq
import itertools
import math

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


def _dominates(a, b, et=1e-9, ec=1e-9):
    """a, b'yi (ε-)baskılar mı? ε=0'da klasik Pareto baskınlığı."""
    return a.time <= b.time + et and a.cost <= b.cost + ec and a.soc >= b.soc - 1e-9


def search(net, vehicle, soc0, waiting, params=Params(), price_of=None):
    """Varışa ulaşan Pareto-optimal etiketleri süreye göre sıralı döndürür.

    price_of(station) → TL/kWh; verilmezse istasyon fiyatı. (Ablasyonlarda fiyatı yok saymak için.)
    """
    if not 0 < soc0 <= 100:
        raise ValueError("Başlangıç SoC 0–100 aralığında olmalı")
    price_of = price_of or (lambda s: s.price_try_per_kwh)
    usable = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    max_km = vehicle.range_km(params.max_target, params.reserve_soc)
    counter = itertools.count()
    start = Label(0.0, 0.0, float(soc0), ORIGIN, 0, frozenset({ORIGIN}))
    heap = [(0.0, 0.0, next(counter), start)]
    at = {ORIGIN: [start]}
    results = []

    et, ec = params.eps_min, params.eps_try

    def admit(new):
        if any(r.time <= new.time + et and r.cost <= new.cost + ec for r in results):
            return
        bucket = at.setdefault(new.node, [])
        if any(o.alive and _dominates(o, new, et, ec) for o in bucket):
            return
        for o in bucket:
            if o.alive and _dominates(new, o):
                o.alive = False
        bucket[:] = [o for o in bucket if o.alive]
        bucket.append(new)
        heapq.heappush(heap, (new.time, new.cost, next(counter), new))

    while heap:
        _, _, _, lab = heapq.heappop(heap)
        if not lab.alive:
            continue
        if lab.node == DEST:
            if not any(r.time <= lab.time + et and r.cost <= lab.cost + ec for r in results):
                results = [r for r in results if not (lab.time <= r.time and lab.cost <= r.cost)] + [lab]
            continue
        if any(r.time <= lab.time + et and r.cost <= lab.cost + ec for r in results):
            continue
        u = lab.node
        st = net.station(u)
        for v in [DEST] + usable:
            if v in lab.path or v == u:
                continue
            if params.progress_only and v != DEST and net.km[v, DEST] > net.km[u, DEST] + params.progress_slack_km:
                continue
            km = float(net.km[u, v])
            if km > max_km + 1e-9 and u != ORIGIN:
                continue
            e = vehicle.soc_used(km)
            floor = params.arrival_floor if v == DEST else params.reserve_soc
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
                if charge_at is not None:
                    clock = params.depart_hour + lab.time / 60.0
                    wait = waiting.minutes(charge_at, clock)
                    cmin, kwh = vehicle.charge_fast(lab.soc, t, charge_at.power_kw, charge_at.dc)
                    price = price_of(charge_at)
                    time += wait + cmin
                    cost += kwh * price
                    leg = {"station": charge_at.id, "arrive_soc": lab.soc, "depart_soc": t, "wait_min": wait,
                           "charge_min": cmin, "grid_kwh": kwh, "price": price, "charge_cost": kwh * price}
                drive = float(net.minutes[u, v])
                leg.update({"from": u, "to": v, "km": km, "drive_min": drive})
                new = Label(time + drive, cost, t - e, v, lab.stops + (charge_at is not None),
                            lab.path | {v}, lab, leg)
                admit(new)
    return sorted(results, key=lambda r: (r.time, r.cost))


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
        "plan": [(l["station"], l["depart_soc"]) for l in stops],
        "route": [net.label(lg[0]["from"])] + [net.label(l["to"]) for l in lg] if lg else [],
    }


def choose(front, how="balanced", vot_try_per_hour=300.0):
    """Pareto cephesinden seçim: 'fastest', 'cheapest' veya zaman değeri ile 'balanced'."""
    if not front:
        return None
    if how == "fastest":
        return min(front, key=lambda r: (r.time, r.cost))
    if how == "cheapest":
        return min(front, key=lambda r: (r.cost, r.time))
    return min(front, key=lambda r: r.cost + r.time / 60.0 * vot_try_per_hour)
