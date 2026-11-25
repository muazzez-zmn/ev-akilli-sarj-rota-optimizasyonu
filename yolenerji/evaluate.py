"""Planların ortak "gerçek" senaryo modeliyle değerlendirilmesi ve baz çizgiler (issue #10).

Her strateji bir PLAN üretir: sıralı (istasyon düğümü, hedef SoC) durakları. Bütün planlar AYNI
simülatörle — saat bağımlı bekleme, istasyon tarifesi, SoC'ye bağlı şarj eğrisi — yürütülür.
Böylece bir stratejinin kendi varsayımları (ör. sabit bekleme) kendi lehine puan üretemez.

Baz çizgiler
  (a) en_kisa_acgozlu : şarjı hesaba katmayan en kısa rota; güzergâhtaki istasyonlardan menzil
                        bitmeden ulaşılabilen EN UZAK olanda %80'e şarj (gerekirse daha fazla)
  (b) en_ucuz         : güzergâhtaki ulaşılabilir istasyonlar içinde en düşük birim ücretli olanda
                        %80'e şarj
  (c) sabit_bekleme   : önerilen arama, ama bekleme saatten bağımsız ortalama varsayılarak planlanır
  (d) onerilen        : önerilen arama, saat bağımlı bekleme ile planlanır
"""
from .network import DEST, ORIGIN
from .search import Params, choose, search, summarize

HABIT_TARGET = 80.0


def simulate(net, vehicle, soc0, plan, waiting, params=Params(), price_of=None):
    """Planı yürütür. Dönüş: metrik sözlüğü (feasible=False ise ihlal nedeniyle)."""
    price_of = price_of or (lambda s: s.price_try_per_kwh)
    by_id = {s.id: i + 2 for i, s in enumerate(net.stations)}
    cur, soc, t, cost = ORIGIN, float(soc0), 0.0, 0.0
    drive = wait_total = charge_total = km_total = kwh_total = 0.0
    violations = []
    for sid, target in list(plan) + [(None, None)]:
        nxt = DEST if sid is None else by_id[sid]
        km = float(net.km[cur, nxt])
        soc -= vehicle.soc_used(km)
        t += float(net.minutes[cur, nxt])
        drive += float(net.minutes[cur, nxt])
        km_total += km
        floor = params.arrival_floor if nxt == DEST else params.reserve_soc
        if soc < floor - 1e-6:
            violations.append(f"{net.label(nxt)} varışında SoC %{soc:.1f} < %{floor:.0f}")
            if soc < 0:
                return {"feasible": False, "violations": violations, "stranded_at": net.label(nxt)}
        if sid is None:
            break
        st = net.station(nxt)
        target = min(100.0, max(target, soc))
        w = waiting.minutes(st, params.depart_hour + t / 60.0)
        cmin, kwh = vehicle.charge_fast(soc, target, st.power_kw, st.dc)
        t += w + cmin
        cost += kwh * price_of(st)
        wait_total += w
        charge_total += cmin
        kwh_total += kwh
        soc, cur = target, nxt
    return {"feasible": not violations, "violations": violations, "total_min": t, "cost_try": cost,
            "arrival_soc": soc, "stops": len(plan), "drive_min": drive, "wait_min": wait_total,
            "charge_min": charge_total, "km": km_total, "grid_kwh": kwh_total}


def on_route(net, vehicle, max_detour_km=15.0):
    """En kısa rotaya (başlangıç→varış) sapması küçük, araçla uyumlu istasyonlar; başlangıçtan uzaklığa göre."""
    direct = net.km[ORIGIN, DEST]
    out = []
    for i in range(2, net.n):
        st = net.station(i)
        if not vehicle.compatible(st.connectors):
            continue
        detour = net.km[ORIGIN, i] + net.km[i, DEST] - direct
        if detour <= max_detour_km:
            out.append(i)
    return sorted(out, key=lambda i: net.km[ORIGIN, i])


def _greedy(net, vehicle, soc0, params, pick, max_detour_km=15.0):
    cands = on_route(net, vehicle, max_detour_km)
    cur, soc, plan = ORIGIN, float(soc0), []
    for _ in range(params.max_stops + 1):
        if soc - vehicle.soc_used(net.km[cur, DEST]) >= params.arrival_floor:
            return plan
        ahead = [i for i in cands if net.km[i, DEST] < net.km[cur, DEST] - 1e-6
                 and soc - vehicle.soc_used(net.km[cur, i]) >= params.reserve_soc]
        if not ahead:
            return None  # takıldı: bu stratejiyle uygulanabilir plan yok
        nxt = pick(ahead, cur)
        soc -= vehicle.soc_used(net.km[cur, nxt])
        # %80 alışkanlığı; bir sonraki adayı veya varışı zaten karşılamıyorsa gereken kadar
        later = [i for i in cands if net.km[i, DEST] < net.km[nxt, DEST]]
        need_next = min([vehicle.soc_used(net.km[nxt, j]) + params.reserve_soc for j in later] +
                        [vehicle.soc_used(net.km[nxt, DEST]) + params.arrival_floor])
        target = min(100.0, max(HABIT_TARGET, need_next, soc))
        plan.append((net.station(nxt).id, target))
        soc, cur = target, nxt
    return None


def plan_shortest_greedy(net, vehicle, soc0, params=Params()):
    """(a) Menzil bitmeden ulaşılabilen en uzak güzergâh istasyonu."""
    return _greedy(net, vehicle, soc0, params, lambda ahead, cur: min(ahead, key=lambda i: net.km[i, DEST]))


def plan_cheapest(net, vehicle, soc0, params=Params()):
    """(b) Ulaşılabilir güzergâh istasyonları içinde en ucuzu (eşitlikte hedefe en yakın)."""
    return _greedy(net, vehicle, soc0, params,
                   lambda ahead, cur: min(ahead, key=lambda i: (net.station(i).price_try_per_kwh, net.km[i, DEST])))


def plan_search(net, vehicle, soc0, waiting_for_planning, params=Params(), how="balanced", vot=300.0, price_of=None):
    """(c)/(d) Önerilen arama; seçilen Pareto noktasının planı."""
    front = search(net, vehicle, soc0, waiting_for_planning, params, price_of=price_of)
    best = choose(front, how, vot)
    return None if best is None else summarize(best, net)["plan"], front


def energy_adjusted_cost(result, vehicle, params, ref_price):
    """Varışta taban üstünde kalan enerjiyi referans fiyatla ücretten düşer (#1: adil karşılaştırma)."""
    extra = max(0.0, result["arrival_soc"] - params.arrival_floor) / 100.0 * vehicle.usable_kwh / vehicle.charge_efficiency
    return result["cost_try"] - extra * ref_price
