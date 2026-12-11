"""Belirsizliğe dayanıklı rota: istasyon arızası ve rastgele bekleme altında Monte Carlo değerlendirme.

Belirsizlik kaynakları
  * İstasyon kullanılamazlığı: her istasyon, bir yolculukta bağımsız olarak p olasılıkla
    kullanılamaz (arızalı, kapalı ya da uyumlu soket dolu). Rempel ve ark. (2022), San Francisco
    Körfez Bölgesi'ndeki halka açık DC hızlı şarj noktalarının yaklaşık %23'ünü çalışmaz bulmuştur.
    Türkiye için ölçülmüş bir oran olmadığından p bir senaryo parametresidir (ör. 0,05 / 0,15 / 0,25).
  * Bekleme süresi: bekleme modelinin verdiği beklenen değer etrafında gama dağılımlı (CV ayarlanır).

Sürücü davranışı: plandaki her durakta planlanan hedef SoC'ye şarj edilir (deterministik simülatörle aynı).
Başvuru (recourse) kuralı: planlanan istasyon kullanılamazsa sürücü, mevcut şarjıyla ulaşabildiği, araçla
uyumlu ve varışa yaklaştıran istasyonlar arasından toplam sapması en küçük olana gider. Orada planlanan
hedefe, gerekirse planın sonraki ayağını güvenlik payıyla karşılayacak düzeye kadar şarj eder ve plana
devam eder. Ulaşılabilir alternatif yoksa ya da batarya biterse araç "yolda kalmış" sayılır.

Dayanıklı planlama: `search.Params(backup=True)` ile her şarj durağına, oradan başka bir uyumlu
istasyona (ya da varışa) güvenlik payıyla ulaşabilecek SoC ile varılması zorunlu tutulur.
"""
import numpy as np

from .network import DEST, ORIGIN


def _soc_used(energy, vehicle, net, u, v):
    return energy.soc_used(u, v) if energy is not None else vehicle.soc_used(float(net.km[u, v]))


def backup_need(net, vehicle, energy=None, slack_km=10.0):
    """Her istasyon düğümü için: oradan başka bir uyumlu istasyona ya da varışa gitmek için gereken
    en küçük SoC (yüzde puan). Varışa yaklaştırmayan alternatifler sayılmaz."""
    need = np.zeros(net.n)
    compat = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    for v in compat:
        opts = [_soc_used(energy, vehicle, net, v, DEST)]
        opts += [_soc_used(energy, vehicle, net, v, w) for w in compat
                 if w != v and net.km[w, DEST] <= net.km[v, DEST] + slack_km]
        need[v] = min(opts)
    return need


def _gamma(rng, mean, cv):
    if mean <= 0:
        return 0.0
    if cv <= 0:
        return mean
    k = 1.0 / cv ** 2
    return float(rng.gamma(k, mean / k))


def simulate_once(net, vehicle, soc0, plan, waiting, params, rng, p_fail=0.15, wait_cv=1.0,
                  energy=None, price_of=None):
    """Planın tek bir rastgele gerçekleşmesi. Dönüş: (başarılı mı, süre dk, ücret TL, sapma sayısı)."""
    price_of = price_of or (lambda s: s.price_try_per_kwh)
    by_id = {s.id: i + 2 for i, s in enumerate(net.stations)}
    down = {i for i in range(2, net.n) if rng.random() < p_fail}
    compat = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    stops = [(by_id[sid], tgt, False) for sid, tgt in plan]  # (düğüm, hedef SoC, sapma durağı mı)
    cur, soc, t, cost, diversions = ORIGIN, float(soc0), 0.0, 0.0, 0
    k = 0
    tried = set()
    while True:
        if k < len(stops):
            nxt, target, diverted = stops[k]
        else:
            nxt, target, diverted = DEST, None, False
        e = _soc_used(energy, vehicle, net, cur, nxt)
        if soc - e < -1e-6:  # batarya bitti: yolda kalma
            return False, t, cost, diversions
        t += float(net.minutes[cur, nxt])
        soc -= e
        cur = nxt
        if nxt == DEST:
            return True, t, cost, diversions
        tried.add(nxt)
        if nxt in down:
            # başvuru: ulaşılabilir, varışa yaklaştıran alternatif istasyon
            diversions += 1
            alts = [w for w in compat if w not in tried and net.km[w, DEST] < net.km[cur, DEST] + params.progress_slack_km
                    and soc - _soc_used(energy, vehicle, net, cur, w) >= 0.0]
            if not alts:
                return False, t, cost, diversions
            w = min(alts, key=lambda j: net.km[cur, j] + net.km[j, DEST])
            stops.insert(k + 1, (w, target, True))
            k += 1
            continue
        # şarj: sürücü planlanan hedefe şarj eder (simülatörle aynı davranış). Yalnız sapma durağında
        # hedef, planın bir sonraki ayağını güvenlik payıyla karşılayacak düzeye yükseltilir.
        st = net.station(nxt)
        target = max(target, soc)
        if diverted:
            after = stops[k + 1][0] if k + 1 < len(stops) else DEST
            floor = params.arrival_floor if after == DEST else params.reserve_soc
            target = max(target, _soc_used(energy, vehicle, net, nxt, after) + floor)
        target = min(100.0, target)
        clock = params.depart_hour + t / 60.0
        if wait_cv > 0 and getattr(waiting, "is_calibrated", False) and hasattr(waiting, "sample_minutes"):
            w_min = waiting.sample_minutes(st, clock, rng)
        else:
            w_min = _gamma(rng, waiting.minutes(st, clock), wait_cv)
        cmin, kwh = vehicle.charge_fast(soc, target, st.power_kw, st.dc)
        t += w_min + cmin
        cost += kwh * price_of(st)
        soc = target
        k += 1


def monte_carlo(net, vehicle, soc0, plan, waiting, params, n=400, p_fail=0.15, wait_cv=1.0,
                energy=None, seed=0, price_of=None):
    """Planın n rastgele gerçekleşmesi. Dönüş: varış olasılığı, ortalama/P95 süre, ortalama sapma."""
    if plan is None:
        return {"success": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    ok, times, costs, div = [], [], [], []
    for _ in range(n):
        s, t, c, d = simulate_once(net, vehicle, soc0, plan, waiting, params, rng, p_fail, wait_cv, energy, price_of)
        ok.append(s)
        div.append(d)
        if s:
            times.append(t)
            costs.append(c)
    succ = float(np.mean(ok))
    return {"success": succ, "n": n, "mean_min": float(np.mean(times)) if times else float("nan"),
            "p95_min": float(np.percentile(times, 95)) if times else float("nan"),
            "mean_cost_try": float(np.mean(costs)) if costs else float("nan"),
            "mean_diversions": float(np.mean(div))}
