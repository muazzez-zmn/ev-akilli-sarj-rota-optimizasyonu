"""v3 deneyleri: fiziksel enerji, karbon, yıpranma ve belirsizlik altında stratejilerin karşılaştırılması.

Kullanım:
    python run_experiments.py                         # data/networks/*.json (gerçek ağlar)
    python run_experiments.py --scenario ankara-antalya --jobs 4
    python run_experiments.py --synthetic             # sentetik koridorlar (yalnız yöntem doğrulaması)
Çıktı (results/): v3_routes[_<senaryo>].csv; özet için `python run_experiments.py --summarize`.

Senaryo ızgarası: koridor × araç (3) × başlangıç SoC (50, 80) × kalkış saati (08, 13, 18) × mevsim
(Ocak, Temmuz). Mevsim, koridorun o aydaki ortalama sıcaklığını (data/climate) ve karbon tablosunun ayını belirler.

"Gerçek dünya" (bütün stratejiler bununla değerlendirilir): fiziksel enerji modeli (eğim + hız + sıcaklık),
saat bağımlı bekleme (SENTETİK profil, #9), şebeke karbon yoğunluğu, batarya yıpranma modeli.

Stratejiler
  a_en_kisa_acgozlu  en kısa rota, menzil bitmeden ulaşılabilen en uzak istasyonda %80'e şarj
  b_en_ucuz          ulaşılabilir en ucuz istasyonda %80'e şarj
  c_v2               v2 yöntemi: sabit tüketim (kWh/100 km), yıpranma ve karbon yok; süre–ücret dengesi
  d_v3_dengeli       fiziksel enerji + yıpranma + karbon; süre–maliyet(ücret+yıpranma)–CO2 cephesi; dengeli seçim
  e_v3_yesil         d ile aynı cephe; dengeli seçimden en çok 30 dk daha uzun seçenekler içinde en az CO2
  f_v3_dayanikli     d + yedek istasyon kısıtı (her şarj durağından bir alternatife ulaşılabilir)
Belirsizlik: her plan ayrıca p ∈ {0,05; 0,15; 0,25} istasyon kullanılamazlığı ve gama dağılımlı bekleme
(CV = 1) altında 200 Monte Carlo gerçekleşmesiyle değerlendirilir (varış olasılığı, P95 süre).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd

from yolenerji.carbon import load_carbon
from yolenerji.energy import BODIES, ConstantEnergy, EnergyModel
from yolenerji.evaluate import energy_adjusted_cost, plan_cheapest, plan_shortest_greedy, simulate
from yolenerji.network import synthetic_corridor
from yolenerji.robust import monte_carlo
from yolenerji.scenarios import load_network
from yolenerji.search import Params, choose, search_relaxed as search, summarize
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import SyntheticHourly
from yolenerji.wear import WearModel

STRATEGIES = ["a_en_kisa_acgozlu", "b_en_ucuz", "c_v2", "d_v3_dengeli", "e_v3_yesil", "f_v3_dayanikli"]
SEASONS = {"ocak": 1, "temmuz": 7}
VOT = 300.0           # zaman değeri, TL/saat
GREEN_SLACK_MIN = 30  # yeşil seçim: dengeli seçimden en çok bu kadar uzun
P_FAILS = (0.05, 0.15, 0.25)
MC_N = 200
EPS = dict(eps_min=2.0, eps_try=10.0, eps_co2=1.0, eps_soc=1.0)


def load_nets(synthetic, only=None):
    if synthetic:
        nets = {}
        for s in range(3):
            net = synthetic_corridor(450, 16, seed=s)
            net.meta["elev_m"] = list(np.random.default_rng(s).uniform(0, 900, net.n))  # SENTETİK
            nets[f"sentetik-{s}"] = net
        return nets
    files = sorted(Path("data/networks").glob("*.json"))
    if not files:
        raise SystemExit("data/networks boş: önce veri iş akışı (ya da --synthetic)")
    return {f.stem: load_network(f) for f in files if only is None or f.stem == only}


def temps(synthetic):
    if synthetic:
        return lambda name, month: {1: -2.0, 7: 28.0}[month]
    p = Path("data/climate/monthly_temp.csv")
    if not p.exists():
        raise SystemExit("data/climate/monthly_temp.csv yok: scripts/fetch_terrain_climate.py çalıştırılmalı")
    t = pd.read_csv(p).set_index(["scenario", "month"]).temp_c
    return lambda name, month: float(t.loc[(name, month)])


def green_pick(front, best, slack=GREEN_SLACK_MIN):
    cand = [r for r in front if r.time <= best.time + slack]
    return min(cand, key=lambda r: (r.co2, r.time)) if cand else best


def run_one(args):
    name, net, vname, soc0, hour, season, temp_c, synthetic = args
    v, body, month = PROFILES[vname], BODIES[vname], SEASONS[season]
    p = Params(depart_hour=hour, month=month, co2_objective=True, **EPS)
    world = dict(energy=EnergyModel(net, v, body, temp_c=temp_c), carbon=load_carbon(), wear=WearModel())
    waiting = SyntheticHourly()
    ref_price = float(np.median([s.price_try_per_kwh for s in net.stations if s.dc] or [10.0]))
    t0 = time.perf_counter()
    plans, timing = {}, {}

    def timed(key, fn):
        s = time.perf_counter()
        out = fn()
        timing[key] = time.perf_counter() - s
        return out

    plans["a_en_kisa_acgozlu"] = timed("a", lambda: plan_shortest_greedy(net, v, soc0, p, energy=world["energy"]))
    plans["b_en_ucuz"] = timed("b", lambda: plan_cheapest(net, v, soc0, p, energy=world["energy"]))
    p2 = Params(depart_hour=hour, month=month, eps_min=2.0, eps_try=10.0, eps_soc=1.0)
    f2 = timed("c", lambda: search(net, v, soc0, waiting, p2, energy=ConstantEnergy(net, v)))
    b2 = choose(f2, "balanced", VOT)
    plans["c_v2"] = summarize(b2, net)["plan"] if b2 else None
    f3 = timed("d", lambda: search(net, v, soc0, waiting, p, **world))
    b3 = choose(f3, "balanced", VOT)
    plans["d_v3_dengeli"] = summarize(b3, net)["plan"] if b3 else None
    plans["e_v3_yesil"] = summarize(green_pick(f3, b3), net)["plan"] if b3 else None
    pr = Params(depart_hour=hour, month=month, co2_objective=True, backup=True, **EPS)
    fr = timed("f", lambda: search(net, v, soc0, waiting, pr, **world))
    br = choose(fr, "balanced", VOT)
    plans["f_v3_dayanikli"] = summarize(br, net)["plan"] if br else None

    rows = []
    for strat, plan in plans.items():
        base = {"network": name, "vehicle": vname, "soc0": soc0, "depart_hour": hour, "season": season,
                "temp_c": temp_c, "strategy": strat, "front_size": len(f3) if strat.startswith(("d", "e")) else None}
        if plan is None:
            rows.append({**base, "feasible": False, "found_plan": False})
            continue
        r = simulate(net, v, soc0, plan, waiting, p, **world)
        violations = r.pop("violations", [])
        row = {**base, **r, "found_plan": True, "n_violations": len(violations), "plan": json.dumps(plan)}
        if r.get("total_min") is not None:
            row["cost_adj_try"] = energy_adjusted_cost(r, v, p, ref_price)
            for pf in P_FAILS:
                mc = monte_carlo(net, v, soc0, plan, waiting, p, n=MC_N, p_fail=pf, wait_cv=1.0,
                                 energy=world["energy"], seed=zlib.crc32(f"{name}|{vname}|{soc0}|{hour}|{season}".encode()))
                row[f"mc_success_p{int(pf * 100):02d}"] = mc["success"]
                row[f"mc_p95_min_p{int(pf * 100):02d}"] = mc["p95_min"]
        rows.append(row)
    for r in rows:
        r["search_s_c"], r["search_s_d"], r["search_s_f"] = timing.get("c"), timing.get("d"), timing.get("f")
    print(name, vname, soc0, hour, season, f"{time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def run(nets, synthetic, jobs=1, socs=(50, 80), hours=(8, 13, 18)):
    tf = temps(synthetic)
    tasks = [(name, net, vname, soc, hour, season, tf(name, SEASONS[season]), synthetic)
             for (name, net), vname, soc, hour, season in product(nets.items(), PROFILES, socs, hours, SEASONS)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            out = list(ex.map(run_one, tasks))
    else:
        out = [run_one(t) for t in tasks]
    return pd.DataFrame([r for rows in out for r in rows])


def summarize_results(df):
    """Strateji başına ortalamalar ve d_v3_dengeli'ye göre aynı senaryolarda eşleştirilmiş farklar.

    Ortalamalar yolculuğu tamamlanan (yolda kalmayan) satırlar üzerindendir. `safe_rate`, güvenlik payı
    (ara düğümlerde %10, varışta %15 SoC) hiç ihlal edilmeden tamamlanan senaryoların oranıdır.
    """
    key = ["network", "vehicle", "soc0", "depart_hour", "season"]
    df = df.copy()
    df["completed"] = df["total_min"].notna() if "total_min" in df else False
    done = df[df.completed]
    agg = done.groupby("strategy").agg(
        n=("total_min", "size"), total_min=("total_min", "mean"), wait_min=("wait_min", "mean"),
        fee_try=("fee_try", "mean"), wear_try=("wear_try", "mean"), cost_adj_try=("cost_adj_try", "mean"),
        co2_kg=("co2_kg", "mean"), arrival_soc=("arrival_soc", "mean"), stops=("stops", "mean"),
        mc_success_p05=("mc_success_p05", "mean"), mc_success_p15=("mc_success_p15", "mean"),
        mc_success_p25=("mc_success_p25", "mean"), mc_p95_min_p15=("mc_p95_min_p15", "mean"))
    g = df.groupby("strategy")
    agg["scenarios"] = g.size()
    agg["no_plan"] = g.found_plan.apply(lambda s: int((s != True).sum()))  # noqa: E712
    agg["stranded"] = g.apply(lambda x: int(((x.found_plan == True) & ~x.completed).sum()))  # noqa: E712
    agg["safe_rate"] = g.feasible.apply(lambda s: float((s == True).mean()))  # noqa: E712
    d = done[done.strategy == "d_v3_dengeli"].set_index(key)
    for strat in STRATEGIES:
        if strat == "d_v3_dengeli":
            continue
        o = done[done.strategy == strat].set_index(key)
        common = d.index.intersection(o.index)
        for col, name in [("total_min", "dmin"), ("cost_adj_try", "dcost_adj"), ("co2_kg", "dco2"), ("wear_try", "dwear"),
                          ("mc_success_p15", "dsucc15")]:
            agg.loc[strat, f"{name}_vs_d"] = float((o.loc[common, col] - d.loc[common, col]).mean()) if len(common) else np.nan
        agg.loc[strat, "n_paired"] = len(common)
    return agg.reindex(STRATEGIES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scenario", default=None, help="yalnız bu koridor (GitHub Actions matrisi için)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--summarize", action="store_true", help="results/v3_routes*.csv dosyalarından özet üret")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    if a.summarize:
        files = [f for f in sorted(out.glob("v3_routes_*.csv")) if f.stem != "v3_routes_all"] or sorted(out.glob("v3_routes.csv"))
        real = [f for f in files if not f.stem.endswith("_synthetic")]
        files = real or files  # gerçek ağ sonuçları varsa sentetik doğrulama özete karışmaz
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(out / "v3_routes_all.csv", index=False)
        s = summarize_results(df)
        s.to_csv(out / "v3_summary.csv")
        try:
            md = s.round(2).to_markdown()
        except ImportError:  # tabulate yoksa
            md = s.round(2).to_string()
        (out / "v3_summary.md").write_text(md, encoding="utf-8")
        print(s.round(2).to_string())
        return
    nets = load_nets(a.synthetic, a.scenario)
    df = run(nets, a.synthetic, a.jobs)
    tag = "_synthetic" if a.synthetic else (f"_{a.scenario}" if a.scenario else "")
    df.to_csv(out / f"v3_routes{tag}.csv", index=False)
    print(summarize_results(df).round(2).to_string())


if __name__ == "__main__":
    main()
