"""Baz çizgiler ve önerilen yöntemin senaryo ızgarasında karşılaştırılması (issue #10).

Kullanım:
    python run_experiments.py                 # data/networks/*.json (gerçek ağlar)
    python run_experiments.py --synthetic     # sentetik koridorlar (yalnız yöntem doğrulaması)
Çıktı: results/routes.csv (her senaryo × strateji) ve results/summary.csv.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from yolenerji.evaluate import energy_adjusted_cost, plan_cheapest, plan_search, plan_shortest_greedy, simulate
from yolenerji.network import synthetic_corridor
from yolenerji.scenarios import load_network
from yolenerji.search import Params
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import ConstantWaiting, SyntheticHourly

STRATEGIES = ["a_en_kisa_acgozlu", "b_en_ucuz", "c_sabit_bekleme", "d_onerilen"]


def networks(synthetic):
    if synthetic:
        return {f"sentetik-{s}": synthetic_corridor(450, 16, seed=s) for s in range(3)}
    files = sorted(Path("data/networks").glob("*.json"))
    if not files:
        raise SystemExit("data/networks boş: önce scripts/build_network.py (ya da --synthetic)")
    return {f.stem: load_network(f) for f in files}


def run(nets, socs=(50, 80, 100), hours=(7, 12, 17, 22), vot=300.0):
    rows = []
    true_wait = SyntheticHourly()  # ACN tabanlı model (#9) gelene kadar SENTETİK
    for (name, net), vname, soc, hour in product(nets.items(), PROFILES, socs, hours):
        v, p = PROFILES[vname], Params(depart_hour=hour)
        const = ConstantWaiting(float(np.mean([true_wait.mean_minutes(s) for s in net.stations])))
        ref_price = float(np.median([s.price_try_per_kwh for s in net.stations if s.dc] or [10.0]))
        t0 = time.perf_counter()
        plans = {"a_en_kisa_acgozlu": plan_shortest_greedy(net, v, soc, p),
                 "b_en_ucuz": plan_cheapest(net, v, soc, p),
                 "c_sabit_bekleme": plan_search(net, v, soc, const, p, vot=vot)[0],
                 "d_onerilen": plan_search(net, v, soc, true_wait, p, vot=vot)[0]}
        for strat, plan in plans.items():
            base = {"network": name, "vehicle": vname, "soc0": soc, "depart_hour": hour, "strategy": strat}
            if plan is None:
                rows.append({**base, "feasible": False, "found_plan": False})
                continue
            r = simulate(net, v, soc, plan, true_wait, p)
            r.pop("violations", None)
            if r.get("feasible"):
                r["cost_adj_try"] = energy_adjusted_cost(r, v, p, ref_price)
            rows.append({**base, **r, "found_plan": True, "plan": json.dumps(plan)})
        print(name, vname, soc, hour, f"{time.perf_counter() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    ok = df[df.feasible == True]  # noqa: E712
    agg = ok.groupby("strategy").agg(n=("total_min", "size"), total_min=("total_min", "mean"),
                                     wait_min=("wait_min", "mean"), cost_try=("cost_try", "mean"),
                                     cost_adj_try=("cost_adj_try", "mean"), arrival_soc=("arrival_soc", "mean"),
                                     stops=("stops", "mean"))
    agg["infeasible_or_no_plan"] = df.groupby("strategy").feasible.apply(lambda s: int((s != True).sum()))  # noqa: E712
    # önerilene göre eşleştirilmiş farklar (aynı senaryo)
    key = ["network", "vehicle", "soc0", "depart_hour"]
    d = ok[ok.strategy == "d_onerilen"].set_index(key)
    for strat in STRATEGIES[:-1]:
        o = ok[ok.strategy == strat].set_index(key)
        common = d.index.intersection(o.index)
        agg.loc[strat, "d_vs_this_min"] = float((d.loc[common, "total_min"] - o.loc[common, "total_min"]).mean())
        agg.loc[strat, "d_vs_this_cost_adj"] = float((d.loc[common, "cost_adj_try"] - o.loc[common, "cost_adj_try"]).mean())
    return agg.reindex(STRATEGIES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--vot", type=float, default=300.0, help="zaman değeri, TL/saat (dengeli seçim)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df = run(networks(a.synthetic), vot=a.vot)
    tag = "_synthetic" if a.synthetic else ""
    df.to_csv(out / f"routes{tag}.csv", index=False)
    s = summarize(df)
    s.to_csv(out / f"summary{tag}.csv")
    print(s.round(1).to_string())


if __name__ == "__main__":
    main()
