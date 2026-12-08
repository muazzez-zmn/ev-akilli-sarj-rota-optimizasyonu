"""Duyarlılık analizi: fiziksel enerji modelinin kalibrasyon hızı (V_REF).

Profillerin nominal tüketimi (kWh/100 km) hangi hızda geçerli kabul edilirse, otoyol hızlarındaki
ek aerodinamik tüketim o kadar değişir. Ana deneyde V_REF = 90 km/s varsayılmıştır. Bu betik
v2 planlarının (sabit tüketimle planlama) "gerçek" fiziksel model altında yolda kalma oranının ve
v3 planının sonuçlarının V_REF ∈ {90, 100, 110, 120} için nasıl değiştiğini ölçer.

Izgara: 4 koridor × 3 araç × SoC0 {50, 80} × mevsim {Ocak, Temmuz}; kalkış 13:00.
Çıktı: results/v3_sensitivity_vref.csv ve .md
"""
from itertools import product
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.carbon import load_carbon  # noqa: E402
from yolenerji.energy import BODIES, ConstantEnergy, EnergyModel  # noqa: E402
from yolenerji.evaluate import simulate  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params, choose, search_relaxed, summarize  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402
from yolenerji.wear import WearModel  # noqa: E402

VREFS = (90.0, 100.0, 110.0, 120.0)
EPS = dict(eps_min=2.0, eps_try=10.0, eps_co2=1.0, eps_soc=1.0)
VOT = 300.0


def main():
    temps = pd.read_csv("data/climate/monthly_temp.csv").set_index(["scenario", "month"]).temp_c
    nets = {f.stem: load_network(f) for f in sorted(Path("data/networks").glob("*.json"))}
    waiting, carbon, wear = SyntheticHourly(), load_carbon(), WearModel()
    rows = []
    for (name, net), vname, soc0, month in product(nets.items(), PROFILES, (50, 80), (1, 7)):
        v, body, temp = PROFILES[vname], BODIES[vname], float(temps.loc[(name, month)])
        p2 = Params(depart_hour=13, month=month, **{k: x for k, x in EPS.items() if k != "eps_co2"})
        b2 = choose(search_relaxed(net, v, soc0, waiting, p2, energy=ConstantEnergy(net, v)), "balanced", VOT)
        plan2 = summarize(b2, net)["plan"] if b2 else None
        p3 = Params(depart_hour=13, month=month, co2_objective=True, **EPS)
        for vref in VREFS:
            world = dict(energy=EnergyModel(net, v, body, temp_c=temp, v_ref_kmh=vref), carbon=carbon, wear=wear)
            row = {"network": name, "vehicle": vname, "soc0": soc0, "month": month, "v_ref": vref}
            if plan2 is not None:
                r2 = simulate(net, v, soc0, plan2, waiting, p3, **world)
                row.update(v2_safe=bool(r2["feasible"]), v2_stranded=r2.get("total_min") is None)
            b3 = choose(search_relaxed(net, v, soc0, waiting, p3, **world), "balanced", VOT)
            if b3 is not None:
                r3 = simulate(net, v, soc0, summarize(b3, net)["plan"], waiting, p3, **world)
                row.update(v3_found=True, v3_safe=bool(r3["feasible"]), v3_min=r3["total_min"],
                           v3_cost=r3["cost_try"], v3_co2=r3["co2_kg"], v3_kwh=r3["grid_kwh"])
            else:
                row.update(v3_found=False)
            rows.append(row)
        print(name, vname, soc0, month, flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/v3_sensitivity_vref.csv", index=False)
    g = df.groupby("v_ref").agg(
        n=("network", "size"),
        v2_planli=("v2_safe", lambda s: int(s.notna().sum())),
        v2_guvenli_oran=("v2_safe", lambda s: float(s.dropna().astype(bool).mean())),
        v2_yolda_kalma_oran=("v2_stranded", lambda s: float(s.dropna().astype(bool).mean())),
        v3_plan_oran=("v3_found", "mean"),
        v3_guvenli_oran=("v3_safe", lambda s: float(s.dropna().astype(bool).mean())),
        v3_sure_dk=("v3_min", "mean"), v3_maliyet_tl=("v3_cost", "mean"),
        v3_co2_kg=("v3_co2", "mean"), v3_sebeke_kwh=("v3_kwh", "mean"),
    ).round(3)
    try:
        md = g.to_markdown()
    except ImportError:
        md = g.to_string()
    Path("results/v3_sensitivity_vref.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
