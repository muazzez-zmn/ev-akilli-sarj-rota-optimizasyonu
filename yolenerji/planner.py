"""Arayüz ve API için tek giriş noktası: bir yolculuğu planla, açıkla, baz çizgilerle kıyasla (issue #12).

Hesaplamanın tamamı burada; arayüz (app.py) yalnızca bu fonksiyonun çıktısını çizer.
"""
import math

import numpy as np
import pandas as pd

from .evaluate import energy_adjusted_cost, plan_cheapest, plan_shortest_greedy, simulate
from .network import DEST, ORIGIN
from .search import Params, choose, legs, search, summarize
from .waiting import ConstantWaiting

STRATEGY_LABELS = {
    "a_en_kisa_acgozlu": "(a) En kısa rota + açgözlü şarj",
    "b_en_ucuz": "(b) En ucuz istasyon",
    "c_sabit_bekleme": "(c) Saat bilgisiz bekleme",
    "d_onerilen": "(d) Önerilen",
}


def _clock(hour):
    h = hour % 24
    return f"{int(h):02d}:{int(round((h - int(h)) * 60)) % 60:02d}"


def _stop_rows(label, net, depart_hour):
    rows, t = [], 0.0
    for leg in legs(label):
        if "station" not in leg:
            t += leg["drive_min"]
            continue
        st = net.station(leg["from"])
        arrive = depart_hour + t / 60.0
        t += leg["wait_min"] + leg["charge_min"] + leg["drive_min"]
        rows.append({
            "Varış saati": _clock(arrive), "İstasyon": st.name, "Operatör": st.operator, "Güç (kW)": st.power_kw,
            "Tür": "DC" if st.dc else "AC", "Varış SoC (%)": round(leg["arrive_soc"], 1),
            "Çıkış SoC (%)": round(leg["depart_soc"], 1), "Bekleme (dk)": round(leg["wait_min"], 1),
            "Şarj (dk)": round(leg["charge_min"], 1), "Enerji (kWh)": round(leg["grid_kwh"], 1),
            "Birim fiyat (TL/kWh)": round(leg["price"], 2), "Ücret (TL)": round(leg["charge_cost"], 1),
            "Veri yaşı (gün)": None if math.isnan(st.data_age_days) else int(st.data_age_days),
            "Kaynak": st.source,
            "Gerekçe": (f"Sonraki ayak {leg['km']:.0f} km; %{leg['depart_soc']:.0f}'e şarj ile güvenlik payı korunur"),
        })
    return pd.DataFrame(rows)


def _path_coords(label, net):
    nodes = [ORIGIN] + [leg["to"] for leg in legs(label)]
    return [[float(c[1]), float(c[0])] for c in (net.coords(n) for n in nodes)]  # [lon, lat]


def plan_trip(net, vehicle, soc0, waiting, params=Params(), vot=300.0, how="balanced", with_baselines=True):
    """Dönüş sözlüğü: pareto (DataFrame), chosen (özet), stops (DataFrame), path ([lon,lat]...), baselines."""
    front = search(net, vehicle, soc0, waiting, params)
    if not front:
        return {"feasible": False, "message": "Bu ayarlarla uygulanabilir rota bulunamadı (menzil/istasyon yetersiz)."}
    best = choose(front, how, vot)
    pareto = pd.DataFrame([{
        "Süre (dk)": round(r.time, 1), "Ücret (TL)": round(r.cost, 1), "Durak": r.stops,
        "Varış SoC (%)": round(r.soc, 1), "Seçilen": r is best,
        "Rota": " → ".join(summarize(r, net)["route"]),
    } for r in front])
    out = {"feasible": True, "pareto": pareto, "chosen": summarize(best, net), "stops": _stop_rows(best, net, params.depart_hour),
           "path": _path_coords(best, net), "front_labels": front}
    if with_baselines:
        const = ConstantWaiting(float(np.mean([waiting.minutes(s, params.depart_hour + 2) for s in net.stations])))
        cfront = search(net, vehicle, soc0, const, params)
        plans = {"a_en_kisa_acgozlu": plan_shortest_greedy(net, vehicle, soc0, params),
                 "b_en_ucuz": plan_cheapest(net, vehicle, soc0, params),
                 "c_sabit_bekleme": summarize(choose(cfront, how, vot), net)["plan"] if cfront else None,
                 "d_onerilen": out["chosen"]["plan"]}
        ref = float(np.median([s.price_try_per_kwh for s in net.stations if s.dc] or [10.0]))
        rows = []
        for k, plan in plans.items():
            if plan is None:
                rows.append({"Strateji": STRATEGY_LABELS[k], "Uygulanabilir": False})
                continue
            r = simulate(net, vehicle, soc0, plan, waiting, params)
            row = {"Strateji": STRATEGY_LABELS[k], "Uygulanabilir": bool(r["feasible"])}
            if r.get("total_min") is not None:
                row.update({"Süre (dk)": round(r["total_min"], 1), "Bekleme (dk)": round(r["wait_min"], 1),
                            "Ücret (TL)": round(r["cost_try"], 1), "Varış SoC (%)": round(r["arrival_soc"], 1),
                            "Kalan enerjiye göre düzeltilmiş ücret (TL)": round(energy_adjusted_cost(r, vehicle, params, ref), 1),
                            "Durak": r["stops"]})
            rows.append(row)
        out["baselines"] = pd.DataFrame(rows)
    return out
