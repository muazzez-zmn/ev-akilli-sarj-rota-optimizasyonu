"""Arayüz ve API için tek giriş noktası: bir yolculuğu planla, açıkla, baz çizgilerle kıyasla.

v3: plan, "gerçek dünya" modelleriyle yapılır ve değerlendirilir:
  * fiziksel enerji (eğim + hız + sıcaklık; yükseklik ağ dosyasında varsa) — `energy.EnergyModel`
  * şebeke karbon yoğunluğu (EPİAŞ saatlik tablo; yoksa sabit TR ortalaması) — `carbon.load_carbon`
  * batarya yıpranma maliyeti — `wear.WearModel`
  * belirsizlik altında güvenilirlik (istasyon kullanılamazlığı + rastgele bekleme) — `robust.monte_carlo`

Hesaplamanın tamamı burada; arayüzler (api.py, app.py) yalnızca bu fonksiyonun çıktısını çizer.
"""
from dataclasses import replace
import math
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from .carbon import load_carbon
from .energy import BODIES, T_REF_C, ConstantEnergy, EnergyModel
from .evaluate import energy_adjusted_cost, plan_cheapest, plan_shortest_greedy, simulate
from .network import ORIGIN
from .nlp_absa import get_absa_analyzer
from .recommender import BREAK_PROFILES, recommend_for_stop, route_break_quality, station_break_scores
from .road_risk import RoadConditions, RoadSegmentRisk, apply_road_conditions, corridor_risk_markers
from .robust import monte_carlo
from .search import Params, choose, legs, search_relaxed as search, summarize
from .wear import WearModel

STRATEGY_LABELS = {
    "a_en_kisa_acgozlu": "(a) En kısa rota + açgözlü şarj",
    "b_en_ucuz": "(b) En ucuz istasyon",
    "c_v2": "(c) v2: sabit tüketim, yıpranma/karbon yok",
    "d_onerilen": "(d) Önerilen (v3)",
}
MODES = ("balanced", "fastest", "cheapest", "greenest", "robust", "comfort")
CLIMATE_CSV = Path(__file__).resolve().parents[1] / "data" / "climate" / "monthly_temp.csv"
UI_EPS = dict(eps_min=2.0, eps_try=10.0, eps_co2=1.0, eps_soc=1.0)  # deneylerle aynı ε değerleri


def corridor_temperature(scenario, month, path=CLIMATE_CSV):
    """Koridorun o aydaki ortalama sıcaklığı (°C) ve kaynağı. Veri yoksa AAA taban sıcaklığı."""
    try:
        t = pd.read_csv(path)
        row = t[(t.scenario == scenario) & (t.month == int(month))]
        if len(row):
            return float(row.temp_c.iloc[-1]), f"ERA5 {int(row.year.iloc[-1])} aylık ortalama (Open-Meteo)"
    except (OSError, ValueError, AttributeError):
        pass
    return T_REF_C, "veri yok: 23,9 °C taban sıcaklığı varsayıldı"


def build_world(net, vehicle, vehicle_key=None, temp_c=T_REF_C, physics=True, road_conditions=None):
    """Planlama ve değerlendirmede kullanılan modeller (enerji, karbon, yıpranma)."""
    body = BODIES.get(vehicle_key)
    energy = (
        EnergyModel(net, vehicle, body, temp_c=temp_c, road_conditions=road_conditions)
        if physics and body is not None else ConstantEnergy(net, vehicle)
    )
    return {"energy": energy, "carbon": load_carbon(), "wear": WearModel()}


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
            "Yıpranma (TL)": round(leg.get("wear_try", 0.0), 1),
            "Şebeke (gCO2/kWh)": round(leg.get("g_per_kwh", 0.0)),
            "CO2 (kg)": round(leg.get("co2_kg", 0.0), 2),
            "Veri yaşı (gün)": None if math.isnan(st.data_age_days) else int(st.data_age_days),
            "Kaynak": st.source,
            "Gerekçe": (f"Sonraki ayak {leg['km']:.0f} km; %{leg['depart_soc']:.0f}'e şarj ile güvenlik payı korunur"),
        })
    return pd.DataFrame(rows)


def _path_coords(label, net):
    nodes = [ORIGIN] + [leg["to"] for leg in legs(label)]
    return [[float(c[1]), float(c[0])] for c in (net.coords(n) for n in nodes)]  # [lon, lat]


def _reliability(net, vehicle, soc0, plan, waiting, params, energy, p_fail, n):
    if plan is None:
        return None
    seed = zlib.crc32(repr((len(plan), soc0, params.depart_hour)).encode())
    mc = monte_carlo(net, vehicle, soc0, plan, waiting, params, n=n, p_fail=p_fail, wait_cv=1.0, energy=energy, seed=seed)
    return {"success": mc["success"], "p95_min": mc["p95_min"], "mean_min": mc["mean_min"],
            "mean_diversions": mc["mean_diversions"], "p_fail": p_fail, "n": n}


def _stop_recommendations(label, net, depart_hour, poi_map, profile, analyzer, cache, station_scores, top_k=3):
    """Seçilen rotadaki her şarj durağı için mola süresine ve varış saatine uygun top-K mekân önerisi."""
    out, t = [], 0.0
    for leg in legs(label):
        if "station" not in leg:
            t += leg["drive_min"]
            continue
        st = net.station(leg["from"])
        arrive = depart_hour + t / 60.0
        break_min = leg["wait_min"] + leg["charge_min"]
        t += break_min + leg["drive_min"]
        recs = recommend_for_stop(
            poi_map.get(st.id, []),
            break_min=break_min,
            arrive_hour=arrive,
            profile=profile,
            analyzer=analyzer,
            top_k=top_k,
            sentiment_cache=cache,
        )
        out.append({
            "station_id": st.id,
            "station_name": st.name,
            "arrive_clock": _clock(arrive),
            "break_min": round(break_min, 1),
            "station_break_quality": round(station_scores.get(st.id, 0.5), 3),
            "recommendations": [r.to_dict() for r in recs],
        })
    return out


def plan_trip(net, vehicle, soc0, waiting, params=Params(), vot=300.0, how="balanced", with_baselines=True,
              vehicle_key=None, temp_c=T_REF_C, physics=True, carbon_price=0.0, p_fail=0.15, mc_n=200,
              break_profile="dengeli", absa_backend="lexicon", include_recommendations=True, break_value_try=450.0,
              road_rdi=0.0, speed_limit_kmh=None, road_affected_share=0.50, road_segments=()):
    """Dönüş sözlüğü: pareto, chosen (özet + güvenilirlik + mola kalitesi), stops, stop_recommendations, road_markers, path, baselines, world.

    how: 'balanced' | 'fastest' | 'cheapest' | 'greenest' | 'robust' | 'comfort' (mola kalitesi odaklı).
    Maliyet = şarj ücreti + batarya yıpranması (TL). carbon_price (TL/kg CO2) dengeli seçimde kullanılır.
    """
    how = how if how in MODES else "balanced"
    break_profile = break_profile if break_profile in BREAK_PROFILES else "dengeli"
    parsed_segs = tuple(
        s if isinstance(s, RoadSegmentRisk) else RoadSegmentRisk(
            start_km=float(s["start_km"]),
            end_km=float(s["end_km"]),
            rdi=float(s.get("rdi", 0.0)),
            speed_limit_kmh=None if s.get("speed_limit_kmh") in (None, "", 0) else float(s["speed_limit_kmh"]),
            lat=None if s.get("lat") is None else float(s["lat"]),
            lon=None if s.get("lon") is None else float(s["lon"]),
            label=str(s.get("label", "")),
        )
        for s in (road_segments or ())
    )
    rc = RoadConditions(
        rdi=float(road_rdi),
        speed_limit_kmh=speed_limit_kmh,
        affected_share=float(road_affected_share),
        segments=parsed_segs,
    )
    active_net = apply_road_conditions(net, rc) if not rc.is_neutral else net
    world = build_world(active_net, vehicle, vehicle_key, temp_c, physics, road_conditions=rc if not rc.is_neutral else None)
    p = replace(params, co2_objective=(how != "comfort"), backup=(how == "robust"), eps_break=0.08,
                **{k: max(getattr(params, k), v) for k, v in UI_EPS.items()})

    if include_recommendations or how == "comfort":
        try:
            analyzer = get_absa_analyzer("tfidf" if absa_backend == "lexicon" else absa_backend)
        except Exception:  # noqa: BLE001
            analyzer = get_absa_analyzer("lexicon")
    else:
        analyzer = None
    station_scores, poi_map, sent_cache = (
        station_break_scores(active_net, profile=break_profile, analyzer=analyzer, ref_hour=p.depart_hour)
        if analyzer is not None else (None, {}, {})
    )
    # Konfor modunda mola kalitesi 4. ölçüt olarak aramaya dahil edilir; böylece kaliteli duraklar budanmaz
    search_kw = dict(world)
    if how == "comfort" and station_scores is not None:
        search_kw["break_scores"] = station_scores
    front = search(active_net, vehicle, soc0, waiting, p, **search_kw)
    if not front and how == "robust":
        return {"feasible": False, "message": "Yedek istasyon kısıtıyla uygulanabilir rota bulunamadı; "
                                              "'Dengeli' seçeneğini deneyin ya da başlangıç şarjını artırın."}
    if not front:
        return {"feasible": False, "message": "Bu ayarlarla uygulanabilir rota bulunamadı (menzil/istasyon yetersiz)."}
    best = choose(
        front,
        "balanced" if how == "robust" else how,
        vot,
        carbon_price,
        break_scores=station_scores,
        net=active_net,
        break_value_try=break_value_try,
    )
    pareto = pd.DataFrame([{
        "Süre (dk)": round(r.time, 1), "Maliyet (TL)": round(r.cost, 1), "Ücret (TL)": round(r.fee, 1),
        "Yıpranma (TL)": round(r.wear, 1), "CO2 (kg)": round(r.co2, 2), "Durak": r.stops,
        "Varış SoC (%)": round(r.soc, 1),
        "Mola Kalitesi (%)": round(100.0 * route_break_quality(r, active_net, station_scores), 1) if station_scores else None,
        "Seçilen": r is best,
        "Rota": " → ".join(summarize(r, active_net)["route"]),
    } for r in front])
    chosen = summarize(best, active_net)
    chosen["reliability"] = _reliability(active_net, vehicle, soc0, chosen["plan"], waiting, p, world["energy"], p_fail, mc_n)
    chosen["break_quality"] = round(route_break_quality(best, active_net, station_scores), 3) if station_scores else None
    stop_recs = (
        _stop_recommendations(best, active_net, p.depart_hour, poi_map, break_profile, analyzer, sent_cache, station_scores)
        if include_recommendations and analyzer is not None else []
    )
    out = {"feasible": True, "pareto": pareto, "chosen": chosen, "stops": _stop_rows(best, active_net, p.depart_hour),
           "stop_recommendations": stop_recs, "road_markers": corridor_risk_markers(active_net, rc),
           "path": _path_coords(best, active_net), "front_labels": front,
           "world": {"temp_c": float(temp_c), "physics": isinstance(world["energy"], EnergyModel),
                     "elevation": active_net.meta.get("elev_m") is not None,
                     "carbon_source": getattr(world["carbon"], "source", ""),
                     "carbon_hourly": type(world["carbon"]).__name__ == "HourlyCarbon",
                     "wear_try_per_kwh": world["wear"].base_try_per_kwh, "p_fail": p_fail,
                     "break_profile": break_profile,
                     "absa_backend": analyzer.name if analyzer is not None else None,
                     "road_rdi": round(rc.rdi, 3),
                     "speed_limit_kmh": rc.speed_limit_kmh,
                     "crr_multiplier": round(rc.crr_multiplier(), 3)}}
    if with_baselines:
        p2 = replace(p, co2_objective=False, backup=False)
        cfront = search(net, vehicle, soc0, waiting, p2, energy=ConstantEnergy(net, vehicle))
        cbest = choose(cfront, "balanced", vot)
        plans = {"a_en_kisa_acgozlu": plan_shortest_greedy(active_net, vehicle, soc0, p, energy=world["energy"]),
                 "b_en_ucuz": plan_cheapest(active_net, vehicle, soc0, p, energy=world["energy"]),
                 "c_v2": summarize(cbest, net)["plan"] if cbest else None,
                 "d_onerilen": chosen["plan"]}
        ref = float(np.median([s.price_try_per_kwh for s in active_net.stations if s.dc] or [10.0]))
        rows = []
        for k, plan in plans.items():
            if plan is None:
                rows.append({"Strateji": STRATEGY_LABELS[k], "Uygulanabilir": False, "Not": "plan bulunamadı"})
                continue
            r = simulate(active_net, vehicle, soc0, plan, waiting, p, **world)
            row = {"Strateji": STRATEGY_LABELS[k], "Uygulanabilir": bool(r["feasible"]),
                   "Not": "" if r["feasible"] else "gerçek tüketimle yolda kalır ya da güvenlik payını ihlal eder"}
            if r.get("total_min") is not None:
                rel = _reliability(active_net, vehicle, soc0, plan, waiting, p, world["energy"], p_fail, mc_n)
                row.update({"Süre (dk)": round(r["total_min"], 1), "Bekleme (dk)": round(r["wait_min"], 1),
                            "Ücret (TL)": round(r["fee_try"], 1), "Yıpranma (TL)": round(r["wear_try"], 1),
                            "CO2 (kg)": round(r["co2_kg"], 2), "Varış SoC (%)": round(r["arrival_soc"], 1),
                            "Kalan enerjiye göre düzeltilmiş ücret (TL)": round(energy_adjusted_cost(r, vehicle, p, ref), 1),
                            "Varış olasılığı (%)": round(100 * rel["success"], 1), "Durak": r["stops"]})
            rows.append(row)
        out["baselines"] = pd.DataFrame(rows)
    return out
