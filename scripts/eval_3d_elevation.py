"""Issue #33 Deneyleri: 3D Segment Eğim/Rejenerasyon vs. Net Δh Kıyaslaması,
Türkiye Gerçek EV Kataloğu ve 81-İl Dinamik Rota Doğrulaması.

Kullanım:
    python scripts/eval_3d_elevation.py

Çıktılar (`results/`):
  * v4_3d_elevation_eval.csv / .md   — 4 koridorda net Δh vs 3D kümülatif tırmanış/iniş enerji farkı
  * v4_ev_catalog_dynamic.csv / .md  — 6 yeni serbest şehirlerarası rota & Togg T10X / Tesla / BYD / Ioniq 5 kıyası
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.dynamic_route import build_dynamic_network, corridor_3d_ascent_descent, estimate_corridor_temp  # noqa: E402
from yolenerji.energy import BODIES, EnergyModel  # noqa: E402
from yolenerji.network import DEST, ORIGIN  # noqa: E402
from yolenerji.planner import corridor_temperature, plan_trip  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

RESULTS_DIR = ROOT / "results"
NETWORK_DIR = ROOT / "data" / "networks"


def evaluate_3d_elevation() -> pd.DataFrame:
    rows = []
    veh = PROFILES["togg_t10x_v2"]
    body = BODIES["togg_t10x_v2"]
    for np_file in sorted(NETWORK_DIR.glob("*.json")):
        scen = np_file.stem
        net = load_network(np_file)
        temp_c, _ = corridor_temperature(scen, 7)
        em_net = EnergyModel(net, veh, body, temp_c=temp_c)
        asc, dsc = corridor_3d_ascent_descent(net)
        em_3d = EnergyModel(net, veh, body, temp_c=temp_c, ascent_m=asc, descent_m=dsc)

        elev = net.meta.get("elev_m") or [0.0, 0.0]
        net_dh = float(elev[DEST] - elev[ORIGIN])
        cum_asc = float(asc[ORIGIN, DEST])
        cum_dsc = float(dsc[ORIGIN, DEST])
        kwh_net = float(em_net.kwh[ORIGIN, DEST])
        kwh_3d = float(em_3d.kwh[ORIGIN, DEST])
        delta_kwh = kwh_3d - kwh_net
        rows.append({
            "koridor": scen,
            "arac": veh.name,
            "mesafe_km": round(float(net.km[ORIGIN, DEST]), 1),
            "net_dh_m": round(net_dh, 1),
            "kumulatif_tirmanis_m": round(cum_asc, 1),
            "kumulatif_inis_m": round(cum_dsc, 1),
            "net_dh_kwh": round(kwh_net, 2),
            "segment_3d_kwh": round(kwh_3d, 2),
            "ek_enerji_kwh": round(delta_kwh, 2),
            "fark_pct": round(100.0 * delta_kwh / max(kwh_net, 1e-6), 2),
        })
    return pd.DataFrame(rows)


def evaluate_dynamic_routes_and_ev_catalog() -> pd.DataFrame:
    waiting = SyntheticHourly()
    test_cases = [
        ("İstanbul", "Samsun", "togg_t10x_v2"),
        ("Ankara", "Gaziantep", "tesla_model_y_lr"),
        ("İzmir", "Antalya", "togg_t10x_v1"),
        ("Bursa", "Antalya", "byd_atto3"),
        ("Eskişehir", "İzmir", "renault_megane_etech"),
        ("İstanbul", "Adana", "hyundai_ioniq5_lr"),
        ("Ankara", "Konya", "volvo_ex30_er"),
        ("İstanbul", "Edirne", "mg4_comfort"),
    ]
    rows = []
    for orig, dest, vkey in test_cases:
        net = build_dynamic_network(orig, dest, use_osrm=False)
        veh = PROFILES[vkey]
        t_c = estimate_corridor_temp(net.meta["origin_region"], net.meta["dest_region"], 7)
        res = plan_trip(
            net, veh, 80.0, waiting, Params(depart_hour=9.0, month=7),
            how="balanced", with_baselines=False, vehicle_key=vkey,
            temp_c=t_c, include_recommendations=False, mc_n=25,
        )
        c = res.get("chosen") if res.get("feasible") else None
        rows.append({
            "rota": f"{orig} → {dest}",
            "arac": veh.name,
            "koridor_istasyon": len(net.stations),
            "mesafe_km": round(float(net.km[ORIGIN, DEST]), 1),
            "uygulanabilir": bool(res.get("feasible")),
            "durak": int(c["stops"]) if c else -1,
            "toplam_sure_dk": round(float(c["total_min"]), 1) if c else -1.0,
            "ucret_tl": round(float(c["fee_try"]), 1) if c else -1.0,
            "co2_kg": round(float(c["co2_kg"]), 2) if c else -1.0,
            "varis_soc_pct": round(float(c["arrival_soc"]), 1) if c else -1.0,
        })
    return pd.DataFrame(rows)


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_3d = evaluate_3d_elevation()
    df_3d.to_csv(RESULTS_DIR / "v4_3d_elevation_eval.csv", index=False)
    (RESULTS_DIR / "v4_3d_elevation_eval.md").write_text(
        "# Issue #33 — 3D Segment Kümülatif Eğim/Rejenerasyon vs. Net Δh Enerji Kıyaslaması\n\n" + _to_markdown(df_3d),
        encoding="utf-8",
        newline="\n",
    )
    print("\n=== Issue #33a: 3D Segment Eğim vs Net Δh ===")
    print(df_3d.to_string(index=False))

    df_dyn = evaluate_dynamic_routes_and_ev_catalog()
    df_dyn.to_csv(RESULTS_DIR / "v4_ev_catalog_dynamic.csv", index=False)
    (RESULTS_DIR / "v4_ev_catalog_dynamic.md").write_text(
        "# Issue #33 — 81-İl Dinamik Şehirlerarası Rota ve Gerçek Türkiye EV Kataloğu Doğrulaması\n\n" + _to_markdown(df_dyn),
        encoding="utf-8",
        newline="\n",
    )
    print("\n=== Issue #33b: Serbest Şehirlerarası Rotalar & Gerçek EV Kataloğu ===")
    print(df_dyn.to_string(index=False))


if __name__ == "__main__":
    main()
