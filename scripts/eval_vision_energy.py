"""AS5 Deneyleri: Dashcam yol hasarı / trafik işareti algılama performansı ve fiziksel enerji etkisi (v4 #28).

Kullanım:
    python scripts/eval_vision_energy.py

Çıktılar (`results/`):
  * v4_vision_benchmark.csv / .md — 3 koridor dashcam sahnesinde RDI, hız levhası ve çıkarım süresi
  * v4_vision_energy.csv / .md    — 4 gerçek Türkiye koridorunda yol hasarı (RDI) & hız levhası duyarlılık analizi
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.energy import BODIES, EnergyModel  # noqa: E402
from yolenerji.evaluate import simulate  # noqa: E402
from yolenerji.network import DEST, ORIGIN  # noqa: E402
from yolenerji.planner import build_world, corridor_temperature, plan_trip  # noqa: E402
from yolenerji.road_risk import RoadConditions, apply_road_conditions  # noqa: E402
from yolenerji.road_vision import SAMPLE_SCENES, get_road_detector  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

RESULTS_DIR = ROOT / "results"
NETWORK_DIR = ROOT / "data" / "networks"

ROAD_SCENARIOS = (
    ("0_temiz_otoyol", 0.00, None, "Temiz Otoyol (RDI 0,00)"),
    ("1_hafif_catlak", 0.35, 100.0, "Orta Çatlak + 100 km/s Levha"),
    ("2_bolu_gecidi", 0.55, 80.0, "Bolu Geçidi Hasarı + 80 km/s"),
    ("3_toros_cukur", 0.80, 70.0, "Ağır Çukurlu Kesim + 70 km/s"),
)


def evaluate_vision_scenes(backend: str = "heuristic") -> pd.DataFrame:
    det = get_road_detector(backend)
    rows = []
    for sid, cfg in SAMPLE_SCENES.items():
        # Isınma + 5 tekrar ortalama çıkarım süresi
        _ = det.inspect_sample(sid)
        t0 = time.perf_counter()
        last = None
        for _ in range(5):
            last = det.inspect_sample(sid)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        rows.append({
            "sahne_id": sid,
            "sahne": cfg["title"],
            "hasar_sayisi": sum(1 for d in last.detections if d.kind == "damage"),
            "levha_sayisi": sum(1 for d in last.detections if d.kind == "sign"),
            "rdi": round(last.rdi, 3),
            "risk_seviyesi": last.risk_level,
            "hiz_levhasi_kmh": last.detected_speed_limit_kmh if last.detected_speed_limit_kmh else "—",
            "cikarim_ms": round(avg_ms, 1),
            "fps": round(1000.0 / max(avg_ms, 0.1), 1),
            "arka_uc": last.backend,
        })
    return pd.DataFrame(rows)


def evaluate_vision_energy() -> pd.DataFrame:
    scenarios = sorted(p.stem for p in NETWORK_DIR.glob("*.json"))
    waiting = SyntheticHourly()
    veh = PROFILES["orta"]
    body = BODIES["orta"]
    rows = []

    for scen in scenarios:
        net = load_network(NETWORK_DIR / f"{scen}.json")
        for month in (1, 7):
            temp_c, _ = corridor_temperature(scen, month)
            p = Params(depart_hour=9.0, month=month)
            base_plan_res = plan_trip(
                net, veh, 65.0, waiting, p, how="balanced", with_baselines=False,
                vehicle_key="orta", temp_c=temp_c, include_recommendations=False, mc_n=10,
            )
            base_plan = base_plan_res["chosen"]["plan"] if base_plan_res["feasible"] else None
            base_em = EnergyModel(net, veh, body, temp_c=temp_c)
            base_direct_kwh = float(base_em.kwh[ORIGIN, DEST])

            for key, rdi, slimit, label in ROAD_SCENARIOS:
                rc = RoadConditions(rdi=rdi, speed_limit_kmh=slimit, affected_share=0.50)
                mod_net = apply_road_conditions(net, rc)
                mod_world = build_world(mod_net, veh, "orta", temp_c=temp_c, physics=True, road_conditions=rc if not rc.is_neutral else None)
                mod_direct_kwh = float(mod_world["energy"].kwh[ORIGIN, DEST])

                res = plan_trip(
                    net, veh, 65.0, waiting, p, how="balanced", with_baselines=False,
                    vehicle_key="orta", temp_c=temp_c, include_recommendations=False, mc_n=10,
                    road_rdi=rdi, speed_limit_kmh=slimit, road_affected_share=0.50,
                )
                # RDI bilmeden yapılmış baz plan, hasarlı yolda güvenli kalıyor mu?
                blind_sim = simulate(mod_net, veh, 65.0, base_plan, waiting, p, **mod_world) if base_plan is not None else {"feasible": False}
                c = res["chosen"]
                rows.append({
                    "senaryo": scen,
                    "ay": month,
                    "yol_kosulu": label,
                    "rdi": rdi,
                    "hiz_levhasi_kmh": slimit or 0.0,
                    "crr_carpani": round(rc.crr_multiplier(), 3),
                    "direkt_kwh": round(mod_direct_kwh, 2),
                    "delta_kwh_pct": round(100.0 * (mod_direct_kwh - base_direct_kwh) / max(base_direct_kwh, 1e-6), 2),
                    "toplam_sure_dk": round(c["total_min"], 1),
                    "surus_dk": round(c["drive_min"], 1),
                    "ucret_tl": round(c["fee_try"], 1),
                    "co2_kg": round(c["co2_kg"], 2),
                    "durak": c["stops"],
                    "v3_plan_guvenli_mi": bool(blind_sim["feasible"]),
                })

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["yol_kosulu", "rdi", "crr_carpani"], as_index=False, sort=False).agg(
        senaryo_sayisi=("durak", "count"),
        ort_direkt_kwh=("direkt_kwh", "mean"),
        ort_delta_kwh_pct=("delta_kwh_pct", "mean"),
        ort_toplam_sure_dk=("toplam_sure_dk", "mean"),
        ort_ucret_tl=("ucret_tl", "mean"),
        ort_co2_kg=("co2_kg", "mean"),
        ort_durak=("durak", "mean"),
        v3_kor_plan_guvenli_pct=("v3_plan_guvenli_mi", lambda s: 100.0 * s.mean()),
    )
    for col in summary.columns:
        if col not in ("yol_kosulu", "senaryo_sayisi"):
            summary[col] = summary[col].round(2)
    return summary


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, stem: str, title: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{stem}.csv", index=False)
    (RESULTS_DIR / f"{stem}.md").write_text(f"# {title}\n\n" + _to_markdown(df), encoding="utf-8")


def main():
    df_vis = evaluate_vision_scenes()
    save_table(df_vis, "v4_vision_benchmark", "AS5.1 — Dashcam Yol Hasarı ve Trafik İşareti Algılama Performansı")
    print("\n=== AS5.1: Dashcam Algılama Performansı ===")
    print(df_vis.to_string(index=False))

    df_eng = evaluate_vision_energy()
    save_table(df_eng, "v4_vision_energy", "AS5.2 — 4 Türkiye Koridorunda Yol Hasarı (RDI) ve Hız Levhası Enerji/Süre Duyarlılığı")
    print("\n=== AS5.2: Yol Hasarı Fiziksel Enerji & Rota Duyarlılığı ===")
    print(df_eng.to_string(index=False))


if __name__ == "__main__":
    main()
