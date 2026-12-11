"""Karşı-Olgusal XAI ('Ne Olurdu?') koridor deneyi (issue #10, #12).

4 gerçek Türkiye koridorunda (orta araç, %70 başlangıç şarjı, 13:00 Temmuz, Lag-MLP bekleme)
5 karşı-olgusal değişimin süre, maliyet, CO2 ve durak sayısına etkisini özetler.

Çıktılar: `results/v4_whatif_xai.csv` ve `results/v4_whatif_xai.md`.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.explain import run_what_if  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting_ml import SequenceMLPWaiting, generate_acn_like_sessions  # noqa: E402

RESULTS_DIR = ROOT / "results"
NETWORK_DIR = ROOT / "data" / "networks"


def main():
    scenarios = sorted(p.stem for p in NETWORK_DIR.glob("*.json"))
    veh = PROFILES["orta"]
    waiting = SequenceMLPWaiting(hidden1=32, hidden2=16, epochs=75, lr=0.015, seed=42).fit(
        generate_acn_like_sessions(n_samples=1400, seed=42)
    )
    rows = []
    for scen in scenarios:
        net = load_network(NETWORK_DIR / f"{scen}.json")
        res = run_what_if(
            net, veh, 70.0, waiting, Params(depart_hour=13.0, month=7),
            scenario_name=scen, vehicle_key="orta", mode="balanced", break_profile="yemek_kahve",
        )
        for cf in res["counterfactuals"]:
            rows.append({
                "senaryo": scen,
                "karsi_olgu": cf["id"],
                "aciklama": cf["label"],
                "uygulanabilir": cf["feasible"],
                "delta_sure_dk": cf["delta_min"],
                "delta_maliyet_tl": cf["delta_cost_try"],
                "delta_co2_kg": cf["delta_co2_kg"],
                "delta_durak": cf["delta_stops"],
                "delta_mola_puan": cf["delta_break_quality_pct"],
                "rota_degisti": cf["route_changed"],
            })
    raw = pd.DataFrame(rows)
    summary = raw.groupby("karsi_olgu", as_index=False, sort=False).agg(
        koridor_n=("senaryo", "count"),
        ort_delta_sure_dk=("delta_sure_dk", "mean"),
        ort_delta_maliyet_tl=("delta_maliyet_tl", "mean"),
        ort_delta_co2_kg=("delta_co2_kg", "mean"),
        ort_delta_durak=("delta_durak", "mean"),
        ort_delta_mola_puan=("delta_mola_puan", "mean"),
        rota_degisen=("rota_degisti", "sum"),
    )
    for col in ("ort_delta_sure_dk", "ort_delta_maliyet_tl", "ort_delta_co2_kg", "ort_delta_durak", "ort_delta_mola_puan"):
        summary[col] = summary[col].round(2)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "v4_whatif_xai.csv", index=False)
    cols = list(summary.columns)
    md_lines = [
        "# Karşı-Olgusal XAI ('Ne Olurdu?') — 4 Türkiye Koridoru Özeti (Taban: %70 SoC, 13:00 Temmuz, Lag-MLP)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in summary.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    (RESULTS_DIR / "v4_whatif_xai.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n=== Karşı-Olgusal XAI Özeti ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
