"""Issue #35 Deneyi: YolEnerji v4 REST API eşzamanlı yük ve gecikme (P50/P95/P99 & RPS) kıyaslaması.

Kullanım:
    python scripts/eval_load_test.py

Çıktılar (`results/`):
    * v4_load_test.csv / .md — 7 temel API uç noktasında çoklu iş parçacıklı gecikme ve işlem hacmi raporu.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api as yolapi  # noqa: E402
from yolenerji.db import YolEnerjiDB  # noqa: E402

RESULTS_DIR = ROOT / "results"


def _bench_endpoint(name: str, method: str, path: str, payload: dict | None, n_requests: int, workers: int) -> dict:
    def one(_):
        client = yolapi.app.test_client()
        t0 = time.perf_counter()
        if method == "GET":
            r = client.get(path)
        else:
            r = client.post(path, json=payload)
        dt = (time.perf_counter() - t0) * 1000.0
        return r.status_code, dt

    # 1 ısınma isteği
    one(0)

    t_all0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, range(n_requests)))
    wall_s = max(1e-6, time.perf_counter() - t_all0)

    lat = np.array([d for _, d in results], dtype=float)
    ok_pct = 100.0 * sum(200 <= s < 300 for s, _ in results) / max(1, len(results))
    return {
        "uc_nokta": name,
        "istek": n_requests,
        "es_zamanli": workers,
        "basari_pct": round(ok_pct, 1),
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2),
        "rps": round(n_requests / wall_s, 1),
    }


def main():
    with tempfile.TemporaryDirectory() as tmp:
        yolapi._DB = YolEnerjiDB(Path(tmp) / "load_test.db")
        plan_payload = {
            "scenario": "istanbul-ankara", "vehicle": "togg_t10x_v2", "soc": 80,
            "departure_hour": 9.0, "month": 7, "mode": "balanced", "waiting_model": "ml_nn",
        }
        custom_payload = {
            "origin_city": "İzmir", "dest_city": "Antalya", "vehicle": "togg_t10x_v1",
            "soc": 85, "departure_hour": 10.0, "month": 7, "mode": "balanced",
        }
        rows = [
            _bench_endpoint("GET /health", "GET", "/health", None, 40, 4),
            _bench_endpoint("GET /api/config", "GET", "/api/config", None, 40, 4),
            _bench_endpoint("GET /api/cities (81 il)", "GET", "/api/cities", None, 40, 4),
            _bench_endpoint("POST /api/analyze-review (ABSA)", "POST", "/api/analyze-review", {"text": "Kahvesi harika ama tuvaletler kirli."}, 40, 4),
            _bench_endpoint("POST /api/assistant (Nöro-Sembolik NLU)", "POST", "/api/assistant", {"query": "İstanbul'dan Samsun'a Togg ile %80 şarjla git"}, 32, 4),
            _bench_endpoint("GET /api/waiting-profile (24s Conformal)", "GET", "/api/waiting-profile?scenario=istanbul-ankara", None, 24, 4),
            _bench_endpoint("POST /api/plan-custom (Dinamik 81-İl Rota)", "POST", "/api/plan-custom", custom_payload, 8, 2),
            _bench_endpoint("POST /api/plan (Tam Pareto + ABSA + XAI)", "POST", "/api/plan", plan_payload, 6, 2),
        ]
        yolapi._DB = None

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_load_test.csv", index=False)
    cols = list(df.columns)
    md = [
        "# Issue #35 — YolEnerji v4 API Yük ve Gecikme Testi (P50 / P95 / P99 & RPS)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, r in df.iterrows():
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (RESULTS_DIR / "v4_load_test.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n=== Issue #35: API Yük & Gecikme Kıyaslaması ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
