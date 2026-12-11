"""Issue #5 & #9 Deneyleri: Makine öğrenmesi tabanlı şarj istasyonu bekleme kestirimi kıyaslaması.

Kullanım:
    python scripts/eval_waiting_ml.py
    python scripts/eval_waiting_ml.py --acn data/acn/caltech_sessions.json

Çıktılar (`results/`):
  * v4_waiting_ml.csv / .md — Zaman sıralı eğitim/test ayrımında 3 bekleme modelinin MAE, RMSE, R2, P90 kıyaslaması
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.waiting_ml import (  # noqa: E402
    GBDTWaitingModel,
    HourlyMeanWaiting,
    RidgeFourierWaiting,
    SequenceMLPWaiting,
    generate_acn_like_sessions,
    load_acn_sessions,
    regression_metrics,
)

RESULTS_DIR = ROOT / "results"


def run_benchmark(acn_path: str | None = None) -> pd.DataFrame:
    if acn_path:
        df = load_acn_sessions(acn_path)
        source = Path(acn_path).name
    else:
        df = generate_acn_like_sessions(n_samples=2000, seed=42)
        source = "calibrated_acn_like_2000"

    # Zaman sıralı %80 eğitim / %20 test (gelecekten veri sızıntısı yok)
    split = int(len(df) * 0.80)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)
    y_test = test_df["wait_min"].to_numpy()

    models = [
        HourlyMeanWaiting(),
        RidgeFourierWaiting(alpha=1.0),
        SequenceMLPWaiting(hidden1=32, hidden2=16, epochs=85, lr=0.015, seed=42),
        GBDTWaitingModel(n_estimators=50, learning_rate=0.10, max_depth=3),
    ]
    rows = []
    for model in models:
        t0 = time.perf_counter()
        model.fit(train_df)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        preds = model.predict(test_df)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        m = regression_metrics(y_test, preds)
        rows.append({
            "model": model.name,
            "veri_kaynagi": source,
            "egitim_n": len(train_df),
            "test_n": len(test_df),
            **m,
            "egitim_ms": round(fit_ms, 1),
            "tahmin_ms": round(pred_ms, 2),
        })
    return pd.DataFrame(rows)


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Issue #9: ML bekleme süresi kestirimi kıyaslaması.")
    parser.add_argument("--acn", default=None, help="Opsiyonel gerçek Caltech ACN-Data JSON/CSV dosyası")
    args = parser.parse_args()

    df = run_benchmark(args.acn)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_waiting_ml.csv", index=False)
    (RESULTS_DIR / "v4_waiting_ml.md").write_text(
        "# Issue #9 — Şarj İstasyonu Bekleme Süresi Kestirimi (Zaman Sıralı Kıyaslama)\n\n" + _to_markdown(df),
        encoding="utf-8",
    )
    print("\n=== Issue #9: ML Bekleme Kestirimi ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
