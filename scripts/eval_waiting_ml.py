"""Issue #5, #9 & #32 Deneyleri: Gerçek açık EV şarj oturum verisi (City of Boulder / ACN-Data)
üzerinde Rolling-Origin 5-katlı zaman sıralı bekleme kestirimi, PyTorch LSTM ve Split-Conformal aralıklar.

Kullanım:
    python scripts/eval_waiting_ml.py
    python scripts/eval_waiting_ml.py --acn data/acn/boulder_ev_sessions_6000.csv --folds 5

Çıktılar (`results/`):
  * v4_waiting_ml.csv / .md                  — 5-katlı Rolling-Origin CV (MAE ± std, RMSE, R2, P90, Conformal Kapsama, Wilcoxon p)
  * v4_waiting_feature_importance.csv / .md  — Permütasyon özellik önemi (MAE artışı, dk)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.stats_eval import format_p_value, wilcoxon_signed_rank  # noqa: E402
from yolenerji.waiting_ml import (  # noqa: E402
    GBDTWaitingModel,
    HourlyMeanWaiting,
    PyTorchLSTMWaiting,
    RidgeFourierWaiting,
    SequenceMLPWaiting,
    conformal_coverage,
    generate_acn_like_sessions,
    load_acn_sessions,
    permutation_importance,
    regression_metrics,
)

RESULTS_DIR = ROOT / "results"
DEFAULT_REAL_DATA = ROOT / "data" / "acn" / "boulder_ev_sessions_6000.csv"


def _model_factories(include_lstm: bool = True):
    factories = [
        ("Saatlik Ortalama (Baz Çizgi)", lambda: HourlyMeanWaiting()),
        ("Fourier Ridge Regresyon", lambda: RidgeFourierWaiting(alpha=1.0)),
        ("Gradient Boosting (GBDT)", lambda: GBDTWaitingModel(n_estimators=50, learning_rate=0.10, max_depth=3)),
        ("Zaman Serisi Sinir Ağı (Lag-MLP)", lambda: SequenceMLPWaiting(hidden1=32, hidden2=16, epochs=75, lr=0.015, seed=42)),
    ]
    if include_lstm:
        try:
            _ = PyTorchLSTMWaiting()
            factories.append(("PyTorch LSTM (4-Saat Pencere)", lambda: PyTorchLSTMWaiting(hidden_size=32, epochs=28, lr=0.008)))
        except ImportError:
            pass
    return factories


def run_benchmark(acn_path: str | None = None, n_folds: int = 5, include_lstm: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved = Path(acn_path) if acn_path else (DEFAULT_REAL_DATA if DEFAULT_REAL_DATA.exists() else None)
    if resolved is not None and resolved.exists():
        df = load_acn_sessions(resolved)
        source = resolved.name
    else:
        df = generate_acn_like_sessions(n_samples=2000, seed=42)
        source = "calibrated_acn_like_2000"

    n = len(df)
    # 5-katlı genişleyen zaman penceresi (Rolling-Origin Temporal CV: gelecekten sıfır sızıntı)
    # İlk %40 başlangıç eğitimi; kalan %60, n_folds eşit ardışık test dilimine bölünür.
    init_end = int(n * 0.40)
    step = max(1, (n - init_end) // n_folds)
    splits = []
    for k in range(n_folds):
        tr_end = init_end + k * step
        te_end = n if k == n_folds - 1 else min(n, tr_end + step)
        if te_end > tr_end + 10:
            splits.append((tr_end, te_end))

    factories = _model_factories(include_lstm=include_lstm)
    base_abs_err_all: np.ndarray | None = None
    rows = []
    best_model = None
    best_test_df = None
    best_mae = float("inf")

    for label, make_fn in factories:
        fold_maes, fold_rmses, fold_r2s, fold_p90s, fold_covs, fold_widths = [], [], [], [], [], []
        abs_errs_concat = []
        fit_ms_total, pred_ms_total = 0.0, 0.0
        last_model = None
        last_te = None

        for tr_end, te_end in splits:
            tr_full = df.iloc[:tr_end].reset_index(drop=True)
            te_df = df.iloc[tr_end:te_end].reset_index(drop=True)
            # Split-Conformal kalibrasyonu: eğitim bloğunun son %15 zaman dilimi
            cal_cut = max(50, int(len(tr_full) * 0.85))
            tr_fit = tr_full.iloc[:cal_cut].reset_index(drop=True)
            tr_cal = tr_full.iloc[cal_cut:].reset_index(drop=True)
            y_test = te_df["wait_min"].to_numpy(dtype=float)

            model = make_fn()
            t0 = time.perf_counter()
            model.fit(tr_fit)
            model.calibrate_conformal(tr_cal, alpha=0.20)
            fit_ms_total += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            q10, preds, q90 = model.predict_quantiles(te_df)
            pred_ms_total += (time.perf_counter() - t1) * 1000.0

            m = regression_metrics(y_test, preds)
            cov = conformal_coverage(y_test, q10, q90)
            fold_maes.append(m["mae_min"])
            fold_rmses.append(m["rmse_min"])
            fold_r2s.append(m["r2"])
            fold_p90s.append(m["p90_err_min"])
            fold_covs.append(cov["coverage_pct"])
            fold_widths.append(cov["avg_width_min"])
            abs_errs_concat.append(np.abs(y_test - preds))
            last_model, last_te = model, te_df

        all_err = np.concatenate(abs_errs_concat)
        if base_abs_err_all is None:
            base_abs_err_all = all_err
            p_str = "—"
        else:
            wx = wilcoxon_signed_rank(base_abs_err_all, all_err)
            p_str = format_p_value(wx["p_value"])

        mean_mae = float(np.mean(fold_maes))
        if mean_mae < best_mae and last_model is not None:
            best_mae = mean_mae
            best_model = last_model
            best_test_df = last_te

        rows.append({
            "model": label,
            "veri_kaynagi": source,
            "katman": len(splits),
            "test_n_toplam": int(len(all_err)),
            "mae_ort_dk": round(mean_mae, 3),
            "mae_std_dk": round(float(np.std(fold_maes)), 3),
            "rmse_ort_dk": round(float(np.mean(fold_rmses)), 3),
            "r2_ort": round(float(np.mean(fold_r2s)), 4),
            "p90_err_dk": round(float(np.mean(fold_p90s)), 3),
            "p10_p90_kapsama_pct": round(float(np.mean(fold_covs)), 1),
            "aralik_genisligi_dk": round(float(np.mean(fold_widths)), 2),
            "wilcoxon_p_vs_baz": p_str,
            "egitim_ms_kat": round(fit_ms_total / len(splits), 1),
            "tahmin_ms_kat": round(pred_ms_total / len(splits), 2),
        })

    fi_rows = permutation_importance(best_model, best_test_df, n_repeats=5, seed=42) if best_model is not None else []
    fi_df = pd.DataFrame(fi_rows)
    if not fi_df.empty:
        fi_df.insert(0, "model", best_model.name)
    return pd.DataFrame(rows), fi_df


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Issue #9 & #32: Gerçek EV verisinde ML/LSTM bekleme kestirimi.")
    parser.add_argument("--acn", default=None, help="Opsiyonel EV oturum JSON/CSV dosyası")
    parser.add_argument("--folds", type=int, default=5, help="Rolling-Origin zaman sıralı katman sayısı")
    parser.add_argument("--no-lstm", action="store_true", help="PyTorch LSTM kıyaslamasını atla")
    args = parser.parse_args()

    df, fi_df = run_benchmark(args.acn, n_folds=args.folds, include_lstm=not args.no_lstm)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_waiting_ml.csv", index=False)
    (RESULTS_DIR / "v4_waiting_ml.md").write_text(
        "# Issue #32 — Gerçek Açık EV Oturum Verisinde Bekleme Kestirimi (5-Katlı Rolling-Origin Temporal CV)\n\n"
        + _to_markdown(df),
        encoding="utf-8",
        newline="\n",
    )
    if not fi_df.empty:
        fi_df.to_csv(RESULTS_DIR / "v4_waiting_feature_importance.csv", index=False)
        (RESULTS_DIR / "v4_waiting_feature_importance.md").write_text(
            "# Issue #32 — Bekleme Kestirimi Permütasyon Özellik Önemi\n\n" + _to_markdown(fi_df),
            encoding="utf-8",
            newline="\n",
        )
    print("\n=== Issue #32: Gerçek EV Oturumları 5-Katlı Rolling-Origin CV ===")
    print(df.to_string(index=False))
    if not fi_df.empty:
        print("\n=== Permütasyon Özellik Önemi ===")
        print(fi_df.to_string(index=False))


if __name__ == "__main__":
    main()
