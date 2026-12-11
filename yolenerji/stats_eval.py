"""Deneysel değerlendirme için istatistiksel anlamlılık testleri ve güven aralıkları (Issue #31 & #36).

Harici paket (scipy vb.) gerektirmeden saf Python/NumPy ile çalışır:
  * `mcnemar_test`: Eşleştirilmiş sınıflandırıcı kıyaslaması (süreklilik düzeltmeli ki-kare + p-değeri)
  * `wilcoxon_signed_rank`: Eşleştirilmiş sürekli metrik kıyaslaması (normal yaklaşım + p-değeri)
  * `bootstrap_ci`: Çoklu yeniden örnekleme ile %95 güven aralığı
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def _erfc_p_chi2_df1(chi2_val: float) -> float:
    """1 serbestlik dereceli ki-kare kuyruk olasılığı: P(chi2_1 >= x) = erfc(sqrt(x/2))."""
    if chi2_val <= 0.0:
        return 1.0
    return float(math.erfc(math.sqrt(chi2_val / 2.0)))


def mcnemar_test(y_true: Sequence, pred_a: Sequence, pred_b: Sequence) -> dict:
    """İki modelin aynı veri kümesindeki tahminlerini eşleştirilmiş McNemar testiyle kıyaslar.

    Dönüş:
      n01: A yanlış, B doğru (B'nin kazandığı örnekler)
      n10: A doğru, B yanlış (A'nın kazandığı örnekler)
      chi2: Edwards süreklilik düzeltmeli ki-kare istatistiği
      p_value: İki yönlü p-değeri (n01+n10 < 25 ise tam binom testi uygulanır)
      significant_005: p < 0.05
    """
    n01 = 0
    n10 = 0
    for yt, pa, pb in zip(y_true, pred_a, pred_b):
        ca = (pa == yt)
        cb = (pb == yt)
        if (not ca) and cb:
            n01 += 1
        elif ca and (not cb):
            n10 += 1

    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "chi2": 0.0, "p_value": 1.0, "significant_005": False}

    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / n_disc if abs(n01 - n10) >= 1 else 0.0
    if n_disc < 25:
        # Tam iki yönlü binom p-değeri
        k = min(n01, n10)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    else:
        p_val = _erfc_p_chi2_df1(chi2)

    return {
        "n01": n01,
        "n10": n10,
        "chi2": round(float(chi2), 4),
        "p_value": float(p_val),
        "significant_005": bool(p_val < 0.05),
    }


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> dict:
    """İki eşleştirilmiş seri (a vs b) için Wilcoxon işaretli-sıra testi (iki yönlü)."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "stat": 0.0, "z": 0.0, "p_value": 1.0, "significant_005": False}

    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1

    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(w_stat - mean_w) - 0.5) / max(sd_w, 1e-9)
    z = max(0.0, z)
    p_val = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_nonzero": int(n),
        "stat": round(w_stat, 3),
        "z": round(z, 4),
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
    }


def bootstrap_ci(
    y_true: Sequence,
    y_pred: Sequence,
    metric_fn: Callable[[Sequence, Sequence], float],
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Tahmin çiftleri üzerinde parametrik olmayan Bootstrap %95 güven aralığı döndürür."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    yt = list(y_true)
    yp = list(y_pred)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn([yt[i] for i in idx], [yp[i] for i in idx])
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return round(lo, 4), round(hi, 4)


def format_p_value(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"
