"""ACN-Data oturum yükleyici ve makine öğrenmesi tabanlı bekleme/doluluk kestirimi (issue #5, #9).

`waiting.py` ile birebir aynı arayüzü (`minutes(station, hour) -> float`) uygular; böylece
`search`, `simulate` ve `plan_trip` içinde doğrudan kullanılabilir.

Üç model desteklenir ve zaman sıralı (veri sızıntısız) eğitim/test ayrımıyla kıyaslanır:
  1. `HourlyMeanWaiting`:   Saatlik ortalama tablosu (baz çizgi).
  2. `RidgeFourierWaiting`: Fourier döngüsel saat öznitelikleri + istasyon özellikleriyle L2 Ridge.
  3. `GBDTWaitingModel`:    Derinlik-k karar ağaçlarıyla Gradient Boosting (saf NumPy; ek paket
                            gerektirmez, `xgboost` kuruluysa opsiyonel olarak o da kullanılabilir).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def load_acn_sessions(path: str | Path) -> pd.DataFrame:
    """Caltech ACN-Data JSON/CSV oturum kayıtlarını saatlik bekleme eğitim tablosuna çevirir.

    ACN JSON şemasında `_items` altında `connectionTime`, `disconnectTime`, `doneChargingTime`,
    `kWhDelivered`, `stationID` alanları bulunur. Saatlik eşzamanlı doluluktan bekleme süresi
    etiketi (dk) türetilir.
    """
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw.get("_items", raw) if isinstance(raw, dict) else raw
        df = pd.DataFrame(items)
    else:
        df = pd.read_csv(p)

    if {"hour", "wait_min"} <= set(df.columns):
        out = df.copy()
        out["is_weekend"] = out.get("is_weekend", 0).astype(int)
        out["dc"] = out.get("dc", 1).astype(int)
        out["power_kw"] = out.get("power_kw", 120.0).astype(float)
        out["sockets"] = out.get("sockets", 2).astype(int)
        return out[["hour", "is_weekend", "dc", "power_kw", "sockets", "wait_min"]].dropna().reset_index(drop=True)

    if "connectionTime" not in df.columns:
        raise ValueError("ACN-Data dosyasında 'connectionTime' veya ('hour', 'wait_min') sütunları olmalı")

    conn = pd.to_datetime(df["connectionTime"], errors="coerce", utc=True)
    disc = pd.to_datetime(df.get("disconnectTime", df["connectionTime"]), errors="coerce", utc=True)
    dur_min = ((disc - conn).dt.total_seconds() / 60.0).clip(lower=10.0, upper=360.0).fillna(45.0)
    valid = conn.notna()
    conn, dur_min = conn[valid], dur_min[valid]

    # Saatlik eşzamanlı oturum yoğunluğundan M/M/c yaklaşımıyla bekleme etiketi (dk)
    frame = pd.DataFrame({
        "day": conn.dt.floor("D"),
        "hour": conn.dt.hour + conn.dt.minute / 60.0,
        "hour_bin": conn.dt.hour,
        "is_weekend": (conn.dt.day_of_week >= 5).astype(int),
        "dur_min": dur_min.to_numpy(),
    })
    counts = frame.groupby(["day", "hour_bin"]).size().rename("arrivals")
    frame = frame.merge(counts, on=["day", "hour_bin"], how="left")
    cap = max(2.0, float(frame["arrivals"].quantile(0.80)))
    util = np.clip(frame["arrivals"].to_numpy() / cap, 0.05, 1.45)
    # Yoğunluk > 0.65 iken kuyruk beklemesi doğrusal olmayan biçimde artar
    wait = np.maximum(0.0, (util ** 2.4) * 14.0 + 0.08 * frame["dur_min"].to_numpy() * np.maximum(0.0, util - 0.5))
    return pd.DataFrame({
        "hour": frame["hour"].to_numpy(),
        "is_weekend": frame["is_weekend"].to_numpy(),
        "dc": np.ones(len(frame), dtype=int),
        "power_kw": np.full(len(frame), 120.0),
        "sockets": np.full(len(frame), max(2, int(round(cap / 2))), dtype=int),
        "wait_min": np.round(wait, 2),
    })


def generate_acn_like_sessions(n_samples: int = 1800, seed: int = 42) -> pd.DataFrame:
    """ACN-Data istatistiklerine kalibre edilmiş zaman sıralı EV istasyon bekleme veri seti.

    Hafta içi sabah/akşam iki tepe, hafta sonu öğle tepesi, yüksek güçlü DC istasyon talebi ve
    düşük soket sayısında kuyruk patlaması gibi doğrusal olmayan etkileşimler içerir.
    """
    rng = np.random.default_rng(seed)
    day_idx = np.sort(rng.integers(0, 60, size=n_samples))
    is_weekend = ((day_idx % 7) >= 5).astype(int)
    hour = rng.uniform(0.0, 24.0, size=n_samples)
    dc = (rng.random(n_samples) < 0.72).astype(int)
    power_kw = np.where(dc == 1, rng.choice([50.0, 120.0, 180.0, 250.0], size=n_samples, p=[0.25, 0.30, 0.25, 0.20]), 22.0)
    sockets = np.where(dc == 1, rng.choice([1, 2, 4, 8], size=n_samples, p=[0.20, 0.40, 0.25, 0.15]), rng.choice([1, 2, 4], size=n_samples))

    # Hafta içi 08:30 & 18:15 çift tepe; hafta sonu 13:30 geniş tepe
    wd_peak = 0.85 * np.exp(-0.5 * ((hour - 8.5) / 1.9) ** 2) + 1.05 * np.exp(-0.5 * ((hour - 18.25) / 2.2) ** 2) + 0.35 * np.exp(-0.5 * ((hour - 13.0) / 2.5) ** 2)
    we_peak = 1.10 * np.exp(-0.5 * ((hour - 13.5) / 3.4) ** 2) + 0.45 * np.exp(-0.5 * ((hour - 19.0) / 2.2) ** 2)
    demand = np.where(is_weekend == 1, we_peak, wd_peak)

    # Doğrusal olmayan etkileşim: yüksek güçlü DC + az soket + yoğun saat -> belirgin kuyruk
    power_pull = np.where(dc == 1, 0.85 + 0.45 * (power_kw / 250.0), 0.45)
    socket_relief = 1.0 / np.sqrt(np.maximum(sockets, 1.0))
    congestion = demand * power_pull * (0.75 + 0.85 * socket_relief)
    mean_wait = 1.2 + 20.0 * (congestion ** 1.45)
    noise = rng.normal(0.0, 1.8 + 0.12 * mean_wait)
    wait_min = np.clip(mean_wait + noise, 0.0, 75.0)

    return pd.DataFrame({
        "day": day_idx,
        "hour": np.round(hour, 3),
        "is_weekend": is_weekend,
        "dc": dc,
        "power_kw": power_kw,
        "sockets": sockets,
        "wait_min": np.round(wait_min, 2),
    })


def extract_features(df_or_arrays) -> np.ndarray:
    """Saatlik döngüsel Fourier öznitelikleri + istasyon özellikleri matrisi (N × 11)."""
    if isinstance(df_or_arrays, pd.DataFrame):
        h = df_or_arrays["hour"].to_numpy(dtype=float)
        we = df_or_arrays["is_weekend"].to_numpy(dtype=float)
        dc = df_or_arrays["dc"].to_numpy(dtype=float)
        pw = df_or_arrays["power_kw"].to_numpy(dtype=float)
        sk = np.maximum(df_or_arrays["sockets"].to_numpy(dtype=float), 1.0)
    else:
        h, we, dc, pw, sk = (np.asarray(x, dtype=float) for x in df_or_arrays)
    ang = 2.0 * math.pi * (h % 24.0) / 24.0
    p_norm = pw / 250.0
    inv_sk = 1.0 / np.sqrt(sk)
    return np.column_stack([
        np.sin(ang),
        np.cos(ang),
        np.sin(2.0 * ang),
        np.cos(2.0 * ang),
        np.sin(3.0 * ang),
        np.cos(3.0 * ang),
        we,
        dc,
        p_norm,
        inv_sk,
        we * np.sin(ang),
        dc * p_norm * inv_sk,
    ])


def _station_row(station, hour: float, is_weekend: int = 0) -> np.ndarray:
    sockets = getattr(station, "sockets", None)
    if sockets is None or not np.isfinite(sockets):
        sockets = 2 if station.dc else 1
    return extract_features(([hour], [is_weekend], [1 if station.dc else 0], [station.power_kw], [max(1, sockets)]))


class _ConformalWaitingMixin:
    """Split-Conformal tahmin aralığı (P10/P50/P90) ve kalibre belirsizlik örneklemesi (Issue #32)."""

    _q_low: float = 0.0
    _q_high: float = 0.0
    _residuals: np.ndarray | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._residuals is not None and len(self._residuals) > 0

    def calibrate_conformal(self, cal_df: pd.DataFrame, alpha: float = 0.20):
        """Ayrılmış zaman-sıralı kalibrasyon kümesiyle [P10, P90] (varsayılan %80 kapsama) artık dağılımını öğrenir."""
        y_cal = cal_df["wait_min"].to_numpy(dtype=float)
        y_hat = self.predict(cal_df)
        resid = y_cal - y_hat
        self._residuals = resid
        self._q_low = float(np.quantile(resid, alpha / 2.0))
        self._q_high = float(np.quantile(resid, 1.0 - alpha / 2.0))
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dönüş: `(q10, q50, q90)` kırpılmış [0, 90] dk dizileri."""
        med = self.predict(df)
        if not self.is_calibrated:
            return np.clip(med * 0.7, 0.0, 90.0), med, np.clip(med * 1.35 + 2.0, 0.0, 90.0)
        q10 = np.clip(med + self._q_low, 0.0, 90.0)
        q90 = np.clip(med + self._q_high, 0.0, 90.0)
        return q10, med, q90

    def quantiles(self, station, hour: float) -> tuple[float, float, float]:
        """Tek bir istasyon ve saat için `(q10, q50, q90)` bekleme süresi tahmini (dk)."""
        med = float(self.minutes(station, hour))
        if not self.is_calibrated:
            return round(max(0.0, med * 0.7), 2), round(med, 2), round(min(90.0, med * 1.35 + 2.0), 2)
        return (
            round(float(np.clip(med + self._q_low, 0.0, 90.0)), 2),
            round(med, 2),
            round(float(np.clip(med + self._q_high, 0.0, 90.0)), 2),
        )

    def sample_minutes(self, station, hour: float, rng: np.random.Generator) -> float:
        """Monte Carlo simülasyonu için kalibre edilmiş artık dağılımından bekleme süresi örnekler."""
        med = float(self.minutes(station, hour))
        if not self.is_calibrated:
            return med
        r = float(self._residuals[int(rng.integers(0, len(self._residuals)))])
        return float(np.clip(med + r, 0.0, 90.0))


class HourlyMeanWaiting(_ConformalWaitingMixin):
    """Saatlik ortalama bekleme tablosu (baz çizgi)."""

    name = "Saatlik Ortalama (Baz Çizgi)"

    def __init__(self):
        self.hourly_ = np.zeros(24, dtype=float)
        self.global_mean_ = 0.0

    def fit(self, df: pd.DataFrame):
        bins = np.floor(df["hour"].to_numpy() % 24.0).astype(int)
        y = df["wait_min"].to_numpy(dtype=float)
        self.global_mean_ = float(np.mean(y))
        for h in range(24):
            m = bins == h
            self.hourly_[h] = float(np.mean(y[m])) if np.any(m) else self.global_mean_
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        bins = np.floor(df["hour"].to_numpy() % 24.0).astype(int)
        return self.hourly_[bins]

    def minutes(self, station, hour: float) -> float:
        h = hour % 24.0
        lo, frac = int(h), h - int(h)
        return float(max(0.0, self.hourly_[lo] * (1.0 - frac) + self.hourly_[(lo + 1) % 24] * frac))


class RidgeFourierWaiting(_ConformalWaitingMixin):
    """Fourier döngüsel saat + istasyon öznitelikli L2 Ridge regresyon modeli."""

    name = "Fourier Ridge Regresyon"

    def __init__(self, alpha: float = 1.0, is_weekend: int = 0):
        self.alpha = float(alpha)
        self.is_weekend = int(is_weekend)
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, df: pd.DataFrame):
        x = extract_features(df)
        y = df["wait_min"].to_numpy(dtype=float)
        x_aug = np.hstack([x, np.ones((len(x), 1))])
        reg = self.alpha * np.eye(x_aug.shape[1])
        reg[-1, -1] = 0.0  # kesim terimi düzenlileştirilmez
        coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
        self.w_, self.b_ = coef[:-1], float(coef[-1])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = extract_features(df)
        return np.clip(x @ self.w_ + self.b_, 0.0, 90.0)

    def minutes(self, station, hour: float) -> float:
        x = _station_row(station, hour, self.is_weekend)
        return float(np.clip((x @ self.w_)[0] + self.b_, 0.0, 90.0))


@dataclass
class _TreeNode:
    feature: int | None = None
    threshold: float = 0.0
    value: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class _RegTree:
    """Hafif, saf NumPy regresyon ağacı (GBDT taban öğrenicisi)."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 12, n_thresholds: int = 12):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_thresholds = n_thresholds
        self.root: _TreeNode | None = None

    def _build(self, x: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        val = float(np.mean(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or float(np.var(y)) < 1e-6:
            return _TreeNode(value=val)

        best_sse = float("inf")
        best_feat, best_thr = None, 0.0
        n_feat = x.shape[1]
        qs = np.linspace(0.1, 0.9, self.n_thresholds)
        for f in range(n_feat):
            col = x[:, f]
            thrs = np.unique(np.quantile(col, qs))
            for thr in thrs:
                left_m = col <= thr
                n_l = int(np.sum(left_m))
                n_r = len(y) - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                yl, yr = y[left_m], y[~left_m]
                sse = float(np.var(yl) * n_l + np.var(yr) * n_r)
                if sse < best_sse:
                    best_sse = sse
                    best_feat = f
                    best_thr = float(thr)

        if best_feat is None:
            return _TreeNode(value=val)
        mask = x[:, best_feat] <= best_thr
        return _TreeNode(
            feature=best_feat,
            threshold=best_thr,
            value=val,
            left=self._build(x[mask], y[mask], depth + 1),
            right=self._build(x[~mask], y[~mask], depth + 1),
        )

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.root = self._build(x, y, 0)
        return self

    def _pred_node(self, node: _TreeNode, x: np.ndarray) -> np.ndarray:
        if node.feature is None:
            return np.full(len(x), node.value, dtype=float)
        mask = x[:, node.feature] <= node.threshold
        out = np.empty(len(x), dtype=float)
        if np.any(mask):
            out[mask] = self._pred_node(node.left, x[mask])
        if np.any(~mask):
            out[~mask] = self._pred_node(node.right, x[~mask])
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._pred_node(self.root, x)


class GBDTWaitingModel(_ConformalWaitingMixin):
    """Gradient Boosted Decision Trees bekleme kestirim modeli (saf NumPy; `waiting.py` uyumlu)."""

    name = "Gradient Boosting (GBDT)"

    def __init__(self, n_estimators: int = 45, learning_rate: float = 0.10, max_depth: int = 3, is_weekend: int = 0):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.is_weekend = int(is_weekend)
        self.init_: float = 0.0
        self.trees_: list[_RegTree] = []
        self._cache: dict = {}

    def fit(self, df: pd.DataFrame):
        x = extract_features(df)
        y = df["wait_min"].to_numpy(dtype=float)
        self.init_ = float(np.mean(y))
        pred = np.full(len(y), self.init_, dtype=float)
        self.trees_ = []
        self._cache = {}
        for _ in range(self.n_estimators):
            resid = y - pred
            tree = _RegTree(max_depth=self.max_depth).fit(x, resid)
            pred += self.learning_rate * tree.predict(x)
            self.trees_.append(tree)
        return self

    def predict_matrix(self, x: np.ndarray) -> np.ndarray:
        pred = np.full(len(x), self.init_, dtype=float)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(x)
        return np.clip(pred, 0.0, 90.0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_matrix(extract_features(df))

    def minutes(self, station, hour: float) -> float:
        key = (station.id, round(hour % 24.0, 1), self.is_weekend)
        if key not in self._cache:
            x = _station_row(station, hour, self.is_weekend)
            self._cache[key] = float(self.predict_matrix(x)[0])
        return self._cache[key]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = np.abs(yt - yp)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    p90 = float(np.percentile(err, 90))
    return {"mae_min": round(mae, 3), "rmse_min": round(rmse, 3), "r2": round(r2, 4), "p90_err_min": round(p90, 3)}


def conformal_coverage(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> dict:
    """Tahmin aralığının deneysel kapsama oranını (empirical coverage) ve ortalama genişliğini hesaplar."""
    yt = np.asarray(y_true, dtype=float)
    ql = np.asarray(q_low, dtype=float)
    qh = np.asarray(q_high, dtype=float)
    cov = float(np.mean((yt >= ql - 1e-9) & (yt <= qh + 1e-9)))
    width = float(np.mean(np.maximum(0.0, qh - ql)))
    return {"coverage_pct": round(100.0 * cov, 1), "avg_width_min": round(width, 2)}


def permutation_importance(model, df: pd.DataFrame, n_repeats: int = 5, seed: int = 42) -> list[dict]:
    """Her girdi özniteliği karıştırıldığında test MAE artışını ölçer (model-agnostik özellik önemi)."""
    rng = np.random.default_rng(seed)
    y_true = df["wait_min"].to_numpy(dtype=float)
    base_mae = float(np.mean(np.abs(y_true - model.predict(df))))
    labels = {
        "hour": "Günün Saati (Fourier + Gecikme)",
        "is_weekend": "Hafta İçi / Hafta Sonu",
        "sockets": "İstasyon Soket Kapasitesi",
        "power_kw": "İstasyon Gücü (kW)",
        "dc": "DC / AC Türü",
    }
    rows = []
    for col, label in labels.items():
        if col not in df.columns:
            continue
        deltas = []
        for _ in range(n_repeats):
            perm_df = df.copy()
            perm_df[col] = rng.permutation(perm_df[col].to_numpy())
            mae_p = float(np.mean(np.abs(y_true - model.predict(perm_df))))
            deltas.append(mae_p - base_mae)
        rows.append({
            "feature": col,
            "label": label,
            "mae_increase_min": round(float(np.mean(deltas)), 4),
            "std_min": round(float(np.std(deltas)), 4),
        })
    rows.sort(key=lambda r: r["mae_increase_min"], reverse=True)
    return rows


class SequenceMLPWaiting(_ConformalWaitingMixin):
    """Kayan zaman pencereli (lag-3 saat) yapay sinir ağı bekleme kestiricisi (saf NumPy, Adam).

    Issue #9 kapsamındaki zaman serisi sinir ağı (LSTM/MLP) kolu:
      * 12 Fourier + istasyon özniteliğine ek olarak son 3 saatin (h-3, h-2, h-1) öğrenilen
        talep bağlamını birleştirir (toplam 15 giriş → 32 ReLU → 16 ReLU → 1 çıkış).
      * Ek ağır kütüphane gerektirmez; `waiting.minutes(station, hour)` arayüzüne tam uyumludur.
    """

    name = "Zaman Serisi Sinir Ağı (Lag-MLP)"

    def __init__(self, hidden1: int = 32, hidden2: int = 16, epochs: int = 85, lr: float = 0.015,
                 l2: float = 1e-3, batch_size: int = 64, seed: int = 42, is_weekend: int = 0):
        self.h1 = int(hidden1)
        self.h2 = int(hidden2)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.is_weekend = int(is_weekend)
        self._hourly = HourlyMeanWaiting()
        self._params: dict[str, np.ndarray] = {}
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._cache: dict = {}

    def _lag_features(self, hours: np.ndarray) -> np.ndarray:
        """Eğitim verisinden öğrenilen geçmiş 3 saatlik (h-3, h-2, h-1) gecikmeli talep penceresi."""
        lags = []
        for delta in (3.0, 2.0, 1.0):
            bins = np.floor((hours - delta) % 24.0).astype(int)
            lags.append(self._hourly.hourly_[bins] / 30.0)
        return np.column_stack(lags)

    def _build_x(self, df_or_arrays, hours: np.ndarray) -> np.ndarray:
        base = extract_features(df_or_arrays)
        return np.hstack([base, self._lag_features(hours)])

    def _forward(self, x: np.ndarray):
        p = self._params
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(0.0, z2)
        out = (a2 @ p["W3"] + p["b3"]).ravel()
        return z1, a1, z2, a2, out

    def fit(self, df: pd.DataFrame):
        self._hourly.fit(df)
        hours = df["hour"].to_numpy(dtype=float)
        x_raw = self._build_x(df, hours)
        self._mu = x_raw.mean(axis=0)
        self._sd = np.where(x_raw.std(axis=0) > 1e-6, x_raw.std(axis=0), 1.0)
        x = (x_raw - self._mu) / self._sd
        y = df["wait_min"].to_numpy(dtype=float)

        rng = np.random.default_rng(self.seed)
        d = x.shape[1]
        self._params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / d), size=(d, self.h1)),
            "b1": np.zeros(self.h1),
            "W2": rng.normal(0.0, math.sqrt(2.0 / self.h1), size=(self.h1, self.h2)),
            "b2": np.zeros(self.h2),
            "W3": rng.normal(0.0, math.sqrt(2.0 / self.h2), size=(self.h2, 1)),
            "b3": np.array([float(np.mean(y))]),
        }
        m_opt = {k: np.zeros_like(v) for k, v in self._params.items()}
        v_opt = {k: np.zeros_like(v) for k, v in self._params.items()}
        b1_adam, b2_adam, eps = 0.9, 0.999, 1e-8
        step = 0
        n = len(x)

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start: start + self.batch_size]
                xb, yb = x[idx], y[idx]
                nb = float(len(idx))
                z1, a1, z2, a2, pred = self._forward(xb)
                diff = (2.0 / nb) * (pred - yb)[:, None]

                grads = {}
                grads["W3"] = a2.T @ diff + 2.0 * self.l2 * self._params["W3"]
                grads["b3"] = diff.sum(axis=0)
                da2 = diff @ self._params["W3"].T
                dz2 = da2 * (z2 > 0.0)
                grads["W2"] = a1.T @ dz2 + 2.0 * self.l2 * self._params["W2"]
                grads["b2"] = dz2.sum(axis=0)
                da1 = dz2 @ self._params["W2"].T
                dz1 = da1 * (z1 > 0.0)
                grads["W1"] = xb.T @ dz1 + 2.0 * self.l2 * self._params["W1"]
                grads["b1"] = dz1.sum(axis=0)

                step += 1
                for k in self._params:
                    m_opt[k] = b1_adam * m_opt[k] + (1.0 - b1_adam) * grads[k]
                    v_opt[k] = b2_adam * v_opt[k] + (1.0 - b2_adam) * (grads[k] ** 2)
                    m_hat = m_opt[k] / (1.0 - b1_adam ** step)
                    v_hat = v_opt[k] / (1.0 - b2_adam ** step)
                    self._params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        self._cache = {}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        hours = df["hour"].to_numpy(dtype=float)
        x_raw = self._build_x(df, hours)
        x = (x_raw - self._mu) / self._sd
        _, _, _, _, out = self._forward(x)
        return np.clip(out, 0.0, 90.0)

    def minutes(self, station, hour: float) -> float:
        key = (station.id, round(hour % 24.0, 1), self.is_weekend)
        if key not in self._cache:
            sockets = getattr(station, "sockets", None)
            if sockets is None or not np.isfinite(sockets):
                sockets = 2 if station.dc else 1
            arr = ([hour], [self.is_weekend], [1 if station.dc else 0], [station.power_kw], [max(1, sockets)])
            x_raw = self._build_x(arr, np.array([hour], dtype=float))
            x = (x_raw - self._mu) / self._sd
            _, _, _, _, out = self._forward(x)
            self._cache[key] = float(np.clip(out[0], 0.0, 90.0))
        return self._cache[key]


class PyTorchLSTMWaiting(_ConformalWaitingMixin):
    """Gerçek PyTorch LSTM zaman serisi bekleme kestiricisi (4-saat kayan pencere + saatlik talep gecikmesi)."""

    name = "PyTorch LSTM (4-Saat Pencere)"

    def __init__(self, hidden_size: int = 32, epochs: int = 30, lr: float = 0.008, batch_size: int = 128, is_weekend: int = 0):
        try:
            import torch  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "PyTorchLSTMWaiting için 'torch' kurulu olmalıdır: pip install -r requirements-ai.txt"
            ) from exc
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.is_weekend = int(is_weekend)
        self._hourly = HourlyMeanWaiting()
        self._net = None
        self._mu = None
        self._sd = None

    def _make_seq(self, df_or_arrays) -> np.ndarray:
        if isinstance(df_or_arrays, pd.DataFrame):
            h = df_or_arrays["hour"].to_numpy(dtype=float)
            we = df_or_arrays["is_weekend"].to_numpy(dtype=float)
            dc = df_or_arrays["dc"].to_numpy(dtype=float)
            pw = df_or_arrays["power_kw"].to_numpy(dtype=float)
            sk = np.maximum(df_or_arrays["sockets"].to_numpy(dtype=float), 1.0)
        else:
            h, we, dc, pw, sk = (np.asarray(x, dtype=float) for x in df_or_arrays)
        steps = []
        for delta in (3.0, 2.0, 1.0, 0.0):
            base = extract_features((h - delta, we, dc, pw, sk))
            bins = np.floor((h - delta) % 24.0).astype(int)
            lag_val = (self._hourly.hourly_[bins] / 30.0)[:, None]
            steps.append(np.hstack([base, lag_val]))
        return np.stack(steps, axis=1)  # (N, 4, 13)

    def fit(self, df: pd.DataFrame):
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        torch.manual_seed(42)
        self._hourly.fit(df)
        seq = self._make_seq(df)
        self._mu = seq.mean(axis=(0, 1), keepdims=True)
        self._sd = np.where(seq.std(axis=(0, 1), keepdims=True) > 1e-6, seq.std(axis=(0, 1), keepdims=True), 1.0)
        x = torch.tensor((seq - self._mu) / self._sd, dtype=torch.float32)
        y = torch.tensor(df["wait_min"].to_numpy(dtype=np.float32)[:, None])

        class _Model(nn.Module):
            def __init__(self, in_dim, hid):
                super().__init__()
                self.lstm = nn.LSTM(in_dim, hid, batch_first=True)
                self.head = nn.Sequential(nn.ReLU(), nn.Linear(hid, 1))

            def forward(self, t):
                out, _ = self.lstm(t)
                return self.head(out[:, -1, :])

        self._net = _Model(seq.shape[2], self.hidden_size)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        n = len(x)
        self._net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start: start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self._net(x[idx]), y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), 2.0)
                opt.step()
        self._net.eval()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        import torch  # type: ignore

        seq = self._make_seq(df)
        x = torch.tensor((seq - self._mu) / self._sd, dtype=torch.float32)
        with torch.no_grad():
            out = self._net(x).numpy().ravel()
        return np.clip(out, 0.0, 90.0)

    def minutes(self, station, hour: float) -> float:
        import torch  # type: ignore

        sockets = getattr(station, "sockets", None) or (2 if station.dc else 1)
        seq = self._make_seq(([hour], [self.is_weekend], [1 if station.dc else 0], [station.power_kw], [max(1, sockets)]))
        x = torch.tensor((seq - self._mu) / self._sd, dtype=torch.float32)
        with torch.no_grad():
            val = float(self._net(x).item())
        return float(np.clip(val, 0.0, 90.0))

