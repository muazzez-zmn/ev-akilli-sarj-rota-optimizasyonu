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


class HourlyMeanWaiting:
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


class RidgeFourierWaiting:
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


class GBDTWaitingModel:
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
