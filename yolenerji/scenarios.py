"""Senaryo tanımları ve gerçek ağın yüklenmesi (issue #3, #4, #10).

Şehir koordinatları şehir merkezleridir (yaklaşık). Senaryolar örnek planlamadır,
canlı navigasyon güvencesi değildir.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .network import Network, Station

CITIES = {
    "İstanbul": (41.0082, 28.9784),
    "Ankara": (39.9208, 32.8541),
    "İzmir": (38.4237, 27.1428),
    "Antalya": (36.8969, 30.7133),
    "Bursa": (40.1885, 29.0610),
}

SCENARIOS = {
    "istanbul-ankara": ("İstanbul", "Ankara"),
    "istanbul-izmir": ("İstanbul", "İzmir"),
    "ankara-antalya": ("Ankara", "Antalya"),
    "bursa-ankara": ("Bursa", "Ankara"),
}


DEFAULT_TARIFFS_PATH = Path(__file__).resolve().parents[1] / "data" / "tariffs.csv"


def load_tariffs(path=None, on_date=None):
    """Sürümlü tarife tablosu (#4). on_date verilirse yalnız o tarihte geçerli satırlar."""
    p = DEFAULT_TARIFFS_PATH if path is None else Path(path)
    if not p.exists() and not p.is_absolute():
        alt = Path(__file__).resolve().parents[1] / p
        if alt.exists():
            p = alt
    t = pd.read_csv(p, parse_dates=["valid_from", "valid_to"])
    if on_date is not None:
        d = pd.Timestamp(on_date)
        t = t[(t.valid_from <= d) & (t.valid_to.isna() | (t.valid_to >= d))]
    return t


def price_for(row, tariffs):
    """İstasyon için TL/kWh. operator_key, operatör adında aranan '|' ile ayrılmış anahtar kelimelerdir;
    min_kw/max_kw varsa güç kademesine göre seçilir. Eşleşme yoksa açıkça işaretli varsayılan tarife."""
    kind = "DC" if row["dc"] else "AC"
    op = str(row.get("operator", "")).lower()
    power = row.get("power_kw")
    power = float(power) if power is not None and np.isfinite(power) else None

    def in_tier(r):
        lo = r.get("min_kw") if "min_kw" in r else None
        hi = r.get("max_kw") if "max_kw" in r else None
        if power is None:
            return lo is None or pd.isna(lo)  # güç bilinmiyorsa alt kademe
        return (lo is None or pd.isna(lo) or power >= lo) and (hi is None or pd.isna(hi) or power < hi)

    def matches(key):
        return isinstance(key, str) and key != "*" and any(k and k in op for k in key.lower().split("|"))

    cand = tariffs[(tariffs.kind == kind) & tariffs.operator_key.apply(matches)]
    cand = cand[cand.apply(in_tier, axis=1)] if len(cand) else cand
    if len(cand):
        return float(cand.price_try_per_kwh.iloc[0]), str(cand.operator.iloc[0])
    default = tariffs[(tariffs.kind == kind) & (tariffs.operator_key == "*")]
    if not len(default):
        raise ValueError(f"{kind} için varsayılan tarife yok")
    return float(default.price_try_per_kwh.iloc[0]), "varsayılan"


def load_network(path, tariffs=None):
    """build_network.py çıktısını Network nesnesine çevirir; fiyatlar tarife tablosundan."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    tariffs = tariffs if tariffs is not None else load_tariffs()
    stations = []
    for r in d["stations"]:
        price, matched = price_for(r, tariffs)
        power = r.get("power_kw")
        power_assumed = power is None or not np.isfinite(power)
        if power_assumed:
            power = 50.0 if r["dc"] else 22.0  # yalnız kaba planlama varsayımı; ölçülmüş istasyon gücü değildir
        name = r["name"] if isinstance(r.get("name"), str) and r["name"] else r["station_id"]
        source = f"{r.get('source') or 'bilinmiyor'}; tarife: {matched}"
        if power_assumed:
            source += f"; güç varsayımı: {power:g} kW"
        stations.append(Station(r["station_id"], name, r["lat"], r["lon"], str(r["operator"]), float(power),
                                bool(r["dc"]), frozenset(str(r["connectors"]).split("|")), price,
                                float(r["data_age_days"]) if r.get("data_age_days") is not None else float("nan"),
                                source=source))
    return Network(tuple(d["origin"]), tuple(d["dest"]), stations, np.array(d["km"]), np.array(d["minutes"]),
                   meta={**d["meta"], "scenario": d["scenario"], "origin_name": d["origin_name"],
                         "dest_name": d["dest_name"], "elev_m": d.get("elev_m")})
