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


def load_tariffs(path="data/tariffs.csv", on_date=None):
    """Sürümlü tarife tablosu (#4). on_date verilirse yalnız o tarihte geçerli satırlar."""
    t = pd.read_csv(path, parse_dates=["valid_from", "valid_to"])
    if on_date is not None:
        d = pd.Timestamp(on_date)
        t = t[(t.valid_from <= d) & (t.valid_to.isna() | (t.valid_to >= d))]
    return t


def price_for(row, tariffs):
    """İstasyon için TL/kWh. Operatör eşleşmezse açıkça işaretli varsayılan tarife."""
    kind = "DC" if row["dc"] else "AC"
    op = str(row.get("operator", "")).lower()
    hit = tariffs[(tariffs.kind == kind) & tariffs.operator_key.apply(lambda k: isinstance(k, str) and k != "*" and k in op)]
    if len(hit):
        return float(hit.price_try_per_kwh.iloc[0]), str(hit.operator.iloc[0])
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
        if power is None or not np.isfinite(power):
            power = 50.0 if r["dc"] else 22.0  # eksik güç: sınıf varsayılanı (kalite raporunda sayılır)
        stations.append(Station(r["station_id"], r["name"], r["lat"], r["lon"], r["operator"], float(power),
                                bool(r["dc"]), frozenset(str(r["connectors"]).split("|")), price,
                                float(r["data_age_days"]) if r.get("data_age_days") is not None else float("nan"),
                                source=f"OCM; tarife: {matched}"))
    return Network(tuple(d["origin"]), tuple(d["dest"]), stations, np.array(d["km"]), np.array(d["minutes"]),
                   meta={**d["meta"], "scenario": d["scenario"], "origin_name": d["origin_name"],
                         "dest_name": d["dest_name"]})
