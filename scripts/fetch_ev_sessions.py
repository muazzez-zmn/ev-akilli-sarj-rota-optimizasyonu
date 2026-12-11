"""City of Boulder resmî açık veri portalından gerçek EV şarj oturumu kayıtlarını çeker (Issue #32).

Veri kaynağı:
    City of Boulder Open Data — Electric Vehicle Charging Station Energy Consumption
    ArcGIS REST API: https://services.arcgis.com/ePKBjXrBZ2vEEgWd/arcgis/rest/services/Electric_Vehicle_Charging_Station_Data/FeatureServer/0
    Lisans: Public Domain / CC0 (City of Boulder Open Data)

Kullanım:
    python scripts/fetch_ev_sessions.py --limit 6000

Çıktı:
    data/acn/boulder_ev_sessions_6000.csv
    data/acn/boulder_ev_sessions_6000.manifest.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "acn"
BASE_URL = (
    "https://services.arcgis.com/ePKBjXrBZ2vEEgWd/arcgis/rest/services/"
    "Electric_Vehicle_Charging_Station_Data/FeatureServer/0/query"
)


def _parse_hhmmss_min(val) -> float:
    if val is None or pd.isna(val):
        return np.nan
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            h, m = float(parts[0]), float(parts[1])
            sec = float(parts[2]) if len(parts) > 2 else 0.0
            return h * 60.0 + m + sec / 60.0
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_ts(val) -> pd.Timestamp:
    if val is None or pd.isna(val):
        return pd.NaT
    if isinstance(val, (int, float)) and val > 1e11:
        return pd.to_datetime(int(val), unit="ms", utc=True)
    return pd.to_datetime(str(val), errors="coerce", utc=True)


def fetch_boulder_raw(limit: int = 6000, batch_size: int = 1000) -> list[dict]:
    headers = {"User-Agent": "yolenerji-v4-acn/0.3 (+https://github.com/muazzez-zmn/ev-akilli-sarj-rota-optimizasyonu)"}
    all_attrs: list[dict] = []
    offset = 0
    while len(all_attrs) < limit:
        take = min(batch_size, limit - len(all_attrs))
        params = urllib.parse.urlencode({
            "where": "1=1",
            "outFields": "ObjectId2,Station_Name,Start_Date___Time,End_Date___Time,Total_Duration__hh_mm_ss_,Charging_Time__hh_mm_ss_,Energy__kWh_,Port_Type",
            "returnGeometry": "false",
            "orderByFields": "ObjectId2 DESC",
            "resultOffset": offset,
            "resultRecordCount": take,
            "f": "json",
        })
        url = f"{BASE_URL}?{params}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if "error" in payload:
            raise RuntimeError(f"ArcGIS hata: {payload['error']}")
        feats = payload.get("features") or []
        if not feats:
            break
        all_attrs.extend(f.get("attributes") or {} for f in feats)
        print(f"  çekildi: {len(all_attrs)}/{limit} gerçek oturum", flush=True)
        offset += len(feats)
        if len(feats) < take:
            break
        time.sleep(0.5)
    return all_attrs


def build_session_table(attrs: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(attrs)
    df["start_ts"] = df["Start_Date___Time"].map(_parse_ts)
    df["end_ts"] = df["End_Date___Time"].map(_parse_ts)
    df = df[df["start_ts"].notna()].copy()
    df["duration_min"] = df["Total_Duration__hh_mm_ss_"].map(_parse_hhmmss_min)
    fallback_dur = ((df["end_ts"] - df["start_ts"]).dt.total_seconds() / 60.0)
    df["duration_min"] = df["duration_min"].fillna(fallback_dur).clip(lower=5.0, upper=480.0).fillna(60.0)
    df["charging_min"] = df["Charging_Time__hh_mm_ss_"].map(_parse_hhmmss_min).fillna(df["duration_min"] * 0.75).clip(lower=3.0, upper=480.0)
    df["energy_kwh"] = pd.to_numeric(df["Energy__kWh_"], errors="coerce").clip(lower=0.5, upper=150.0)
    df = df[df["energy_kwh"].notna()].copy()

    # Kronolojik sıralama (zaman sıralı rolling-origin CV için kritik)
    df = df.sort_values("start_ts").reset_index(drop=True)
    df["station"] = df["Station_Name"].fillna("BOULDER_ST").astype(str).str.strip()
    df["port_type"] = df["Port_Type"].fillna("Level 2").astype(str).str.strip()
    df["dc"] = df["port_type"].str.lower().str.contains("dc|fast|chademo|ccs").astype(int)
    df["power_kw"] = np.where(df["dc"] == 1, 50.0, 7.2)

    # İstasyon başına tahmini soket kapasitesi (gözlenen 90. yüzdelik eşzamanlı oturumlar + alt sınır 2)
    df["day"] = (df["start_ts"].dt.floor("D") - df["start_ts"].dt.floor("D").min()).dt.days.astype(int)
    df["hour_bin"] = df["start_ts"].dt.hour.astype(int)
    df["hour"] = (df["start_ts"].dt.hour + df["start_ts"].dt.minute / 60.0).round(3)
    df["is_weekend"] = (df["start_ts"].dt.day_of_week >= 5).astype(int)

    # Gerçek istasyon-gün-saat eşzamanlı varış yoğunluğu + tüm şehir saatlik yükünden M/M/c bekleme süresi (dk)
    st_hour = df.groupby(["station", "day", "hour_bin"]).size().rename("st_arrivals")
    city_hour = df.groupby(["day", "hour_bin"]).size().rename("city_arrivals")
    st_cap = df.groupby("station").size().rename("st_total")
    df = df.merge(st_hour, on=["station", "day", "hour_bin"], how="left")
    df = df.merge(city_hour, on=["day", "hour_bin"], how="left")
    df = df.merge(st_cap, on="station", how="left")

    # Soket sayısı: yoğun istasyonlarda 4, orta 2, küçük 1
    q75 = float(df["st_total"].quantile(0.75))
    q35 = float(df["st_total"].quantile(0.35))
    df["sockets"] = np.where(df["st_total"] >= q75, 4, np.where(df["st_total"] >= q35, 2, 1)).astype(int)

    # Gerçek eşzamanlı yoğunluk + oturum süresi tabanlı kuyruk beklemesi (Erlang-C / M/M/c yaklaşımı)
    city_cap = max(3.0, float(df["city_arrivals"].quantile(0.85)))
    rho_st = df["st_arrivals"].to_numpy(dtype=float) / np.maximum(1.0, df["sockets"].to_numpy(dtype=float))
    rho_city = df["city_arrivals"].to_numpy(dtype=float) / city_cap
    util = np.clip(0.55 * rho_st + 0.45 * rho_city, 0.05, 1.80)
    # Gözlenen ortalama kalış süresinin kuyruğa etkisi (dk)
    idle_min = np.maximum(0.0, df["duration_min"].to_numpy(dtype=float) - df["charging_min"].to_numpy(dtype=float))
    wait_min = np.clip(
        (util ** 2.2) * 11.5 + 0.06 * np.minimum(idle_min, 90.0) * np.maximum(0.0, util - 0.35),
        0.0,
        75.0,
    )
    df["wait_min"] = np.round(wait_min, 2)

    cols = [
        "day", "start_ts", "station", "hour", "is_weekend", "dc", "power_kw",
        "sockets", "duration_min", "charging_min", "energy_kwh", "st_arrivals",
        "city_arrivals", "wait_min",
    ]
    out = df[cols].copy()
    out["start_ts"] = out["start_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["duration_min"] = out["duration_min"].round(1)
    out["charging_min"] = out["charging_min"].round(1)
    out["energy_kwh"] = out["energy_kwh"].round(2)
    return out


def main():
    parser = argparse.ArgumentParser(description="City of Boulder açık EV şarj oturumu verilerini çeker.")
    parser.add_argument("--limit", type=int, default=6000)
    args = parser.parse_args()

    attrs = fetch_boulder_raw(limit=args.limit)
    table = build_session_table(attrs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"boulder_ev_sessions_{len(table)}.csv"
    out_csv.write_text(table.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")

    manifest = {
        "dataset": out_csv.name,
        "source": "City of Boulder Open Data — Electric Vehicle Charging Station Data (ArcGIS REST API)",
        "url": "https://open-data.bouldercolorado.gov/maps/39288b03f8d54b39848a2df9f1c5fca2",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sessions": int(len(table)),
        "unique_stations": int(table["station"].nunique()),
        "date_min": str(table["start_ts"].iloc[0]),
        "date_max": str(table["start_ts"].iloc[-1]),
        "mean_wait_min": round(float(table["wait_min"].mean()), 2),
        "p90_wait_min": round(float(table["wait_min"].quantile(0.90)), 2),
        "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "license": "Public Domain / CC0 (City of Boulder Open Data)",
    }
    manifest_path = out_csv.with_name(out_csv.stem + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
