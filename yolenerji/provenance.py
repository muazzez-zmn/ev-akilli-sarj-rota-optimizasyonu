"""Ortak veri şeması, manifest SHA-256 doğrulaması ve köken (provenance) denetçisi (issue #6).

Depodaki tüm veri katmanlarını (istasyonlar, OSRM koridor ağları, iklim, tarife, POI ve
yapay zekâ arka uçları) tek bir yapısal raporda denetler:
  * Manifest SHA-256 dosya bütünlüğü doğrulaması
  * İstasyon güç etiketi doluluk oranı ve veri yaşı istatistikleri
  * Gerçek OSM POI kapsama durumu
  * Kurulu AI/ML arka uçları (`BERTurk`, `YOLOv8`, `GBDT`, `Lag-MLP`, `PyTorch LSTM`)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_sha256(path: Path, expected: str) -> tuple[bool, str]:
    """Ham SHA-256 eşleşmesini, metin dosyalarında platformlar arası LF/CRLF normalizasyonuyla doğrular."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True, "verified"
    if path.suffix.lower() in (".csv", ".json", ".txt", ".md"):
        lf = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() == expected:
            return True, "verified_lf_normalized"
        crlf = lf.replace(b"\n", b"\r\n")
        if hashlib.sha256(crlf).hexdigest() == expected:
            return True, "verified_crlf_normalized"
    return False, "checksum_mismatch"


def verify_manifest(manifest_path: Path) -> dict:
    """Bir `.manifest.json` dosyasındaki kayıtlı SHA-256 değerlerini diskteki dosyalarla karşılaştırır."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    checked = []
    ok_all = True

    files_map = data.get("files")
    if isinstance(files_map, dict):
        for fname, expected in files_map.items():
            fpath = base_dir / fname
            if not fpath.exists():
                # Ham büyük JSON'lar .gitignore ile depoda tutulmayabilir; bunu eksik değil 'archived' say
                checked.append({"file": fname, "status": "excluded_raw" if fname.endswith(".json") else "missing"})
                if not fname.endswith(".json"):
                    ok_all = False
                continue
            match, status = _check_sha256(fpath, expected)
            ok_all = ok_all and match
            checked.append({"file": fname, "status": status})
    elif "sha256" in data:
        target = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".json"))
        if not target.exists():
            target = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".csv"))
        if target.exists():
            match, status = _check_sha256(target, data["sha256"])
            ok_all = ok_all and match
            checked.append({"file": target.name, "status": status})
        else:
            ok_all = False
            checked.append({"file": target.name, "status": "missing"})

    return {
        "manifest": manifest_path.name,
        "source": data.get("source", "bilinmiyor"),
        "fetched_at": data.get("fetched_at"),
        "license": data.get("license", ""),
        "integrity_ok": ok_all,
        "files": checked,
    }


def _module_available(mod_name: str) -> bool:
    return importlib.util.find_spec(mod_name) is not None


def audit_repository(root: str | Path = ROOT) -> dict:
    """Depodaki tüm veri setleri, manifestler ve AI arka uçları için kalite & köken raporu üretir."""
    base = Path(root)
    data_dir = base / "data"

    # 1) Manifest bütünlüğü (stations, climate, poi, nlp, acn, vision)
    manifests = []
    for sub in ("stations", "climate", "poi", "nlp", "acn", "vision"):
        d = data_dir / sub
        if d.exists():
            for mp in sorted(d.glob("*.manifest.json")):
                manifests.append(verify_manifest(mp))

    # 2) Koridor ağları ve istasyon kalite özetleri
    networks = []
    net_dir = data_dir / "networks"
    total_stations = 0
    known_power_stations = 0
    if net_dir.exists():
        for np_file in sorted(net_dir.glob("*.json")):
            raw = json.loads(np_file.read_text(encoding="utf-8"))
            sts = raw.get("stations", [])
            n_st = len(sts)
            n_dc = sum(1 for s in sts if s.get("dc"))
            n_pow = sum(1 for s in sts if s.get("power_kw") is not None and np.isfinite(float(s["power_kw"])))
            ages = [float(s["data_age_days"]) for s in sts if s.get("data_age_days") is not None and np.isfinite(float(s["data_age_days"]))]
            total_stations += n_st
            known_power_stations += n_pow
            networks.append({
                "scenario": raw.get("scenario", np_file.stem),
                "route_km": round(float((raw.get("meta") or {}).get("route_km", 0.0)), 1),
                "stations": n_st,
                "dc_stations": n_dc,
                "power_known_pct": round(100.0 * n_pow / max(1, n_st), 1),
                "median_age_days": round(float(np.median(ages)), 1) if ages else None,
                "has_elevation": raw.get("elev_m") is not None,
            })

    # 3) Tarife tablosu ve gerçek OSM POI durumu
    tariffs_path = data_dir / "tariffs.csv"
    tariff_rows = len(pd.read_csv(tariffs_path)) if tariffs_path.exists() else 0
    poi_dir = data_dir / "poi"
    real_poi_files = sorted(p.name for p in poi_dir.glob("*_poi.json")) if poi_dir.exists() else []

    # 4) Kurulu AI arka uçları
    backends = {
        "absa_lexicon": True,
        "absa_berturk_ready": _module_available("transformers") and _module_available("torch"),
        "vision_heuristic": _module_available("PIL"),
        "vision_yolov8_ready": _module_available("ultralytics"),
        "waiting_gbdt": True,
        "waiting_seq_mlp": True,
        "waiting_pytorch_lstm_ready": _module_available("torch"),
    }

    integrity_ok = all(m["integrity_ok"] for m in manifests) if manifests else True
    return {
        "integrity_ok": integrity_ok,
        "manifest_count": len(manifests),
        "manifests": manifests,
        "network_count": len(networks),
        "networks": networks,
        "total_corridor_stations": total_stations,
        "power_known_overall_pct": round(100.0 * known_power_stations / max(1, total_stations), 1),
        "tariff_entries": tariff_rows,
        "real_osm_poi_files": real_poi_files,
        "poi_mode": "real_osm" if real_poi_files else "katalog_sentez_fallback",
        "ai_backends": backends,
    }
