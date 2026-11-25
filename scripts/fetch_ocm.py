"""Open Charge Map → data/stations/ocm_TR_<tarih>.csv + manifest (issue #2).

Kullanım:  OCM_API_KEY=... python scripts/fetch_ocm.py
Anahtar yalnız ortam değişkeninden okunur (GitHub Secret). Ham yanıt da saklanır.
Konektör tipleri OCM referans verisindeki BAŞLIKLARDAN eşlenir (kimlik numarası varsayılmaz).
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.stations import normalize_ocm  # noqa: E402

API = "https://api.openchargemap.io/v3"


def get(path, **params):
    params["key"] = os.environ["OCM_API_KEY"]
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "yolenerji-bitirme/0.1 (akademik)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print("yeniden deneniyor:", e)
            time.sleep(5 * (attempt + 1))


def main():
    if not os.environ.get("OCM_API_KEY"):
        raise SystemExit("OCM_API_KEY ortam değişkeni yok (GitHub Secret olarak ekleyin)")
    out = Path("data/stations")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    ref = get("referencedata")
    pois = get("poi", countrycode="TR", maxresults=20000, compact="false", verbose="false", output="json")
    raw = out / f"ocm_TR_{stamp:%Y%m%d}.json"
    raw.write_text(json.dumps({"referencedata": ref, "poi": pois}, ensure_ascii=False), encoding="utf-8")
    table, report = normalize_ocm(pois, ref, fetched_at=stamp)
    csv = out / f"ocm_TR_{stamp:%Y%m%d}.csv"
    table.to_csv(csv, index=False)
    manifest = {
        "source": "Open Charge Map", "api": API, "params": {"countrycode": "TR", "maxresults": 20000},
        "fetched_at": stamp.isoformat(), "raw_records": len(pois), "kept": len(table), "quality": report,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (raw, csv)},
        "license_note": "OCM veri koşulları ve atıf şartı kullanım öncesi doğrulanmalı: https://openchargemap.org/site/develop/api",
    }
    (out / f"ocm_TR_{stamp:%Y%m%d}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("raw_records", "kept", "quality")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
