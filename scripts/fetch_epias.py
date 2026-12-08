"""EPİAŞ Şeffaflık Platformu'ndan saatlik üretim → ay × saat şebeke karbon yoğunluğu.

Kullanım:  EPIAS_USERNAME=... EPIAS_PASSWORD=... python scripts/fetch_epias.py [--year 2025]
Çıktı:     data/carbon/tr_hourly.csv (month, hour, g_per_kwh, n_hours) ve manifest.

* Kimlik doğrulama: EPİAŞ CAS servisi kullanıcı adı/parolayla bir TGT (bilet) verir; bilet her
  istekte "TGT" başlığıyla gönderilir (Şeffaflık Platformu web servisleri belgesi).
* Veri: "Gerçek Zamanlı Üretim" (lisanslı santraller), kaynak bazında saatlik MWh.
* Yoğunluk: Σ(üretim × IPCC AR5 yaşam döngüsü faktörü) / Σ üretim (yolenerji.carbon.mix_intensity).
* Lisanssız (çoğunlukla güneş) üretim bu veri setinde yoktur. Bu nedenle öğle saatlerindeki
  yoğunluk olduğundan yüksek çıkabilir; sınırlılık manifestte ve raporda belirtilir.
Bilinmeyen bir kaynak alanı gelirse ve eşlenmeyen üretim payı %2'yi aşarsa betik durur.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.carbon import IPCC_LIFECYCLE, mix_intensity  # noqa: E402

CAS = "https://giris.epias.com.tr/cas/v1/tickets"
URL = "https://seffaflik.epias.com.tr/electricity-service/v1/generation/data/realtime-generation"

# EPİAŞ alan adı → IPCC kaynak sınıfı
FIELD_MAP = {
    "naturalGas": "gas", "lng": "gas",
    "dammedHydro": "hydro", "river": "hydro",
    "lignite": "lignite", "asphaltiteCoal": "lignite",
    "importCoal": "coal", "blackCoal": "coal",
    "wind": "wind", "sun": "solar", "geothermal": "geothermal",
    "biomass": "biomass", "wasteheat": "biomass",
    "fueloil": "oil", "naphta": "oil",
}
IGNORE = {"date", "hour", "total", "importExport"}


def tgt(user, pw):
    data = urllib.parse.urlencode({"username": user, "password": pw}).encode()
    req = urllib.request.Request(CAS, data=data, headers={"Accept": "text/plain",
                                                           "Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode().strip()


def month_items(ticket, year, month):
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
    body = json.dumps({"startDate": start.strftime("%Y-%m-%dT00:00:00+03:00"),
                       "endDate": end.strftime("%Y-%m-%dT23:00:00+03:00")}).encode()
    req = urllib.request.Request(URL, data=body, headers={"TGT": ticket, "Content-Type": "application/json",
                                                           "Accept": "application/json"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["items"]
        except Exception as e:  # noqa: BLE001
            if k == 3:
                raise
            print("yeniden deneniyor:", e)
            time.sleep(5 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    a = ap.parse_args()
    user, pw = os.environ.get("EPIAS_USERNAME"), os.environ.get("EPIAS_PASSWORD")
    if not user or not pw:
        raise SystemExit("EPIAS_USERNAME / EPIAS_PASSWORD tanımlı değil")
    ticket = tgt(user, pw)
    rows, unmapped_share = [], []
    for m in range(1, 13):
        items = month_items(ticket, a.year, m)
        if not items:
            raise SystemExit(f"{a.year}-{m:02d}: veri yok")
        unknown = set(items[0]) - set(FIELD_MAP) - IGNORE
        for it in items:
            gen = {}
            for f, cls in FIELD_MAP.items():
                v = it.get(f)
                if v is not None and v > 0:
                    gen[cls] = gen.get(cls, 0.0) + float(v)
            total = sum(gen.values())
            extra = sum(float(it[f]) for f in unknown if isinstance(it.get(f), (int, float)) and it[f] > 0)
            unmapped_share.append(extra / (total + extra) if total + extra > 0 else 0.0)
            ts = pd.Timestamp(it["date"])
            rows.append({"month": ts.month, "hour": ts.hour, "g_per_kwh": mix_intensity(gen),
                         **{f"mwh_{k}": v for k, v in gen.items()}})
        print(f"{a.year}-{m:02d}: {len(items)} saat; bilinmeyen alanlar: {sorted(unknown) or '-'}")
        time.sleep(1.0)
    share = max(unmapped_share)
    if share > 0.02:
        raise SystemExit(f"Eşlenmeyen üretim payı %{100 * share:.1f}: FIELD_MAP güncellenmeli")
    df = pd.DataFrame(rows)
    table = df.groupby(["month", "hour"]).agg(g_per_kwh=("g_per_kwh", "mean"), n_hours=("g_per_kwh", "size")).reset_index()
    out = Path("data/carbon")
    out.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(out / "tr_hourly.csv", index=False)
    mix = df.filter(like="mwh_").sum()
    (out / "tr_hourly.manifest.json").write_text(json.dumps({
        "source": "EPİAŞ Şeffaflık Platformu, Gerçek Zamanlı Üretim (lisanslı)", "endpoint": URL, "year": a.year,
        "factors": "IPCC AR5 WG3 Annex III Table A.III.2 lifecycle medians (gCO2e/kWh)", "ipcc": IPCC_LIFECYCLE,
        "annual_mix_share": {k.replace("mwh_", ""): round(float(v / mix.sum()), 4) for k, v in mix.items()},
        "annual_mean_g_per_kwh": round(float((df.g_per_kwh).mean()), 1),
        "limitations": "lisanssız (çoğunlukla güneş) üretim dahil değil; ortalama (marjinal değil) yoğunluk",
        "fetched_at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.pivot(index="hour", columns="month", values="g_per_kwh").round(0))


if __name__ == "__main__":
    main()
