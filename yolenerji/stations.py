"""OCM kayıtlarını ortak istasyon şemasına çevirme ve kalite denetimi (issue #2, #6).

Bir OCM "POI" birden çok bağlantı (connection) içerir. Her POI bir istasyon satırı olur:
araçla uyumluluk için konektör kümesi, en yüksek DC (yoksa AC) gücü, soket sayısı.
Eşlenemeyen konektör, fiziksel olmayan güç ve yinelenen konum ayıklanır; sayıları raporlanır.
"""
from datetime import datetime, timezone
import math

import pandas as pd

COLUMNS = ["station_id", "name", "lat", "lon", "operator", "connectors", "dc", "power_kw", "sockets",
           "operational", "last_verified", "data_age_days", "source"]


def connector_code(title: str) -> str | None:
    """OCM bağlantı tipi başlığından kod: CCS2, CHADEMO, TYPE2 (diğerleri None)."""
    t = (title or "").lower()
    if "ccs" in t and ("type 2" in t or "combo 2" in t):
        return "CCS2"
    if "chademo" in t:
        return "CHADEMO"
    if "type 2" in t or "mennekes" in t:
        return "TYPE2"
    return None


def _dist_m(a, b):
    r = 6371000.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def normalize_ocm(pois, ref, fetched_at=None):
    fetched_at = fetched_at or datetime.now(timezone.utc)
    ctype = {c["ID"]: c.get("Title", "") for c in ref.get("ConnectionTypes", [])}
    current = {c["ID"]: c.get("Title", "") for c in ref.get("CurrentTypes", [])}
    report = {"no_coordinates": 0, "no_known_connector": 0, "bad_power": 0, "duplicate_location": 0,
              "not_operational": 0}
    rows = []
    for p in pois:
        addr = p.get("AddressInfo") or {}
        lat, lon = addr.get("Latitude"), addr.get("Longitude")
        if lat is None or lon is None:
            report["no_coordinates"] += 1
            continue
        conns, dc_kw, ac_kw, sockets, bad = set(), 0.0, 0.0, 0, False
        for c in p.get("Connections") or []:
            code = connector_code(ctype.get(c.get("ConnectionTypeID"), ""))
            if code is None:
                continue
            kw = c.get("PowerKW")
            if kw is not None and not (0 < kw <= 400):
                bad = True
                continue
            is_dc = code in ("CCS2", "CHADEMO") or "dc" in current.get(c.get("CurrentTypeID"), "").lower()
            conns.add(code)
            sockets += int(c.get("Quantity") or 1)
            if kw:
                if is_dc:
                    dc_kw = max(dc_kw, kw)
                else:
                    ac_kw = max(ac_kw, kw)
        if not conns:
            report["bad_power" if bad else "no_known_connector"] += 1
            continue
        status = (p.get("StatusType") or {})
        operational = status.get("IsOperational")
        if operational is False:
            report["not_operational"] += 1
        verified = p.get("DateLastVerified") or p.get("DateLastStatusUpdate") or p.get("DateCreated")
        age = None
        if verified:
            try:
                age = (fetched_at - datetime.fromisoformat(verified.replace("Z", "+00:00"))).days
            except ValueError:
                age = None
        dc = dc_kw > 0 or bool(conns & {"CCS2", "CHADEMO"})
        rows.append({"station_id": f"OCM-{p['ID']}", "name": addr.get("Title") or f"OCM {p['ID']}",
                     "lat": float(lat), "lon": float(lon),
                     "operator": ((p.get("OperatorInfo") or {}).get("Title") or "bilinmiyor").strip(),
                     "connectors": "|".join(sorted(conns)), "dc": dc,
                     "power_kw": dc_kw if dc else (ac_kw or None), "sockets": sockets,
                     "operational": operational, "last_verified": verified, "data_age_days": age,
                     "source": "Open Charge Map"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    # Yinelenen konum: 50 m içinde ve aynı operatör → en yüksek güçlü olan tutulur
    df = df.sort_values("power_kw", ascending=False, na_position="last").reset_index(drop=True)
    keep = []
    for i, r in df.iterrows():
        if any(df.at[j, "operator"] == r.operator and _dist_m((r.lat, r.lon), (df.at[j, "lat"], df.at[j, "lon"])) < 50
               for j in keep):
            report["duplicate_location"] += 1
            continue
        keep.append(i)
    df = df.loc[keep].reset_index(drop=True)
    report["missing_power"] = int(df.power_kw.isna().sum())
    return df, report
