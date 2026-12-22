"""OCPI 2.2.1 uyumlu canlı şarj istasyonu soket müsaitlik adaptörü.

Çalışma kipleri:
  1. **Canlı OCPI Akışı (`YOLENERJI_OCPI_URL` tanımlıysa):**
     Standart OCPI 2.2.1 `/locations` yanıtındaki `evses[].status` (`AVAILABLE`, `CHARGING`,
     `OUTOFORDER`) durumlarını okur (`source: "ocpi-live"`).
  2. **ML-Kalibreli Tahmini Müsaitlik (OCPI anahtarı yoksa):**
     İstasyonun soket sayısı ve seçili saat/hafta sonu bekleme modeli çıktısından şeffaf
     biçimde `available_sockets`, `occupied_sockets` ve `status` üretir (`source: "ml-estimated"`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from typing import Any, Sequence
import urllib.request


def fetch_ocpi_locations(base_url: str, token: str = "", timeout_sec: float = 4.0) -> list[dict[str, Any]]:
    """OCPI 2.2.1 `/locations` uç noktasından canlı EVSE durumlarını çeker."""
    url = base_url.rstrip("/")
    if not url.endswith("/locations"):
        url += "/locations"
    headers = {"Accept": "application/json", "User-Agent": "YolEnerji-OCPI/2.2.1"}
    if token:
        headers["Authorization"] = f"Token {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    data = raw.get("data", raw) if isinstance(raw, dict) else raw
    return data if isinstance(data, list) else []


def get_stations_live_status(
    stations: Sequence[Any],
    waiting_model: Any,
    hour: float | None = None,
) -> dict[str, Any]:
    """Koridordaki istasyonlar için OCPI 2.2.1 veya ML-kalibreli anlık soket durumu döndürür."""
    now_utc = datetime.now(timezone.utc)
    eff_hour = float(now_utc.hour + now_utc.minute / 60.0) if hour is None else float(hour) % 24.0
    ocpi_url = os.environ.get("YOLENERJI_OCPI_URL", "").strip()
    ocpi_token = os.environ.get("YOLENERJI_OCPI_TOKEN", "").strip()

    ocpi_by_name: dict[str, dict[str, int]] = {}
    source = "ml-estimated"
    if ocpi_url:
        try:
            locs = fetch_ocpi_locations(ocpi_url, token=ocpi_token)
            for loc in locs:
                name = str(loc.get("name", "")).strip().lower()
                evses = loc.get("evses") or []
                avail = sum(1 for e in evses if str(e.get("status", "")).upper() == "AVAILABLE")
                chg = sum(1 for e in evses if str(e.get("status", "")).upper() == "CHARGING")
                ooo = sum(1 for e in evses if str(e.get("status", "")).upper() in ("OUTOFORDER", "INOPERATIVE"))
                if name:
                    ocpi_by_name[name] = {"available": avail, "charging": chg, "out_of_order": ooo, "total": max(1, len(evses))}
            if ocpi_by_name:
                source = "ocpi-live"
        except Exception:  # noqa: BLE001
            source = "ml-estimated"

    items: list[dict[str, Any]] = []
    for st in stations:
        total_sockets = int(getattr(st, "sockets", None) or (4 if getattr(st, "dc", True) and getattr(st, "power_kw", 0) >= 120 else 2))
        est_wait = float(waiting_model.minutes(st, eff_hour)) if waiting_model is not None else 4.0

        live = ocpi_by_name.get(str(getattr(st, "name", "")).strip().lower())
        if live:
            avail = live["available"]
            occupied = live["charging"]
            ooo = live["out_of_order"]
            total_sockets = live["total"]
            st_source = "ocpi-live"
        else:
            # M/M/c kuyruk teorisi doygunluk ilişkisi: rho = W_q / (W_q + S_mean / c)
            # DC istasyon ortalama servis süresi ~28 dk, AC ~75 dk
            mean_service_min = 28.0 if getattr(st, "dc", True) else 75.0
            scale_min = max(4.0, mean_service_min / max(1, total_sockets))
            occ_ratio = max(0.0, min(0.95, est_wait / (est_wait + scale_min)))
            occupied = min(total_sockets, int(round(total_sockets * occ_ratio)))
            ooo = 0
            avail = max(0, total_sockets - occupied - ooo)
            st_source = "ml-estimated"

        status = "AVAILABLE" if avail > 0 else ("OUTOFORDER" if ooo >= total_sockets else "CHARGING")
        items.append({
            "station_id": getattr(st, "id", ""),
            "name": getattr(st, "name", ""),
            "operator": getattr(st, "operator", ""),
            "power_kw": getattr(st, "power_kw", 0),
            "status": status,
            "available_sockets": avail,
            "occupied_sockets": occupied,
            "out_of_order_sockets": ooo,
            "total_sockets": total_sockets,
            "est_wait_min": round(est_wait, 1),
            "source": st_source,
        })

    return {
        "protocol": "OCPI-2.2.1",
        "source": source,
        "timestamp_utc": now_utc.isoformat(),
        "hour": round(eff_hour, 2),
        "station_count": len(items),
        "available_total": sum(x["available_sockets"] for x in items),
        "sockets_total": sum(x["total_sockets"] for x in items),
        "stations": items,
    }
