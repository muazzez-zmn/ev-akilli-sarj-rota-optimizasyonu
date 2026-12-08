"""YolEnerji HTTP API and static web application."""
from __future__ import annotations

from pathlib import Path
import json
import math

from flask import Flask, jsonify, request, send_from_directory
import numpy as np

from yolenerji.planner import MODES, corridor_temperature, plan_trip
from yolenerji.scenarios import load_network
from yolenerji.search import Params
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import SyntheticHourly

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB / "assets"), static_url_path="/assets")
NETWORK_DIR = ROOT / "data" / "networks"
_NETWORKS = {}


def scenario_names():
    return sorted(p.stem for p in NETWORK_DIR.glob("*.json"))


def get_network(name):
    if name not in _NETWORKS:
        _NETWORKS[name] = load_network(NETWORK_DIR / f"{name}.json")
    return _NETWORKS[name]


def source_manifest(net):
    """Return the manifest for the exact station CSV used to build this route network."""
    csv_path = net.meta.get("stations_csv")
    if not csv_path:
        return {}
    path = Path(csv_path)
    if not path.is_absolute():
        path = ROOT / path
    manifest_path = path.with_name(path.stem + ".manifest.json")
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if k != "plan"}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def records(frame):
    return clean(frame.to_dict(orient="records"))


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/api/config")
def config():
    scenarios = scenario_names()
    return jsonify({
        "scenarios": scenarios,
        "profiles": [{"id": key, "name": value.name} for key, value in PROFILES.items()],
        "default_scenario": "ankara-antalya" if "ankara-antalya" in scenarios else (scenarios[0] if scenarios else None),
        "data_status": "dated snapshot",
    })


@app.post("/api/plan")
def plan():
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("scenario", ""))
    if name not in scenario_names():
        return jsonify({"error": "Seçilen rota için ağ verisi bulunamadı."}), 400
    vehicle_key = str(payload.get("vehicle", "orta"))
    if vehicle_key not in PROFILES:
        return jsonify({"error": "Araç profili geçersiz."}), 400

    try:
        soc = float(payload.get("soc", 80))
        floor = float(payload.get("arrival_floor", 15))
        hour = float(payload.get("departure_hour", 9))
        vot = float(payload.get("time_value", 300))
        month = int(payload.get("month", 1))
        if (not 1 <= soc <= 100 or not 0 <= floor <= 60 or not 0 <= hour < 24 or not 0 <= vot <= 5000
                or not 1 <= month <= 12):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Girdi değerlerinden biri geçersiz."}), 400

    mode = str(payload.get("mode", "balanced"))
    if mode not in MODES:
        mode = "balanced"
    net = get_network(name)
    temp_c, temp_source = corridor_temperature(name, month)
    params = Params(arrival_floor=floor, depart_hour=hour, month=month)
    result = plan_trip(net, PROFILES[vehicle_key], soc, SyntheticHourly(), params, vot=vot, how=mode,
                       vehicle_key=vehicle_key, temp_c=temp_c)
    if not result["feasible"]:
        return jsonify({"feasible": False, "message": result["message"], "stations": []})

    chosen = result["chosen"]
    stops = records(result["stops"])
    stations = [{
        "id": station.id,
        "name": station.name,
        "operator": station.operator,
        "lat": station.lat,
        "lon": station.lon,
        "power_kw": station.power_kw,
        "dc": station.dc,
        "connectors": sorted(station.connectors),
        "price": station.price_try_per_kwh,
        "source": station.source,
        "data_age_days": station.data_age_days,
        "selected": any(row.get("İstasyon") == station.name for row in stops),
    } for station in net.stations]
    manifest = source_manifest(net)
    return jsonify(clean({
        "feasible": True,
        "chosen": {key: chosen.get(key) for key in (
            "total_min", "drive_min", "wait_min", "charge_min", "cost_try", "fee_try", "wear_try", "co2_kg",
            "grid_kwh", "km", "stops", "arrival_soc", "route", "reliability"
        )},
        "world": {**result["world"], "month": month, "temp_source": temp_source},
        "pareto": records(result["pareto"]),
        "stops": stops,
        "baselines": records(result["baselines"]),
        "path": result["path"],
        "geometry": net.meta.get("route_geometry", []),
        "stations": stations,
        "meta": {
            "origin": net.meta.get("origin_name", name.split("-")[0].title()),
            "destination": net.meta.get("dest_name", name.split("-")[-1].title()),
            "route_km": net.meta.get("route_km"),
            "built_at": net.meta.get("built_at"),
            "snapshot_fetched_at": manifest.get("fetched_at"),
            "source_data_cutoff": manifest.get("osm_base"),
            "snapshot_source": manifest.get("source"),
            "station_count": len(stations),
            "data_sources": net.meta.get("attribution"),
        },
    }))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
