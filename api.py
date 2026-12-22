"""YolEnerji v4 HTTP API and static web application."""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import time

from flask import Flask, Response, jsonify, request, send_from_directory
import numpy as np

from yolenerji.db import DEFAULT_DB_PATH, YolEnerjiDB
from yolenerji.dynamic_route import TURKEY_CITIES, build_dynamic_network, estimate_corridor_temp
from yolenerji.energy import BODIES, EnergyModel
from yolenerji.explain import explain_pareto_choice, run_what_if
from yolenerji.live_ocpi import get_stations_live_status
from yolenerji.network import DEST, ORIGIN
from yolenerji.nlp_absa import get_absa_analyzer
from yolenerji.nlu_assistant import parse_turkish_query, tool_schema
from yolenerji.planner import MODES, corridor_temperature, plan_trip
from yolenerji.provenance import audit_repository
from yolenerji.recommender import BREAK_PROFILES
from yolenerji.road_risk import RoadConditions, RoadSegmentRisk, apply_road_conditions
from yolenerji.road_tracker import (
    RoadHazardTracker,
    RoadROI,
    assess_frame_quality,
    evaluate_closed_loop_reroute,
    find_lookahead_hazards,
    project_gps_to_route,
)
from yolenerji.road_vision import SAMPLE_SCENES, get_road_detector, inspect_frames_for_segment
from yolenerji.scenarios import load_network
from yolenerji.search import Params
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import SyntheticHourly
from yolenerji.waiting_ml import (
    GBDTWaitingModel,
    PyTorchLSTMWaiting,
    SequenceMLPWaiting,
    generate_acn_like_sessions,
    load_acn_sessions,
)

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB / "assets"), static_url_path="/assets")
NETWORK_DIR = ROOT / "data" / "networks"
_NETWORKS = {}
_ML_WAITING = None
_NN_WAITING = None
_LSTM_WAITING = None
_ML_DATA = None
_DB: YolEnerjiDB | None = None
_STREAM_TRACKERS: dict[str, RoadHazardTracker] = {}
_STREAM_DETECTORS: dict[str, object] = {}
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB güvenli yükleme sınırı


def _get_cached_detector(backend: str):
    if backend not in _STREAM_DETECTORS:
        _STREAM_DETECTORS[backend] = get_road_detector(backend)
    return _STREAM_DETECTORS[backend]


def _get_stream_tracker(session_id: str, roi_top_y: float | None = None, reset: bool = False) -> RoadHazardTracker:
    if len(_STREAM_TRACKERS) > 64 and session_id not in _STREAM_TRACKERS:
        _STREAM_TRACKERS.pop(next(iter(_STREAM_TRACKERS)))
    tr = _STREAM_TRACKERS.get(session_id)
    if tr is None or reset:
        roi = RoadROI(top_y=max(0.25, min(0.75, float(roi_top_y)))) if roi_top_y is not None else RoadROI()
        tr = RoadHazardTracker(roi=roi)
        _STREAM_TRACKERS[session_id] = tr
    elif roi_top_y is not None:
        tr.roi = RoadROI(top_y=max(0.25, min(0.75, float(roi_top_y))))
    return tr


def get_db() -> YolEnerjiDB:
    global _DB
    if _DB is None:
        db_path = os.environ.get("YOLENERJI_DB_PATH") or str(DEFAULT_DB_PATH)
        _DB = YolEnerjiDB(db_path)
    return _DB


REAL_EV_SESSIONS = ROOT / "data" / "acn" / "boulder_ev_sessions_6000.csv"


def _acn_training_data():
    global _ML_DATA
    if _ML_DATA is None:
        if REAL_EV_SESSIONS.exists():
            _ML_DATA = load_acn_sessions(REAL_EV_SESSIONS)
        else:
            _ML_DATA = generate_acn_like_sessions(n_samples=1400, seed=42)
    return _ML_DATA


def get_waiting_model(kind: str):
    """'synthetic', 'ml_gbdt', 'ml_nn' veya gerçek 'ml_lstm' (PyTorch LSTM) bekleme modelini döndürür."""
    global _ML_WAITING, _NN_WAITING, _LSTM_WAITING
    if kind == "ml_gbdt":
        if _ML_WAITING is None:
            df = _acn_training_data()
            cut = int(len(df) * 0.85)
            _ML_WAITING = GBDTWaitingModel(n_estimators=40, learning_rate=0.10, max_depth=3).fit(df.iloc[:cut]).calibrate_conformal(df.iloc[cut:])
        return _ML_WAITING, "ml_gbdt"
    if kind == "ml_lstm":
        if _LSTM_WAITING is None:
            try:
                df = _acn_training_data()
                cut = int(len(df) * 0.85)
                _LSTM_WAITING = PyTorchLSTMWaiting(hidden_size=32, epochs=22, lr=0.008, batch_size=128).fit(df.iloc[:cut]).calibrate_conformal(df.iloc[cut:])
            except ImportError:
                return get_waiting_model("ml_nn")
        return _LSTM_WAITING, "ml_lstm"
    if kind == "ml_nn":
        if _NN_WAITING is None:
            df = _acn_training_data()
            cut = int(len(df) * 0.85)
            _NN_WAITING = SequenceMLPWaiting(hidden1=32, hidden2=16, epochs=75, lr=0.015, seed=42).fit(df.iloc[:cut]).calibrate_conformal(df.iloc[cut:])
        return _NN_WAITING, "ml_nn"
    return SyntheticHourly(), "synthetic"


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


@app.get("/manifest.json")
def pwa_manifest():
    return send_from_directory(WEB, "manifest.json", mimetype="application/manifest+json")


@app.get("/sw.js")
def pwa_service_worker():
    return send_from_directory(WEB, "sw.js", mimetype="application/javascript")


@app.get("/api/stations/live-status")
def stations_live_status():
    """OCPI 2.2.1 uyumlu canlı veya ML-kalibreli şarj istasyonu soket müsaitlik durumu."""
    scen = str(request.args.get("scenario", "istanbul-ankara")).strip()
    origin_city = str(request.args.get("origin_city", "")).strip()
    dest_city = str(request.args.get("dest_city", "")).strip()
    raw_hour = request.args.get("hour")
    hour = None if raw_hour in (None, "") else float(raw_hour)
    if scen in scenario_names():
        net = get_network(scen)
    elif origin_city and dest_city:
        try:
            net = build_dynamic_network(origin_city, dest_city, use_osrm=False)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    else:
        net = get_network(scenario_names()[0])
    waiting_obj, _ = get_waiting_model(str(request.args.get("waiting_model", "ml_nn")))
    return jsonify(clean(get_stations_live_status(net.stations, waiting_obj, hour=hour)))


@app.get("/api/config")
def config():
    scenarios = scenario_names()
    return jsonify({
        "scenarios": scenarios,
        "cities": sorted(TURKEY_CITIES.keys()),
        "profiles": [
            {
                "id": key,
                "name": value.name,
                "usable_kwh": value.usable_kwh,
                "max_dc_kw": value.max_dc_kw,
                "consumption_kwh_per_100km": value.consumption_kwh_per_100km,
            }
            for key, value in PROFILES.items()
        ],
        "break_profiles": [{"id": key, "label": val["label"]} for key, val in BREAK_PROFILES.items()],
        "sample_road_scenes": [
            {"id": k, "title": v["title"], "corridor": v["corridor"], "description": v["description"]}
            for k, v in SAMPLE_SCENES.items()
        ],
        "modes": list(MODES),
        "waiting_models": [
            {"id": "synthetic", "label": "Sentetik Saatlik Profil"},
            {"id": "ml_gbdt", "label": "ML Gradient Boosting (GBDT + Conformal)"},
            {"id": "ml_nn", "label": "ML Zaman Serisi Sinir Ağı (Lag-MLP + P10/P90)"},
            {"id": "ml_lstm", "label": "PyTorch LSTM Derin Öğrenme (6K Boulder + P10/P90)"},
        ],
        "default_scenario": "istanbul-ankara" if "istanbul-ankara" in scenarios else (scenarios[0] if scenarios else None),
        "data_status": "dated snapshot",
    })


@app.get("/api/cities")
def cities():
    """Türkiye 81 il merkezi koordinat ve rakım kataloğu (Issue #33 dinamik rota için)."""
    return jsonify({
        "count": len(TURKEY_CITIES),
        "cities": [
            {"name": k, "lat": v[0], "lon": v[1], "elev_m": v[2], "region": v[3]}
            for k, v in sorted(TURKEY_CITIES.items())
        ],
    })


@app.post("/api/plan-custom")
def plan_custom():
    """Türkiye geneli istenen iki il veya GPS koordinatı arasında dinamik EV rota planlama (Issue #33)."""
    payload = request.get_json(silent=True) or {}
    vehicle_key = str(payload.get("vehicle", "togg_t10x_v2"))
    if vehicle_key not in PROFILES:
        return jsonify({"error": "Araç profili geçersiz."}), 400
    try:
        if payload.get("origin_lat") is not None and payload.get("origin_lon") is not None:
            origin = (float(payload["origin_lat"]), float(payload["origin_lon"]))
        else:
            origin = str(payload.get("origin_city", "")).strip()
        if payload.get("dest_lat") is not None and payload.get("dest_lon") is not None:
            dest = (float(payload["dest_lat"]), float(payload["dest_lon"]))
        else:
            dest = str(payload.get("dest_city", "")).strip()
        soc = float(payload.get("soc", 80))
        floor = float(payload.get("arrival_floor", 15))
        hour = float(payload.get("departure_hour", 9))
        vot = float(payload.get("time_value", 300))
        month = int(payload.get("month", 7))
        road_rdi = float(payload.get("road_rdi", 0.0))
        raw_limit = payload.get("speed_limit_kmh")
        speed_limit = None if raw_limit in (None, "", 0, "0") else float(raw_limit)
        use_osrm = bool(payload.get("use_osrm", False))
        if not 1 <= soc <= 100 or not 0 <= floor <= 60 or not 0 <= hour < 24 or not 1 <= month <= 12 or not 0 <= road_rdi <= 1:
            raise ValueError("Parametre aralığı geçersiz.")
        net = build_dynamic_network(origin, dest, use_osrm=use_osrm)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    mode = str(payload.get("mode", "balanced"))
    if mode not in MODES:
        mode = "balanced"
    break_profile = str(payload.get("break_profile", "dengeli"))
    if break_profile not in BREAK_PROFILES:
        break_profile = "dengeli"
    waiting_obj, waiting_kind = get_waiting_model(str(payload.get("waiting_model", "ml_nn")))
    temp_c = estimate_corridor_temp(net.meta.get("origin_region", "ic_anadolu"), net.meta.get("dest_region", "ic_anadolu"), month)
    r_km = float(net.meta.get("route_km", 500.0))
    dyn_max_stops = max(4, min(10, int(math.ceil(r_km / 170.0)) + 2))
    eps_kw = {"eps_min": 5.0, "eps_try": 25.0, "eps_co2": 2.0} if r_km > 900.0 else {}
    params = Params(arrival_floor=floor, depart_hour=hour, month=month, max_stops=dyn_max_stops, **eps_kw)
    road_segments = list(payload.get("road_segments") or [])
    scen_slug = net.meta.get("scenario", f"custom:{net.meta.get('origin_name')}-{net.meta.get('dest_name')}")
    crowd_segs = get_db().active_hazard_segments(scen_slug)
    if crowd_segs:
        road_segments.extend(crowd_segs)
    result = plan_trip(
        net, PROFILES[vehicle_key], soc, waiting_obj, params,
        vot=vot, how=mode, with_baselines=(r_km <= 1150.0), vehicle_key=vehicle_key,
        temp_c=temp_c, break_profile=break_profile,
        road_rdi=road_rdi, speed_limit_kmh=speed_limit, road_segments=road_segments, mc_n=40,
    )
    if not result["feasible"]:
        return jsonify({"feasible": False, "message": result["message"], "stations": [], "corridor_stations": len(net.stations)})

    chosen = result["chosen"]
    stops = records(result["stops"])
    stations = [{
        "id": s.id, "name": s.name, "operator": s.operator, "lat": s.lat, "lon": s.lon,
        "power_kw": s.power_kw, "dc": s.dc, "connectors": sorted(s.connectors),
        "price": s.price_try_per_kwh, "source": s.source, "data_age_days": s.data_age_days,
        "selected": any(row.get("İstasyon") == s.name for row in stops),
    } for s in net.stations]
    try:
        get_db().log_trip(
            scenario=scen_slug,
            origin_name=net.meta.get("origin_name", ""),
            dest_name=net.meta.get("dest_name", ""),
            vehicle=vehicle_key,
            mode=mode,
            chosen=chosen,
            params={"soc": soc, "month": month, "waiting_model": waiting_kind, "dynamic": True},
        )
    except Exception:  # noqa: BLE001
        pass
    geom = net.meta.get("route_geometry") or result["path"]
    return jsonify(clean({
        "feasible": True,
        "dynamic": True,
        "origin_name": net.meta.get("origin_name"),
        "dest_name": net.meta.get("dest_name"),
        "routing_source": net.meta.get("routing_source"),
        "chosen": {k: chosen.get(k) for k in (
            "total_min", "drive_min", "wait_min", "charge_min", "cost_try", "fee_try", "wear_try", "co2_kg",
            "grid_kwh", "km", "stops", "arrival_soc", "route", "reliability", "break_quality"
        )},
        "world": {
            **result["world"],
            "month": month,
            "temp_source": "bölgesel iklim (ERA5 kalibrasyonlu)",
            "waiting_model": waiting_kind,
            "elevation_3d": True,
            "crowdsourced_hazards": len(crowd_segs),
        },
        "pareto": records(result["pareto"]),
        "stops": stops,
        "stop_recommendations": result.get("stop_recommendations", []),
        "road_markers": result.get("road_markers", []),
        "explanation": explain_pareto_choice(result, mode),
        "baselines": records(result["baselines"]) if "baselines" in result else [],
        "path": result["path"],
        "geometry": geom,
        "route_geometry": geom,
        "stations": stations,
        "meta": {
            "origin": net.meta.get("origin_name"),
            "destination": net.meta.get("dest_name"),
            "route_km": net.meta.get("route_km"),
            "station_count": len(stations),
            "routing_source": net.meta.get("routing_source"),
        },
    }))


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
        road_rdi = float(payload.get("road_rdi", 0.0))
        raw_limit = payload.get("speed_limit_kmh")
        speed_limit = None if raw_limit in (None, "", 0, "0") else float(raw_limit)
        if (not 1 <= soc <= 100 or not 0 <= floor <= 60 or not 0 <= hour < 24 or not 0 <= vot <= 5000
                or not 1 <= month <= 12 or not 0.0 <= road_rdi <= 1.0
                or (speed_limit is not None and not 20.0 <= speed_limit <= 140.0)):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Girdi değerlerinden biri geçersiz."}), 400

    mode = str(payload.get("mode", "balanced"))
    if mode not in MODES:
        mode = "balanced"
    break_profile = str(payload.get("break_profile", "dengeli"))
    if break_profile not in BREAK_PROFILES:
        break_profile = "dengeli"
    waiting_kind = str(payload.get("waiting_model", "synthetic"))
    waiting_obj, waiting_kind = get_waiting_model(waiting_kind)

    net = get_network(name)
    temp_c, temp_source = corridor_temperature(name, month)
    params = Params(arrival_floor=floor, depart_hour=hour, month=month)
    road_segments = list(payload.get("road_segments") or [])
    if payload.get("use_crowdsourced_hazards", True):
        crowd_segs = get_db().active_hazard_segments(name)
        road_segments = crowd_segs + road_segments
    result = plan_trip(
        net,
        PROFILES[vehicle_key],
        soc,
        waiting_obj,
        params,
        vot=vot,
        how=mode,
        vehicle_key=vehicle_key,
        temp_c=temp_c,
        break_profile=break_profile,
        road_rdi=road_rdi,
        speed_limit_kmh=speed_limit,
        road_segments=road_segments,
    )
    if not result["feasible"]:
        return jsonify({"feasible": False, "message": result["message"], "stations": []})

    chosen = result["chosen"]
    try:
        get_db().log_trip(
            name,
            str(net.meta.get("origin_name", name)),
            str(net.meta.get("dest_name", "")),
            vehicle_key,
            mode,
            chosen,
            {"soc": soc, "month": month, "hour": hour, "waiting_model": waiting_kind},
        )
    except Exception:  # noqa: BLE001
        pass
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
            "grid_kwh", "km", "stops", "arrival_soc", "route", "reliability", "break_quality"
        )},
        "world": {**result["world"], "month": month, "temp_source": temp_source, "waiting_model": waiting_kind},
        "pareto": records(result["pareto"]),
        "stops": stops,
        "stop_recommendations": result.get("stop_recommendations", []),
        "road_markers": result.get("road_markers", []),
        "explanation": explain_pareto_choice(result, mode),
        "baselines": records(result["baselines"]) if "baselines" in result else [],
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


@app.post("/api/analyze-review")
def analyze_review():
    """Türkçe mola/mekân yorumunu 5 boyutta gerçek ABSA (BERTurk / TF-IDF ML) ile analiz eder."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Analiz edilecek Türkçe yorum metni boş olamaz."}), 400
    backend = str(payload.get("backend", "auto"))
    if backend not in ("auto", "berturk", "tfidf", "lexicon"):
        backend = "auto"
    try:
        analyzer = get_absa_analyzer(backend)
    except ImportError as exc:
        return jsonify({"error": str(exc)}), 400
    res = analyzer.analyze(text)
    return jsonify(clean(res.to_dict()))


@app.post("/api/detect-road")
def detect_road():
    """Dashcam görüntüsü veya örnek sahnede gerçek YOLOv8s-RDD (ONNX/YOLO) ile yol hasarı + trafik işareti tespiti."""
    backend = "auto"
    scenario = "istanbul-ankara"
    vehicle_key = "orta"
    sample_id = None
    image_bytes = None
    explicit_backend = False

    if request.files and "file" in request.files:
        f = request.files["file"]
        image_bytes = f.read()
        scenario = str(request.form.get("scenario", scenario))
        vehicle_key = str(request.form.get("vehicle", vehicle_key))
        if "backend" in request.form:
            backend = str(request.form.get("backend", backend))
            explicit_backend = True
    else:
        payload = request.get_json(silent=True) or {}
        sample_id = payload.get("sample_id")
        scenario = str(payload.get("scenario", scenario))
        vehicle_key = str(payload.get("vehicle", vehicle_key))
        if "backend" in payload:
            backend = str(payload.get("backend", backend))
            explicit_backend = True
        b64 = payload.get("image_base64")
        if b64:
            raw = str(b64).split(",", 1)[-1]
            try:
                image_bytes = base64.b64decode(raw)
            except ValueError:
                return jsonify({"error": "Geçersiz base64 görüntü verisi."}), 400

    if backend not in ("heuristic", "onnx", "auto", "yolo"):
        backend = "auto"
    # Sentetik örnek sahnelerde (sample_id) özel backend istenmediyse deterministik sahne etiketlerini koru
    effective_backend = "heuristic" if (sample_id and not image_bytes and not explicit_backend) else backend
    try:
        detector = _get_cached_detector(effective_backend)
    except ImportError as exc:
        return jsonify({"error": str(exc)}), 400

    if image_bytes:
        if len(image_bytes) > MAX_IMAGE_BYTES:
            return jsonify({"error": "Görüntü dosyası 8 MB sınırını aşıyor."}), 400
        try:
            inspection = detector.inspect_image_bytes(image_bytes)
        except Exception:  # noqa: BLE001
            return jsonify({"error": "Yüklenen dosya geçerli bir PNG/JPG görüntü değil."}), 400
    elif sample_id:
        if sample_id not in SAMPLE_SCENES:
            return jsonify({"error": "Geçersiz örnek sahne kimliği."}), 400
        inspection = detector.inspect_sample(sample_id)
    else:
        return jsonify({"error": "Bir yol fotoğrafı yükleyin veya sample_id belirtin."}), 400

    # Algılanan yol hasarı ve hız sınırının seçili koridordaki fiziksel enerji/süre etkisi
    physics_impact = None
    origin_city = request.form.get("origin_city") if request.files else (payload.get("origin_city") if not request.files else None)
    dest_city = request.form.get("dest_city") if request.files else (payload.get("dest_city") if not request.files else None)
    impact_net = None
    impact_label = scenario
    if scenario in scenario_names():
        impact_net = get_network(scenario)
    elif origin_city and dest_city:
        try:
            impact_net = build_dynamic_network(str(origin_city), str(dest_city), use_osrm=False)
            impact_label = f"{origin_city} → {dest_city}"
        except ValueError:
            impact_net = None
    if impact_net is not None and vehicle_key in PROFILES:
        veh = PROFILES[vehicle_key]
        body = BODIES[vehicle_key]
        base_em = EnergyModel(impact_net, veh, body)
        rc = RoadConditions(rdi=inspection.rdi, speed_limit_kmh=inspection.detected_speed_limit_kmh, affected_share=0.50)
        mod_net = apply_road_conditions(impact_net, rc)
        mod_em = EnergyModel(mod_net, veh, body, road_conditions=rc)
        base_kwh = float(base_em.kwh[ORIGIN, DEST])
        mod_kwh = float(mod_em.kwh[ORIGIN, DEST])
        base_min = float(impact_net.minutes[ORIGIN, DEST])
        mod_min = float(mod_net.minutes[ORIGIN, DEST])
        physics_impact = {
            "scenario": impact_label,
            "vehicle": veh.name,
            "crr_multiplier": round(rc.crr_multiplier(), 3),
            "base_kwh": round(base_kwh, 2),
            "adjusted_kwh": round(mod_kwh, 2),
            "delta_kwh": round(mod_kwh - base_kwh, 2),
            "base_drive_min": round(base_min, 1),
            "adjusted_drive_min": round(mod_min, 1),
            "delta_drive_min": round(mod_min - base_min, 1),
        }

    out = inspection.to_dict()
    out["physics_impact"] = physics_impact
    return jsonify(clean(out))


@app.post("/api/detect-road-batch")
def detect_road_batch():
    """Çoklu dashcam karesini (video/kare dizisi) analiz edip GPS/km segment riskine dönüştürür (Issue #30)."""
    payload = request.get_json(silent=True) or {}
    frames_b64 = payload.get("frames_base64") or []
    if not isinstance(frames_b64, list) or not (1 <= len(frames_b64) <= 16):
        return jsonify({"error": "1 ile 16 arasında base64 görüntü karesi gönderilmelidir."}), 400
    frames: list[bytes] = []
    for item in frames_b64:
        try:
            raw = base64.b64decode(str(item).split(",", 1)[-1])
        except ValueError:
            return jsonify({"error": "Geçersiz base64 kare verisi."}), 400
        if len(raw) > MAX_IMAGE_BYTES:
            return jsonify({"error": "Bir kare 8 MB sınırını aşıyor."}), 400
        frames.append(raw)

    backend = str(payload.get("backend", "auto"))
    if backend not in ("heuristic", "onnx", "auto", "yolo"):
        backend = "auto"
    try:
        start_km = float(payload.get("start_km", 0.0))
        end_km = float(payload.get("end_km", 50.0))
        lat = None if payload.get("lat") is None else float(payload["lat"])
        lon = None if payload.get("lon") is None else float(payload["lon"])
        label = str(payload.get("label", ""))
        detector = get_road_detector(backend)
        report = inspect_frames_for_segment(detector, frames, start_km=start_km, end_km=end_km, lat=lat, lon=lon, label=label)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400
    return jsonify(clean(report))


@app.post("/api/detect-road-stream")
def detect_road_stream():
    """Canlı kamera / dashcam akışı için düşük gecikmeli kompakt JSON tespit + çoklu kare takip uç noktası (Issue #46, #47, #51).

    Sunucuda base64 PNG üretmez; yalnızca tespit kutuları, ROI/takipçi durumları, yeni onaylı sürücü uyarıları
    ve görüntü görüş kalitesi (gece/bulanıklık) döndürür.
    """
    t0 = time.perf_counter()
    image_bytes: bytes | None = None
    backend = str(request.args.get("backend", "auto"))
    session_id = str(request.args.get("session_id", "default"))
    reset_tracker = str(request.args.get("reset", "0")) in ("1", "true", "True")
    roi_top_y = request.args.get("roi_top_y")
    timestamp_sec = request.args.get("ts")

    ct = (request.content_type or "").lower()
    if ct.startswith("image/") or ct.startswith("application/octet-stream"):
        image_bytes = request.get_data()
    elif request.files and "file" in request.files:
        image_bytes = request.files["file"].read()
        backend = str(request.form.get("backend", backend))
        session_id = str(request.form.get("session_id", session_id))
        reset_tracker = str(request.form.get("reset", "0")) in ("1", "true", "True")
        roi_top_y = request.form.get("roi_top_y", roi_top_y)
    else:
        payload = request.get_json(silent=True) or {}
        backend = str(payload.get("backend", backend))
        session_id = str(payload.get("session_id", session_id))
        reset_tracker = bool(payload.get("reset", reset_tracker))
        roi_top_y = payload.get("roi_top_y", roi_top_y)
        timestamp_sec = payload.get("ts", timestamp_sec)
        b64 = payload.get("image_base64")
        if b64:
            try:
                image_bytes = base64.b64decode(str(b64).split(",", 1)[-1])
            except ValueError:
                return jsonify({"error": "Geçersiz base64 kare verisi."}), 400

    if not image_bytes:
        return jsonify({"error": "Canlı akış için görüntü karesi (JPEG/PNG) gereklidir."}), 400
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Kare boyutu 8 MB sınırını aşıyor."}), 400
    if backend not in ("heuristic", "onnx", "auto", "yolo"):
        backend = "auto"

    try:
        detector = _get_cached_detector(backend)
        inspection = detector.inspect_image_bytes(image_bytes, annotate=False)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Kare işlenemedi: {exc}"}), 400

    quality = {"condition": "normal", "degraded_visibility": False, "notice_tr": "Görüş normal"}
    try:
        from PIL import Image  # type: ignore
        gray = np.asarray(Image.open(io.BytesIO(image_bytes)).resize((160, 100)).convert("L"), dtype=float)
        quality = assess_frame_quality(gray)
    except Exception:  # noqa: BLE001
        pass

    tracker = _get_stream_tracker(
        session_id=session_id,
        roi_top_y=None if roi_top_y in (None, "") else float(roi_top_y),
        reset=reset_tracker,
    )
    ts_val = None if timestamp_sec in (None, "") else float(timestamp_sec)
    track_out = tracker.update(inspection.detections, timestamp_sec=ts_val)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return jsonify(clean({
        "backend": inspection.backend,
        "inference_ms": round(elapsed_ms, 1),
        "rdi": round(inspection.rdi, 3),
        "rdi_pct": int(round(inspection.rdi * 100)),
        "risk_level": inspection.risk_level,
        "detected_speed_limit_kmh": inspection.detected_speed_limit_kmh,
        "detections": [d.to_dict() for d in inspection.detections],
        "tracker": track_out,
        "quality": quality,
    }))


@app.post("/api/hazards/lookahead")
def hazards_lookahead():
    """Aracın anlık GPS konumu ve yönüne göre 100–550 m ilerideki kitle kaynaklı tehlikeleri döndürür (Issue #49)."""
    payload = request.get_json(silent=True) or {}
    scenario = str(payload.get("scenario", "")).strip() or None
    lat = None if payload.get("lat") is None else float(payload["lat"])
    lon = None if payload.get("lon") is None else float(payload["lon"])
    heading = None if payload.get("heading") is None else float(payload["heading"])
    current_km = None if payload.get("current_km") is None else float(payload["current_km"])
    min_m = float(payload.get("lookahead_min_m", 100.0))
    max_m = float(payload.get("lookahead_max_m", 550.0))
    route_geom = payload.get("route_geometry") or []
    total_km = payload.get("total_route_km")

    matched = None
    if lat is not None and lon is not None and route_geom:
        matched = project_gps_to_route(lat, lon, route_geom, total_route_km=total_km)
        if current_km is None:
            current_km = matched["matched_km"]

    hazards = get_db().list_hazards(scenario=scenario, active_only=True, limit=120)
    upcoming = find_lookahead_hazards(
        hazards,
        lat=lat,
        lon=lon,
        heading=heading,
        current_km=current_km,
        lookahead_min_m=min_m,
        lookahead_max_m=max_m,
    )
    return jsonify(clean({
        "matched": matched,
        "current_km": current_km,
        "count": len(upcoming),
        "upcoming_hazards": upcoming,
    }))


@app.post("/api/closed-loop/evaluate")
def closed_loop_evaluate():
    """Canlı kamera RDI segmentlerine göre dinamik SoC düşüşünü ve proaktif yeniden rotalama gereksinimini değerlendirir (Issue #50)."""
    payload = request.get_json(silent=True) or {}
    scenario = str(payload.get("scenario", "")).strip()
    origin_city = str(payload.get("origin_city", "")).strip()
    dest_city = str(payload.get("dest_city", "")).strip()
    vehicle_key = str(payload.get("vehicle", "togg_t10x_v2"))
    if vehicle_key not in PROFILES:
        vehicle_key = "orta"

    try:
        if scenario in scenario_names():
            net = get_network(scenario)
        elif origin_city and dest_city:
            net = build_dynamic_network(origin_city, dest_city, use_osrm=False)
        else:
            net = get_network(scenario_names()[0])

        current_soc = float(payload.get("soc", 70.0))
        arrival_floor = float(payload.get("arrival_floor", 15.0))
        base_arr = None if payload.get("base_arrival_soc") is None else float(payload["base_arrival_soc"])
        last_ts = None if payload.get("last_reroute_ts") is None else float(payload["last_reroute_ts"])
        cooldown_sec = float(payload.get("cooldown_sec", 60.0))

        raw_segs = payload.get("live_segments") or []
        segs: list[RoadSegmentRisk] = []
        for s in raw_segs:
            sk = float(s.get("start_km", 0.0))
            ek = float(s.get("end_km", sk + 5.0))
            if ek <= sk:
                ek = sk + 1.0
            segs.append(
                RoadSegmentRisk(
                    start_km=sk,
                    end_km=ek,
                    rdi=max(0.0, min(1.0, float(s.get("rdi", 0.0)))),
                    speed_limit_kmh=None if s.get("speed_limit_kmh") in (None, "", 0) else float(s["speed_limit_kmh"]),
                    lat=None if s.get("lat") is None else float(s["lat"]),
                    lon=None if s.get("lon") is None else float(s["lon"]),
                    label=str(s.get("label", "Canlı Kamera Segmenti")),
                )
            )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    res = evaluate_closed_loop_reroute(
        net,
        PROFILES[vehicle_key],
        BODIES[vehicle_key],
        current_soc=current_soc,
        arrival_floor=arrival_floor,
        live_segments=segs,
        base_arrival_soc=base_arr,
        last_reroute_ts=last_ts,
        cooldown_sec=cooldown_sec,
    )
    return jsonify(clean(res))


@app.post("/api/assistant")
def assistant():
    """Türkçe doğal dil sorgusunu niyet + yapısal kısıtlara çevirir (v4 #30 Neuro-Symbolic NLU)."""
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Türkçe sorgu metni boş olamaz."}), 400
    defaults = payload.get("defaults") if isinstance(payload.get("defaults"), dict) else {}
    res = parse_turkish_query(query, defaults=defaults)
    out = res.to_dict()
    out["tool_schema"] = tool_schema()
    return jsonify(clean(out))


@app.post("/api/what-if")
def what_if():
    """Karşı-olgusal 'Ne Olurdu?' (Counterfactual XAI) analizi (4 koridor + 81-il dinamik ağ)."""
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("scenario", ""))
    origin_city = str(payload.get("origin_city", "")).strip()
    dest_city = str(payload.get("dest_city", "")).strip()
    vehicle_key = str(payload.get("vehicle", "orta"))
    if vehicle_key not in PROFILES:
        return jsonify({"error": "Araç profili geçersiz."}), 400
    try:
        soc = float(payload.get("soc", 80))
        floor = float(payload.get("arrival_floor", 15))
        hour = float(payload.get("departure_hour", 9))
        vot = float(payload.get("time_value", 300))
        month = int(payload.get("month", 7))
        road_rdi = float(payload.get("road_rdi", 0.0))
        raw_limit = payload.get("speed_limit_kmh")
        speed_limit = None if raw_limit in (None, "", 0, "0") else float(raw_limit)
        if not 1 <= soc <= 100 or not 0 <= floor <= 60 or not 0 <= hour < 24 or not 1 <= month <= 12 or not 0 <= road_rdi <= 1:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Girdi değerlerinden biri geçersiz."}), 400

    if name in scenario_names():
        net = get_network(name)
        scen_key = name
    elif origin_city and dest_city:
        try:
            net = build_dynamic_network(origin_city, dest_city, use_osrm=False)
            scen_key = net.meta.get("scenario", f"custom:{origin_city}-{dest_city}")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    else:
        return jsonify({"error": "Seçilen rota için ağ verisi bulunamadı."}), 400

    mode = str(payload.get("mode", "balanced"))
    if mode not in MODES:
        mode = "balanced"
    break_profile = str(payload.get("break_profile", "dengeli"))
    if break_profile not in BREAK_PROFILES:
        break_profile = "dengeli"
    waiting_obj, waiting_kind = get_waiting_model(str(payload.get("waiting_model", "ml_nn")))
    r_km = float(net.meta.get("route_km", 500.0))
    dyn_max_stops = max(4, min(10, int(math.ceil(r_km / 170.0)) + 2))
    eps_kw = {"eps_min": 5.0, "eps_try": 25.0, "eps_co2": 2.0} if r_km > 900.0 else {}
    params = Params(arrival_floor=floor, depart_hour=hour, month=month, max_stops=dyn_max_stops, **eps_kw)
    crowd_segs = get_db().active_hazard_segments(scen_key)
    eff_rdi = max(road_rdi, max((s.rdi for s in crowd_segs), default=0.0))
    out = run_what_if(
        net, PROFILES[vehicle_key], soc, waiting_obj, params,
        scenario_name=scen_key, vehicle_key=vehicle_key, vot=vot, mode=mode,
        break_profile=break_profile, road_rdi=eff_rdi, speed_limit_kmh=speed_limit,
    )
    out["waiting_model"] = waiting_kind
    return jsonify(clean(out))


@app.get("/api/provenance")
def provenance():
    """Ortak veri şeması, manifest SHA-256 doğrulaması ve AI arka uç durumu (issue #6)."""
    return jsonify(clean(audit_repository(ROOT)))


@app.get("/api/waiting-profile")
def waiting_profile():
    """Seçilen koridordaki temsili DC istasyon için 24 saatlik bekleme eğrisi (Sentetik vs GBDT vs Sinir Ağı)."""
    scen = str(request.args.get("scenario", ""))
    origin_city = str(request.args.get("origin_city", "")).strip()
    dest_city = str(request.args.get("dest_city", "")).strip()
    if scen in scenario_names():
        net = get_network(scen)
    elif origin_city and dest_city:
        try:
            net = build_dynamic_network(origin_city, dest_city, use_osrm=False)
            scen = net.meta.get("scenario", f"{origin_city} → {dest_city}")
        except ValueError:
            scen = scenario_names()[0]
            net = get_network(scen)
    else:
        scen = scenario_names()[0]
        net = get_network(scen)
    is_weekend = 1 if str(request.args.get("is_weekend", "0")) in ("1", "true", "True") else 0
    dc_stations = [s for s in net.stations if s.dc]
    st = max(dc_stations, key=lambda s: s.power_kw) if dc_stations else net.stations[0]

    syn, _ = get_waiting_model("synthetic")
    gbdt, _ = get_waiting_model("ml_gbdt")
    nn, _ = get_waiting_model("ml_nn")
    old_g_we, old_n_we = gbdt.is_weekend, nn.is_weekend
    gbdt.is_weekend, nn.is_weekend = is_weekend, is_weekend
    try:
        hours = list(range(24))
        nn_q = [nn.quantiles(st, float(h)) for h in hours]
        series = {
            "synthetic": [round(syn.minutes(st, float(h)), 1) for h in hours],
            "ml_gbdt": [round(gbdt.minutes(st, float(h)), 1) for h in hours],
            "ml_nn": [round(q[1], 1) for q in nn_q],
            "ml_nn_q10": [round(q[0], 1) for q in nn_q],
            "ml_nn_q90": [round(q[2], 1) for q in nn_q],
        }
    finally:
        gbdt.is_weekend, nn.is_weekend = old_g_we, old_n_we
    return jsonify(clean({
        "scenario": scen,
        "station_name": st.name,
        "station_power_kw": st.power_kw,
        "is_weekend": bool(is_weekend),
        "hours": hours,
        "series": series,
    }))


@app.get("/health")
def health():
    """Sağlık kontrolü (Docker HEALTHCHECK ve izleme için; Issue #35)."""
    db_stats = get_db().stats()
    return jsonify({"status": "ok", "version": "5.0", "db": db_stats})


@app.get("/api/trips")
def list_trips():
    """SQLite veritabanında kayıtlı son planlanan yolculuk geçmişi."""
    limit = int(request.args.get("limit", 25))
    return jsonify({"trips": clean(get_db().list_trips(limit=limit)), "total": get_db().stats()["trips"]})


@app.get("/api/hazards")
def list_hazards():
    """Kitle kaynaklı (crowdsourced) aktif GPS/km yol hasarı bildirimlerini listeler."""
    scen = request.args.get("scenario")
    return jsonify({"hazards": clean(get_db().list_hazards(scenario=scen, active_only=True))})


@app.post("/api/hazards")
def create_hazard():
    """Dashcam/YOLOv8 ile tespit edilen yol hasarını kalıcı kitle haritasına kaydeder."""
    payload = request.get_json(silent=True) or {}
    scenario = str(payload.get("scenario", "")).strip()
    if not scenario:
        return jsonify({"error": "scenario alanı zorunludur."}), 400
    try:
        rec = get_db().add_hazard(
            scenario=scenario,
            start_km=float(payload["start_km"]),
            end_km=float(payload["end_km"]),
            rdi=float(payload["rdi"]),
            speed_limit_kmh=payload.get("speed_limit_kmh"),
            lat=payload.get("lat"),
            lon=payload.get("lon"),
            damage_classes=str(payload.get("damage_classes", "")),
            label=str(payload.get("label", "Dashcam Hasar Bildirimi")),
            source=str(payload.get("source", "crowdsourced-dashcam")),
            heading=payload.get("heading"),
            confidence=float(payload.get("confidence", 0.75)),
            cluster_radius_m=float(payload.get("cluster_radius_m", 30.0)),
            ttl_days=int(payload.get("ttl_days", 30)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(clean(rec)), 201


@app.get("/api/reviews")
def list_reviews():
    """Kullanıcıların mola sonrası bıraktığı canlı Türkçe yorumları listeler."""
    poi_id = request.args.get("poi_id")
    return jsonify({"reviews": clean(get_db().list_poi_reviews(poi_id=poi_id))})


@app.post("/api/reviews")
def create_review():
    """Mekân yorumunu canlı Türkçe ABSA ile puanlayıp SQLite veritabanına kaydeder."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    poi_id = str(payload.get("poi_id", "")).strip()
    poi_name = str(payload.get("poi_name", poi_id)).strip()
    if not text or not poi_id:
        return jsonify({"error": "poi_id ve text alanları zorunludur."}), 400
    analysis = get_absa_analyzer("auto").analyze(text).to_dict()
    rec = get_db().add_poi_review(
        poi_id=poi_id,
        poi_name=poi_name,
        text=text,
        analysis=analysis,
        scenario=str(payload.get("scenario", "")),
    )
    return jsonify(clean(rec)), 201


@app.get("/openapi.json")
def openapi_spec():
    """YolEnerji v4 OpenAPI 3.0.3 spesifikasyonu (Issue #35)."""
    spec = {
        "openapi": "3.0.3",
        "info": {
            "title": "YolEnerji v4 — Çok Modlu Akıllı EV Yolculuk API",
            "version": "4.2.0",
            "description": "Fiziksel Pareto EV rota optimizasyonu, 81-il dinamik yönlendirme, Türkçe ABSA mola önerisi, YOLOv8 yol algılama, Split-Conformal ML bekleme kestirimi, XAI What-If, Nöro-Sembolik NLU ve kitle kaynaklı SQLite hasar haritası.",
        },
        "paths": {
            "/health": {"get": {"summary": "Servis ve SQLite sağlık durumu"}},
            "/api/config": {"get": {"summary": "Koridorlar, 81 il, 12 EV modeli ve model konfigürasyonu"}},
            "/api/cities": {"get": {"summary": "Türkiye 81 il merkezi koordinat ve rakım kataloğu"}},
            "/api/plan": {"post": {"summary": "4 ana koridorda çok ölçütlü EV rota, mola ve risk planlama"}},
            "/api/plan-custom": {"post": {"summary": "81 il / serbest GPS arası dinamik EV rota planlama (3D eğimli)"}},
            "/api/what-if": {"post": {"summary": "5 karşı-olgusal XAI What-If duyarlılık senaryosu"}},
            "/api/analyze-review": {"post": {"summary": "5 boyutlu Türkçe ABSA yorum analizi"}},
            "/api/detect-road": {"post": {"summary": "Dashcam fotoğrafı yol hasarı (RDI) & hız levhası tespiti"}},
            "/api/detect-road-batch": {"post": {"summary": "Çoklu dashcam karesi GPS/km segment riski çıkarımı"}},
            "/api/detect-road-stream": {"post": {"summary": "Canlı kamera akışı düşük gecikmeli JSON tespit + çoklu kare takipçisi (v5 #46/#47)"}},
            "/api/hazards/lookahead": {"post": {"summary": "GPS + yön konisine göre 100–550 m ilerideki proaktif tehlike uyarısı (v5 #49)"}},
            "/api/closed-loop/evaluate": {"post": {"summary": "Canlı RDI segmentlerine göre dinamik SoC ve yeniden rotalama değerlendirmesi (v5 #50)"}},
            "/api/stations/live-status": {"get": {"summary": "OCPI 2.2.1 uyumlu canlı veya ML-kalibreli istasyon soket müsaitliği"}},
            "/api/assistant": {"post": {"summary": "Nöro-Sembolik Türkçe NLU (niyet + OOD + 81-il/12-EV slot)"}},
            "/api/waiting-profile": {"get": {"summary": "24 saatlik ML bekleme eğrisi + P10/P90 Conformal bantları"}},
            "/api/provenance": {"get": {"summary": "SHA-256 veri manifest bütünlüğü ve AI arka uç denetimi"}},
            "/api/trips": {"get": {"summary": "SQLite geçmiş planlanan yolculuk listesi"}},
            "/api/hazards": {
                "get": {"summary": "Kitle kaynaklı aktif yol hasarı segmentleri"},
                "post": {"summary": "Yeni GPS/km yol hasarı bildirimi kaydet (sonraki rotalara otomatik yansır)"},
            },
            "/api/reviews": {
                "get": {"summary": "Kayıtlı kullanıcı mola yorumları"},
                "post": {"summary": "Yeni mola yorumu ekle ve canlı ABSA puanla"},
            },
        },
    }
    return jsonify(spec)


@app.get("/docs")
def swagger_ui():
    """Etkileşimli Swagger UI API dokümantasyonu (OpenAPI 3.0)."""
    html = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><title>YolEnerji v4 API Dokümantasyonu</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css"></head>
<body><div id="swagger-ui"></div>
<script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>window.onload=()=>SwaggerUIBundle({url:'/openapi.json',dom_id:'#swagger-ui'});</script>
</body></html>"""
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    host = os.environ.get("YOLENERJI_HOST", "127.0.0.1")
    port = int(os.environ.get("YOLENERJI_PORT", "5000"))
    app.run(host=host, port=port, debug=False)
