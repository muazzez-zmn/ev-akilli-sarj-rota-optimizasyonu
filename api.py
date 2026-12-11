"""YolEnerji v4 HTTP API and static web application."""
from __future__ import annotations

import base64
from pathlib import Path
import json
import math

from flask import Flask, jsonify, request, send_from_directory
import numpy as np

from yolenerji.dynamic_route import TURKEY_CITIES, build_dynamic_network, estimate_corridor_temp
from yolenerji.energy import BODIES, EnergyModel
from yolenerji.explain import explain_pareto_choice, run_what_if
from yolenerji.network import DEST, ORIGIN
from yolenerji.nlp_absa import get_absa_analyzer
from yolenerji.nlu_assistant import parse_turkish_query, tool_schema
from yolenerji.planner import MODES, corridor_temperature, plan_trip
from yolenerji.provenance import audit_repository
from yolenerji.recommender import BREAK_PROFILES
from yolenerji.road_risk import RoadConditions, RoadSegmentRisk, apply_road_conditions
from yolenerji.road_vision import SAMPLE_SCENES, get_road_detector, inspect_frames_for_segment
from yolenerji.scenarios import load_network
from yolenerji.search import Params
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import SyntheticHourly
from yolenerji.waiting_ml import GBDTWaitingModel, SequenceMLPWaiting, generate_acn_like_sessions, load_acn_sessions

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB / "assets"), static_url_path="/assets")
NETWORK_DIR = ROOT / "data" / "networks"
_NETWORKS = {}
_ML_WAITING = None
_NN_WAITING = None
_ML_DATA = None
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB güvenli yükleme sınırı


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
    """'synthetic', 'ml_gbdt' veya 'ml_nn' bekleme modelini döndürür (Split-Conformal kalibreli)."""
    global _ML_WAITING, _NN_WAITING
    if kind == "ml_gbdt":
        if _ML_WAITING is None:
            df = _acn_training_data()
            cut = int(len(df) * 0.85)
            _ML_WAITING = GBDTWaitingModel(n_estimators=40, learning_rate=0.10, max_depth=3).fit(df.iloc[:cut]).calibrate_conformal(df.iloc[cut:])
        return _ML_WAITING, "ml_gbdt"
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
            {"id": "ml_gbdt", "label": "ML Gradient Boosting (ACN-Data #9)"},
            {"id": "ml_nn", "label": "ML Zaman Serisi Sinir Ağı (Lag-MLP #9)"},
        ],
        "default_scenario": "ankara-antalya" if "ankara-antalya" in scenarios else (scenarios[0] if scenarios else None),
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
    params = Params(arrival_floor=floor, depart_hour=hour, month=month)
    road_segments = payload.get("road_segments") or []
    result = plan_trip(
        net, PROFILES[vehicle_key], soc, waiting_obj, params,
        vot=vot, how=mode, with_baselines=False, vehicle_key=vehicle_key,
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
        "world": {**result["world"], "month": month, "temp_source": "bölgesel iklim", "waiting_model": waiting_kind, "elevation_3d": True},
        "pareto": records(result["pareto"]),
        "stops": stops,
        "stop_recommendations": result.get("stop_recommendations", []),
        "road_markers": result.get("road_markers", []),
        "explanation": explain_pareto_choice(result, mode),
        "path": result["path"],
        "route_geometry": net.meta.get("route_geometry"),
        "stations": stations,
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
    road_segments = payload.get("road_segments") or []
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


@app.post("/api/analyze-review")
def analyze_review():
    """Türkçe mola/mekân yorumunu 5 boyutta ABSA ile analiz eder (v4 #23, #27)."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Analiz edilecek Türkçe yorum metni boş olamaz."}), 400
    backend = str(payload.get("backend", "lexicon"))
    if backend not in ("lexicon", "auto", "berturk"):
        backend = "lexicon"
    try:
        analyzer = get_absa_analyzer(backend)
    except ImportError as exc:
        return jsonify({"error": str(exc)}), 400
    res = analyzer.analyze(text)
    return jsonify(clean(res.to_dict()))


@app.post("/api/detect-road")
def detect_road():
    """Dashcam görüntüsü veya örnek sahnede yol hasarı + trafik işareti tespiti yapar (v4 #25–#27)."""
    backend = "heuristic"
    scenario = "istanbul-ankara"
    vehicle_key = "orta"
    sample_id = None
    image_bytes = None

    if request.files and "file" in request.files:
        f = request.files["file"]
        image_bytes = f.read()
        scenario = str(request.form.get("scenario", scenario))
        vehicle_key = str(request.form.get("vehicle", vehicle_key))
        backend = str(request.form.get("backend", backend))
    else:
        payload = request.get_json(silent=True) or {}
        sample_id = payload.get("sample_id")
        scenario = str(payload.get("scenario", scenario))
        vehicle_key = str(payload.get("vehicle", vehicle_key))
        backend = str(payload.get("backend", backend))
        b64 = payload.get("image_base64")
        if b64:
            raw = str(b64).split(",", 1)[-1]
            try:
                image_bytes = base64.b64decode(raw)
            except ValueError:
                return jsonify({"error": "Geçersiz base64 görüntü verisi."}), 400

    if backend not in ("heuristic", "auto", "yolo"):
        backend = "heuristic"
    try:
        detector = get_road_detector(backend)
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
    if scenario in scenario_names() and vehicle_key in PROFILES:
        net = get_network(scenario)
        veh = PROFILES[vehicle_key]
        body = BODIES[vehicle_key]
        base_em = EnergyModel(net, veh, body)
        rc = RoadConditions(rdi=inspection.rdi, speed_limit_kmh=inspection.detected_speed_limit_kmh, affected_share=0.50)
        mod_net = apply_road_conditions(net, rc)
        mod_em = EnergyModel(mod_net, veh, body, road_conditions=rc)
        base_kwh = float(base_em.kwh[ORIGIN, DEST])
        mod_kwh = float(mod_em.kwh[ORIGIN, DEST])
        base_min = float(net.minutes[ORIGIN, DEST])
        mod_min = float(mod_net.minutes[ORIGIN, DEST])
        physics_impact = {
            "scenario": scenario,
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

    backend = str(payload.get("backend", "heuristic"))
    if backend not in ("heuristic", "auto", "yolo"):
        backend = "heuristic"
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
    """Karşı-olgusal 'Ne Olurdu?' (Counterfactual XAI) analizi (issue #10, #12)."""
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
        month = int(payload.get("month", 7))
        road_rdi = float(payload.get("road_rdi", 0.0))
        raw_limit = payload.get("speed_limit_kmh")
        speed_limit = None if raw_limit in (None, "", 0, "0") else float(raw_limit)
        if not 1 <= soc <= 100 or not 0 <= floor <= 60 or not 0 <= hour < 24 or not 1 <= month <= 12 or not 0 <= road_rdi <= 1:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Girdi değerlerinden biri geçersiz."}), 400

    mode = str(payload.get("mode", "balanced"))
    if mode not in MODES:
        mode = "balanced"
    break_profile = str(payload.get("break_profile", "dengeli"))
    if break_profile not in BREAK_PROFILES:
        break_profile = "dengeli"
    waiting_obj, waiting_kind = get_waiting_model(str(payload.get("waiting_model", "ml_nn")))
    net = get_network(name)
    params = Params(arrival_floor=floor, depart_hour=hour, month=month)
    out = run_what_if(
        net, PROFILES[vehicle_key], soc, waiting_obj, params,
        scenario_name=name, vehicle_key=vehicle_key, vot=vot, mode=mode,
        break_profile=break_profile, road_rdi=road_rdi, speed_limit_kmh=speed_limit,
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
    if scen not in scenario_names():
        scen = scenario_names()[0]
    is_weekend = 1 if str(request.args.get("is_weekend", "0")) in ("1", "true", "True") else 0
    net = get_network(scen)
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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
