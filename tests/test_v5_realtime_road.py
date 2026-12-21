"""v5 Gerçek Zamanlı Aktif Kamera, Çoklu Kare Takip, HUD, GPS Kümeleme & Kapalı-Döngü Testleri (Issues #46–#51)."""
from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from PIL import Image, ImageDraw  # type: ignore
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import api as yolenerji_api  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
from yolenerji.db import YolEnerjiDB  # noqa: E402
from yolenerji.energy import BODIES  # noqa: E402
from yolenerji.network import synthetic_corridor  # noqa: E402
from yolenerji.road_risk import RoadSegmentRisk  # noqa: E402
from yolenerji.road_tracker import (  # noqa: E402
    RoadHazardTracker,
    RoadROI,
    RollingSegmentMonitor,
    SpeedLimitConsensus,
    assess_frame_quality,
    compute_priority_score,
    estimate_distance_zone,
    evaluate_closed_loop_reroute,
    find_lookahead_hazards,
    haversine_m,
    project_gps_to_route,
)
from yolenerji.road_vision import Detection, HeuristicRoadDetector, YOLORoadDetector  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402


def _make_pothole_jpeg() -> bytes:
    img = Image.new("RGB", (320, 200), (140, 144, 148))
    draw = ImageDraw.Draw(img)
    for x in range(80, 230, 42):
        draw.ellipse([x, 125, x + 32, 172], fill=(12, 12, 15), outline=(245, 245, 245), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class TrackerAndROITests(unittest.TestCase):
    """Issue #47: Yamuk ROI, N-of-M takipçi, tekilleştirme, mesafe bölgesi & hız levhası konsensüsü."""

    def test_trapezoid_roi_filters_sidewalk_and_accepts_ego_lane(self):
        roi = RoadROI()
        ego_box = (0.38, 0.70, 0.56, 0.86)
        side_box = (0.01, 0.68, 0.05, 0.76)
        sky_box = (0.45, 0.15, 0.55, 0.28)
        self.assertTrue(roi.contains_bbox(ego_box))
        self.assertFalse(roi.contains_bbox(side_box))
        self.assertFalse(roi.contains_bbox(sky_box))

    def test_distance_zone_and_priority_ordering(self):
        near_zone, near_m = estimate_distance_zone((0.40, 0.74, 0.55, 0.88))
        mid_zone, mid_m = estimate_distance_zone((0.42, 0.60, 0.54, 0.70))
        far_zone, far_m = estimate_distance_zone((0.44, 0.48, 0.52, 0.56))
        self.assertEqual(near_zone, "kritik")
        self.assertEqual(mid_zone, "orta")
        self.assertEqual(far_zone, "uzak")
        self.assertLess(near_m, mid_m)
        self.assertLess(mid_m, far_m)

        d40 = Detection("damage", "D40", "Çukur", 0.90, (0.40, 0.74, 0.55, 0.88))
        d00 = Detection("damage", "D00", "Boyuna Çatlak", 0.90, (0.40, 0.74, 0.55, 0.88))
        self.assertGreater(
            compute_priority_score(d40, True, "kritik"),
            compute_priority_score(d00, True, "kritik"),
        )
        self.assertGreater(
            compute_priority_score(d40, True, "kritik"),
            compute_priority_score(d40, False, "kritik"),
        )

    def test_n_of_m_tracker_rejects_single_frame_noise_and_deduplicates_confirmed(self):
        tr = RoadHazardTracker(roi=RoadROI(), min_hits=3, window_size=5, cooldown_sec=4.0)
        # Tek karelik sahte tespit -> 4 boş kare sonrası iz düşmeli ve hiç uyarı üretmemeli
        noise = [Detection("damage", "D40", "Çukur (Pothole)", 0.82, (0.42, 0.70, 0.54, 0.82))]
        out1 = tr.update(noise, timestamp_sec=0.0)
        self.assertEqual(out1["new_alerts"], [])
        for k in range(1, 5):
            self.assertEqual(tr.update([], timestamp_sec=k * 0.1)["new_alerts"], [])

        # Gerçek çukur 5 ardışık karede yaklaşıyor -> 3. karede TAM 1 kez uyarı, sonrasında 0 tekrar
        alerts_total = 0
        for i in range(6):
            y1 = 0.65 + i * 0.02
            real = [Detection("damage", "D40", "Çukur (Pothole)", 0.91, (0.42, y1, 0.56, y1 + 0.12))]
            res = tr.update(real, timestamp_sec=1.0 + i * 0.1)
            alerts_total += len(res["new_alerts"])
            if i == 2:
                self.assertEqual(len(res["new_alerts"]), 1)
                self.assertEqual(res["new_alerts"][0]["code"], "D40")
        self.assertEqual(alerts_total, 1)

    def test_speed_limit_temporal_consensus(self):
        sc = SpeedLimitConsensus(window=5, min_votes=2)
        self.assertIsNone(sc.update(80.0))  # 1 oy yetmez
        self.assertEqual(sc.update(80.0), 80.0)  # 2 oyla onaylanır
        self.assertEqual(sc.update(50.0), 80.0)  # tek karelik 50 gürültüsü bozmaz


class VisibilityAndStreamingTests(unittest.TestCase):
    """Issues #46 & #51: annotate=False kompakt akış, varsayılan yolov8s ve düşük görüş algılama."""

    @unittest.skipUnless(HAS_PIL, "Pillow kurulu değil (yalnız core CI)")
    def test_yolo_default_repo_is_yolov8s_and_heuristic_no_annotate(self):
        self.assertIn("yolov8s", YOLORoadDetector.RDD_REPO)
        det = HeuristicRoadDetector()
        raw = _make_pothole_jpeg()
        res = det.inspect_image_bytes(raw, annotate=False)
        self.assertIsNone(res.annotated_png_b64)
        self.assertGreater(res.rdi, 0.2)

    def test_assess_frame_quality_detects_night_blur_and_normal(self):
        dark = np.full((100, 160), 18.0)
        self.assertEqual(assess_frame_quality(dark)["condition"], "low_light")
        self.assertTrue(assess_frame_quality(dark)["degraded_visibility"])

        flat_blur = np.full((100, 160), 120.0)
        self.assertEqual(assess_frame_quality(flat_blur)["condition"], "blurry")
        self.assertTrue(assess_frame_quality(flat_blur)["degraded_visibility"])

        rng = np.random.default_rng(7)
        sharp = rng.uniform(70.0, 180.0, size=(100, 160))
        self.assertEqual(assess_frame_quality(sharp)["condition"], "normal")
        self.assertFalse(assess_frame_quality(sharp)["degraded_visibility"])


class GPSClusteringAndClosedLoopTests(unittest.TestCase):
    """Issues #49 & #50: 25m SQLite kümeleme, TTL, GPS map-matching, look-ahead ve kapalı-döngü SoC."""

    def test_db_spatial_clustering_and_ttl_expiration(self):
        with tempfile.TemporaryDirectory() as td:
            db = YolEnerjiDB(Path(td) / "test.db")
            r1 = db.add_hazard(
                scenario="istanbul-ankara", start_km=180.0, end_km=182.0, rdi=0.65,
                lat=40.73000, lon=31.60000, damage_classes="D40", label="Bolu Çukur", heading=90.0,
            )
            self.assertFalse(r1["clustered"])
            self.assertEqual(r1["report_count"], 1)

            # 12 metre öteden aynı yönde ikinci bildirim -> aynı kümede birleşmeli
            r2 = db.add_hazard(
                scenario="istanbul-ankara", start_km=180.1, end_km=182.1, rdi=0.85,
                lat=40.73005, lon=31.60010, damage_classes="D20", label="Bolu Çukur", heading=95.0,
            )
            self.assertTrue(r2["clustered"])
            self.assertEqual(r2["id"], r1["id"])
            self.assertEqual(r2["report_count"], 2)
            self.assertGreater(r2["confidence"], r1["confidence"])
            self.assertIn("D40", r2["damage_classes"])
            self.assertIn("D20", r2["damage_classes"])
            self.assertEqual(len(db.list_hazards(scenario="istanbul-ankara")), 1)

            # Gelecek bir tarihle TTL süresi dolduğunda pasife alınmalı
            expired = db.expire_stale_hazards(now_iso="2099-01-01T00:00:00+00:00")
            self.assertEqual(expired, 1)
            self.assertEqual(len(db.list_hazards(scenario="istanbul-ankara")), 0)

    def test_gps_map_matching_and_proactive_lookahead(self):
        geom = [[40.70, 31.00], [40.70, 31.10], [40.70, 31.20]]
        matched = project_gps_to_route(40.7001, 31.10, geom, total_route_km=20.0)
        self.assertAlmostEqual(matched["matched_km"], 10.0, delta=0.5)
        self.assertLess(matched["lateral_error_m"], 25.0)

        # Aracın doğusunda (heading=90°) ~300 m ileride kayıtlı hasar
        hazards = [{
            "id": 10, "label": "Derin Çukur", "rdi": 0.78, "lat": 40.70, "lon": 31.1035,
            "start_km": 10.3, "end_km": 11.0, "report_count": 3, "confidence": 0.91,
        }]
        self.assertGreater(haversine_m(40.70, 31.10, 40.70, 31.1035), 200.0)
        upcoming_east = find_lookahead_hazards(hazards, lat=40.70, lon=31.10, heading=90.0)
        self.assertEqual(len(upcoming_east), 1)
        self.assertIn("metre ileride", upcoming_east[0]["message_tr"])

        # Ters yönde (batıya, heading=270°) giderken uyarı vermemeli
        upcoming_west = find_lookahead_hazards(hazards, lat=40.70, lon=31.10, heading=270.0)
        self.assertEqual(len(upcoming_west), 0)

    def test_rolling_monitor_and_closed_loop_reroute_hysteresis(self):
        mon = RollingSegmentMonitor(window_samples=10, min_rdi_trigger=0.30)
        for v in (0.45, 0.60, 0.72, 0.68):
            st = mon.push(v, speed_limit_kmh=70.0)
        self.assertTrue(st["exceeds_threshold"])
        self.assertEqual(st["speed_limit_kmh"], 70.0)

        net = synthetic_corridor(350, 8, seed=3)
        seg = RoadSegmentRisk(start_km=40.0, end_km=260.0, rdi=0.80, speed_limit_kmh=70.0, label="Ağır Bozuk Kesim")
        ev = evaluate_closed_loop_reroute(
            net, PROFILES["orta"], BODIES["orta"],
            current_soc=65.0, arrival_floor=15.0, live_segments=[seg],
            base_arrival_soc=16.0, last_reroute_ts=None, now_ts=100.0,
        )
        self.assertTrue(ev["reroute_recommended"])
        self.assertGreater(ev["delta_drive_min"], 0.0)

        # Cooldown (60 sn) içindeyken tekrar önermemeli (histerezis)
        ev_cd = evaluate_closed_loop_reroute(
            net, PROFILES["orta"], BODIES["orta"],
            current_soc=65.0, arrival_floor=15.0, live_segments=[seg],
            base_arrival_soc=16.0, last_reroute_ts=80.0, now_ts=100.0, cooldown_sec=60.0,
        )
        self.assertFalse(ev_cd["reroute_recommended"])
        self.assertTrue(ev_cd["cooldown_active"])


@unittest.skipUnless(HAS_FLASK and HAS_PIL, "Flask/Pillow kurulu değil (yalnız core CI)")
class V5RealtimeAPITests(unittest.TestCase):
    """v5 Streaming, Look-Ahead, Closed-Loop API ve HUD HTML sözleşme testleri."""

    def setUp(self):
        self.client = yolenerji_api.app.test_client()

    def test_detect_road_stream_compact_json_without_png(self):
        raw = _make_pothole_jpeg()
        r = self.client.post(
            "/api/detect-road-stream?backend=heuristic&session_id=utest1&reset=1",
            data=raw,
            content_type="image/jpeg",
        )
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertNotIn("annotated_image", d)
        self.assertIn("tracker", d)
        self.assertIn("quality", d)
        self.assertIn("inference_ms", d)
        self.assertGreaterEqual(len(d["detections"]), 1)

    def test_lookahead_and_closed_loop_endpoints(self):
        r_la = self.client.post("/api/hazards/lookahead", json={
            "scenario": "istanbul-ankara", "lat": 40.73, "lon": 31.60, "heading": 90.0, "current_km": 180.0,
        })
        self.assertEqual(r_la.status_code, 200)
        self.assertIn("upcoming_hazards", r_la.get_json())

        r_cl = self.client.post("/api/closed-loop/evaluate", json={
            "scenario": "istanbul-ankara",
            "vehicle": "togg_t10x_v2",
            "soc": 70,
            "arrival_floor": 15,
            "base_arrival_soc": 16.0,
            "live_segments": [{"start_km": 80, "end_km": 220, "rdi": 0.78, "speed_limit_kmh": 70}],
        })
        self.assertEqual(r_cl.status_code, 200)
        d = r_cl.get_json()
        self.assertIn("reroute_recommended", d)
        self.assertIn("delta_kwh", d)

    def test_web_hud_and_realtime_js_served(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        html = r_idx.data.decode("utf-8")
        self.assertIn("dashcam-hud", html)
        self.assertIn("realtime_dashcam.js", html)
        self.assertIn("live-start-btn", html)

        r_js = self.client.get("/assets/realtime_dashcam.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn(b"speechSynthesis", r_js.data)

    def test_pwa_manifest_and_service_worker_endpoints(self):
        r_m = self.client.get("/manifest.json")
        self.assertEqual(r_m.status_code, 200)
        mf = r_m.get_json()
        self.assertEqual(mf["display"], "standalone")
        r_sw = self.client.get("/sw.js")
        self.assertEqual(r_sw.status_code, 200)
        self.assertIn(b"CACHE_NAME", r_sw.data)

    def test_ocpi_live_station_status_endpoint(self):
        r = self.client.get("/api/stations/live-status?scenario=istanbul-ankara&hour=18")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["protocol"], "OCPI-2.2.1")
        self.assertGreater(d["station_count"], 0)
        self.assertIn(d["stations"][0]["status"], ("AVAILABLE", "CHARGING", "OUTOFORDER"))


if __name__ == "__main__":
    unittest.main()
