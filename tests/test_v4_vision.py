"""v4 #25, #26 ve #27 birim ve API entegrasyon testleri: YOLO algılama, fizik köprüsü ve Flask API."""
import io
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.energy import BODIES, EnergyModel, V_REF_KMH  # noqa: E402
from yolenerji.network import DEST, ORIGIN, Network, synthetic_corridor  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.road_risk import RoadConditions, apply_road_conditions, corridor_risk_markers  # noqa: E402
from yolenerji.road_vision import (  # noqa: E402
    Detection,
    HeuristicRoadDetector,
    SAMPLE_SCENES,
    compute_rdi,
    extract_speed_limit,
    get_road_detector,
)
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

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


def flat_two_node(km=100.0, kmh=V_REF_KMH):
    m = np.array([[0.0, km], [km, 0.0]])
    t = m / kmh * 60.0
    return Network((40.7, 31.0), (40.7, 32.0), [], m, t, meta={"elev_m": [0.0, 0.0]})


class RoadVisionTests(unittest.TestCase):
    def test_rdi_severity_ordering_and_bounds(self):
        self.assertEqual(compute_rdi([]), 0.0)
        crack = [Detection("damage", "D00", "Boyuna Çatlak", 0.85, (0.2, 0.6, 0.4, 0.7))]
        pothole = [Detection("damage", "D40", "Çukur", 0.85, (0.2, 0.6, 0.4, 0.7))]
        heavy = pothole * 4
        self.assertGreater(compute_rdi(pothole), compute_rdi(crack))
        self.assertGreater(compute_rdi(heavy), compute_rdi(pothole))
        self.assertLessEqual(compute_rdi(heavy), 1.0)

    def test_extract_speed_limit_picks_most_restrictive(self):
        dets = [
            Detection("sign", "speed_110", "Azami Hız 110 km/s", 0.9, (0.7, 0.2, 0.8, 0.3)),
            Detection("sign", "speed_70", "Azami Hız 70 km/s", 0.88, (0.8, 0.2, 0.9, 0.3)),
            Detection("sign", "road_work", "Yol Çalışması", 0.8, (0.1, 0.2, 0.2, 0.3)),
        ]
        self.assertEqual(extract_speed_limit(dets), 70.0)
        self.assertIsNone(extract_speed_limit([dets[2]]))

    def test_sample_scenes_ordering_and_contract(self):
        det = get_road_detector("heuristic")
        clean = det.inspect_sample("clean_highway")
        bolu = det.inspect_sample("bolu_cracks")
        toros = det.inspect_sample("toros_potholes")
        self.assertEqual(clean.rdi, 0.0)
        self.assertEqual(clean.detected_speed_limit_kmh, 120.0)
        self.assertGreater(bolu.rdi, clean.rdi)
        self.assertGreater(toros.rdi, bolu.rdi)
        self.assertEqual(toros.risk_level, "yüksek")
        self.assertEqual(toros.detected_speed_limit_kmh, 70.0)
        self.assertEqual(len(SAMPLE_SCENES), 3)
        if HAS_PIL:
            self.assertIsNotNone(toros.annotated_png_b64)
            self.assertTrue(len(toros.annotated_png_b64) > 200)

    @unittest.skipUnless(HAS_PIL, "Pillow kurulu değil")
    def test_image_bytes_heuristic_detects_high_contrast_road_damage(self):
        # Düz temiz asfalt vs yüksek kontrastlı çukurlu görüntü
        clean_img = Image.new("RGB", (320, 200), (110, 114, 118))
        buf_c = io.BytesIO()
        clean_img.save(buf_c, format="PNG")

        rough_img = Image.new("RGB", (320, 200), (140, 144, 148))
        draw = ImageDraw.Draw(rough_img)
        for x in range(40, 270, 35):
            draw.ellipse([x, 120, x + 28, 170], fill=(15, 15, 18), outline=(240, 240, 240), width=3)
        buf_r = io.BytesIO()
        rough_img.save(buf_r, format="PNG")

        det = HeuristicRoadDetector()
        res_c = det.inspect_image_bytes(buf_c.getvalue())
        res_r = det.inspect_image_bytes(buf_r.getvalue())
        self.assertEqual(res_c.rdi, 0.0)
        self.assertGreater(res_r.rdi, 0.25)
        self.assertIsNotNone(res_r.annotated_png_b64)


class RoadRiskPhysicsTests(unittest.TestCase):
    def test_neutral_road_conditions_match_v3_exactly(self):
        net = flat_two_node(120.0, 110.0)
        v, b = PROFILES["orta"], BODIES["orta"]
        base = EnergyModel(net, v, b, temp_c=10.0)
        rc = RoadConditions(rdi=0.0, speed_limit_kmh=None)
        mod = EnergyModel(apply_road_conditions(net, rc), v, b, temp_c=10.0, road_conditions=rc)
        self.assertAlmostEqual(base.kwh[ORIGIN, DEST], mod.kwh[ORIGIN, DEST], places=12)

    def test_road_damage_increases_crr_energy_and_drive_time(self):
        net = flat_two_node(100.0, 90.0)
        v, b = PROFILES["orta"], BODIES["orta"]
        # Aynı hızda yalnız yuvarlanma direnci artışı -> tüketim kesinlikle artar
        rc_crr_only = RoadConditions(rdi=0.8, speed_limit_kmh=None, affected_share=1.0, beta_speed=0.0)
        base = EnergyModel(net, v, b)
        mod = EnergyModel(net, v, b, road_conditions=rc_crr_only)
        self.assertGreater(rc_crr_only.crr_multiplier(), 1.3)
        self.assertGreater(mod.kwh[ORIGIN, DEST], base.kwh[ORIGIN, DEST])

        # Hız sınırı levhası ve hasar yavaşlaması sürüş süresini artırır
        rc_slow = RoadConditions(rdi=0.6, speed_limit_kmh=70.0, affected_share=0.5)
        slow_net = apply_road_conditions(net, rc_slow)
        self.assertGreater(slow_net.minutes[ORIGIN, DEST], net.minutes[ORIGIN, DEST])

    def test_corridor_risk_markers_and_planner_integration(self):
        net = synthetic_corridor(400, 10, seed=2)
        self.assertEqual(corridor_risk_markers(net, RoadConditions()), [])
        rc = RoadConditions(rdi=0.7, speed_limit_kmh=70.0)
        markers = corridor_risk_markers(net, rc)
        self.assertGreaterEqual(len(markers), 1)
        self.assertEqual(markers[0]["severity"], "yüksek")

        plain = plan_trip(net, PROFILES["orta"], 60.0, SyntheticHourly(), Params(depart_hour=9.0),
                          with_baselines=False, vehicle_key="orta", mc_n=10)
        rough = plan_trip(net, PROFILES["orta"], 60.0, SyntheticHourly(), Params(depart_hour=9.0),
                          with_baselines=False, vehicle_key="orta", mc_n=10, road_rdi=0.75, speed_limit_kmh=70.0)
        self.assertTrue(plain["feasible"] and rough["feasible"])
        self.assertGreater(rough["chosen"]["drive_min"], plain["chosen"]["drive_min"])
        self.assertGreater(rough["world"]["crr_multiplier"], 1.1)
        self.assertGreaterEqual(len(rough["road_markers"]), 1)


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil (yalnız core CI)")
class MultimodalAPITests(unittest.TestCase):
    def setUp(self):
        self.client = yolenerji_api.app.test_client()

    def test_index_and_config_endpoints(self):
        with self.client.get("/") as r_idx:
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("Yörünge".encode("utf-8"), r_idx.data)

        r_cfg = self.client.get("/api/config")
        self.assertEqual(r_cfg.status_code, 200)
        cfg = r_cfg.get_json()
        self.assertIn("comfort", cfg["modes"])
        self.assertGreaterEqual(len(cfg["break_profiles"]), 5)
        self.assertEqual(len(cfg["sample_road_scenes"]), 3)

    def test_analyze_review_endpoint(self):
        r_bad = self.client.post("/api/analyze-review", json={"text": "   "})
        self.assertEqual(r_bad.status_code, 400)

        r = self.client.post("/api/analyze-review", json={
            "text": "Kahvesi çok güzeldi ama tuvaletler kirli ve fiyatlar pahalı."
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["aspects"]["yemek_kahve"]["polarity"], "positive")
        self.assertEqual(d["aspects"]["temizlik"]["polarity"], "negative")
        self.assertEqual(d["aspects"]["fiyat"]["polarity"], "negative")

    def test_detect_road_sample_and_upload_endpoints(self):
        r = self.client.post("/api/detect-road", json={
            "sample_id": "toros_potholes",
            "scenario": "ankara-antalya",
            "vehicle": "orta",
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["risk_level"], "yüksek")
        self.assertEqual(d["detected_speed_limit_kmh"], 70.0)
        self.assertIsNotNone(d["physics_impact"])
        self.assertGreater(d["physics_impact"]["delta_drive_min"], 0.0)

        if HAS_PIL:
            img = Image.new("RGB", (240, 160), (130, 130, 130))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            r_up = self.client.post(
                "/api/detect-road",
                data={"file": (buf, "dashcam.png"), "scenario": "istanbul-ankara", "vehicle": "orta"},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_up.status_code, 200)
            self.assertIn("rdi", r_up.get_json())

    def test_plan_endpoint_with_comfort_and_road_risk(self):
        r = self.client.post("/api/plan", json={
            "scenario": "ankara-antalya",
            "vehicle": "orta",
            "soc": 80,
            "arrival_floor": 15,
            "departure_hour": 12.0,
            "month": 7,
            "time_value": 300,
            "mode": "comfort",
            "break_profile": "yemek_kahve",
            "road_rdi": 0.6,
            "speed_limit_kmh": 80,
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d["feasible"])
        self.assertEqual(d["world"]["break_profile"], "yemek_kahve")
        self.assertAlmostEqual(d["world"]["road_rdi"], 0.6, places=2)
        self.assertEqual(d["world"]["speed_limit_kmh"], 80.0)
        self.assertGreaterEqual(len(d["road_markers"]), 1)
        self.assertEqual(len(d["stop_recommendations"]), d["chosen"]["stops"])

    def test_detect_road_rejects_corrupt_image_with_400(self):
        buf = io.BytesIO(b"bu bir gecerli goruntu dosyasi degildir")
        r = self.client.post(
            "/api/detect-road",
            data={"file": (buf, "bozuk.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.get_json())

    def test_plan_endpoint_supports_ml_gbdt_waiting_model(self):
        cfg = self.client.get("/api/config").get_json()
        self.assertIn("ml_gbdt", [m["id"] for m in cfg["waiting_models"]])

        r = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara",
            "vehicle": "orta",
            "soc": 75,
            "departure_hour": 18.0,
            "month": 7,
            "mode": "balanced",
            "waiting_model": "ml_gbdt",
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d["feasible"])
        self.assertEqual(d["world"]["waiting_model"], "ml_gbdt")
        self.assertGreaterEqual(d["chosen"]["wait_min"], 0.0)

    def test_gps_segment_risk_and_batch_detection_endpoint(self):
        import base64
        from PIL import Image
        from yolenerji.network import synthetic_corridor
        from yolenerji.road_risk import RoadConditions, RoadSegmentRisk, apply_road_conditions, corridor_risk_markers
        from yolenerji.energy import BODIES, EnergyModel
        from yolenerji.vehicle import PROFILES

        # 1) GPS / km-segment bazlı risk yalnızca örtüşen kenarları etkilemeli, temiz kesimleri değiştirmemeli
        net = synthetic_corridor(400, 6, seed=5)
        seg = RoadSegmentRisk(start_km=150.0, end_km=220.0, rdi=0.75, speed_limit_kmh=70.0, lat=40.72, lon=31.46, label="Bolu Geçidi")
        rc = RoadConditions(segments=(seg,))
        crr_mat = rc.crr_multiplier_matrix(net)
        self.assertEqual(crr_mat.shape, (net.n, net.n))
        # İlk kısa kenar (0..~60 km) [150, 220] ile örtüşmediğinden crr_mult == 1.0 olmalı
        early_st = min(range(2, net.n), key=lambda i: net.km[0, i])
        self.assertAlmostEqual(float(crr_mat[0, early_st]), 1.0, places=6)
        # Direkt kenar (0..400 km) örtüştüğünden crr_mult > 1.0 ve süre artmış olmalı
        self.assertGreater(float(crr_mat[0, 1]), 1.0)
        mod_net = apply_road_conditions(net, rc)
        self.assertGreater(float(mod_net.minutes[0, 1]), float(net.minutes[0, 1]))
        markers = corridor_risk_markers(net, rc)
        self.assertEqual(len(markers), 1)
        self.assertAlmostEqual(markers[0]["lat"], 40.72, places=2)
        self.assertIn("150–220 km", markers[0]["label"])

        # 2) Çoklu kare (batch) API testi
        imgs_b64 = []
        for tone in (120, 80):
            im = Image.new("RGB", (120, 80), (tone, tone, tone))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            imgs_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        r = self.client.post("/api/detect-road-batch", json={
            "frames_base64": imgs_b64,
            "start_km": 140,
            "end_km": 185,
            "lat": 40.72,
            "lon": 31.46,
            "label": "Bolu Dağı",
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["frame_count"], 2)
        self.assertEqual(d["segment"]["start_km"], 140.0)
        self.assertEqual(d["segment"]["end_km"], 185.0)

        # 3) /api/plan segment bazlı road_segments parametresini kabul etmeli
        r_plan = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara",
            "vehicle": "orta",
            "soc": 80,
            "departure_hour": 10.0,
            "month": 7,
            "road_segments": [d["segment"]],
        })
        self.assertEqual(r_plan.status_code, 200)
        self.assertTrue(r_plan.get_json()["feasible"])


if __name__ == "__main__":
    unittest.main()
