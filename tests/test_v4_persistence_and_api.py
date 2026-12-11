"""Issue #35 birim & uçtan uca entegrasyon testleri: SQLite, kitle kaynaklı yol hasarı, OpenAPI/Swagger, modüler UI."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.db import YolEnerjiDB  # noqa: E402

try:
    import api as yolapi  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False


class SQLitePersistenceTests(unittest.TestCase):
    def test_db_persists_trips_hazards_and_reviews_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "test.db"
            db = YolEnerjiDB(db_file)
            tid = db.log_trip("istanbul-ankara", "İstanbul", "Ankara", "togg_t10x_v2", "balanced",
                              {"total_min": 310.0, "cost_try": 820.0, "co2_kg": 18.4, "stops": 1, "break_quality": 0.81})
            self.assertGreater(tid, 0)

            h = db.add_hazard("istanbul-ankara", 140.0, 185.0, 0.72, speed_limit_kmh=70.0, lat=40.72, lon=31.46, label="Bolu Çukur")
            self.assertEqual(h["scenario"], "istanbul-ankara")

            rv = db.add_poi_review("OSM-1", "Bolu Kafe", "Kahve harika, tuvalet temiz.", {"overall_score": 0.88, "overall_polarity": "positive", "aspects": {}})
            self.assertEqual(rv["poi_id"], "OSM-1")

            # Yeniden açılışta kalıcılık doğrulanmalı
            db2 = YolEnerjiDB(db_file)
            self.assertEqual(db2.stats(), {"trips": 1, "active_hazards": 1, "poi_reviews": 1})
            segs = db2.active_hazard_segments("istanbul-ankara")
            self.assertEqual(len(segs), 1)
            self.assertAlmostEqual(segs[0].rdi, 0.72, places=2)
            self.assertTrue(db2.deactivate_hazard(h["id"]))
            self.assertEqual(len(db2.active_hazard_segments("istanbul-ankara")), 0)


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil")
class PersistenceAndSwaggerAPITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = yolapi._DB
        yolapi._DB = YolEnerjiDB(Path(self._tmp.name) / "api_test.db")
        self.client = yolapi.app.test_client()

    def tearDown(self):
        yolapi._DB = self._orig_db
        self._tmp.cleanup()

    def test_crowdsourced_hazard_affects_next_plan_and_logs_trip(self):
        # 1) Baz plan (hasar yok)
        r0 = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara", "vehicle": "togg_t10x_v2",
            "soc": 80, "departure_hour": 10.0, "month": 7, "mode": "balanced",
        })
        self.assertEqual(r0.status_code, 200)
        d0 = r0.get_json()
        self.assertEqual(len(d0["road_markers"]), 0)

        # 2) Bir sürücü Bolu geçidinde ağır çukur + 70 km/s hız sınırı bildirir
        rh = self.client.post("/api/hazards", json={
            "scenario": "istanbul-ankara", "start_km": 120, "end_km": 220,
            "rdi": 0.80, "speed_limit_kmh": 70, "lat": 40.72, "lon": 31.46,
            "damage_classes": "D40,D20", "label": "Bolu Dağı Çukur Bildirimi",
        })
        self.assertEqual(rh.status_code, 201)

        # 3) Sonraki sürücünün /api/plan çağrısı kitle kaynaklı hasarı otomatik alır!
        r1 = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara", "vehicle": "togg_t10x_v2",
            "soc": 80, "departure_hour": 10.0, "month": 7, "mode": "balanced",
        })
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertGreaterEqual(len(d1["road_markers"]), 1)
        self.assertGreater(d1["chosen"]["drive_min"], d0["chosen"]["drive_min"])

        # 4) Geçmiş yolculuklar SQLite'ta kayıtlı olmalı
        rt = self.client.get("/api/trips")
        self.assertEqual(rt.status_code, 200)
        self.assertEqual(len(rt.get_json()["trips"]), 2)

    def test_reviews_health_openapi_docs_and_modular_assets(self):
        rr = self.client.post("/api/reviews", json={
            "poi_id": "OSM-POI-1", "poi_name": "Bolu Dinlenme",
            "scenario": "istanbul-ankara", "text": "Kahvesi çok taze ve tuvaletler tertemizdi.",
        })
        self.assertEqual(rr.status_code, 201)
        self.assertEqual(rr.get_json()["overall_polarity"], "positive")

        rh = self.client.get("/health")
        self.assertEqual(rh.status_code, 200)
        self.assertEqual(rh.get_json()["status"], "ok")

        ro = self.client.get("/openapi.json")
        self.assertEqual(ro.status_code, 200)
        self.assertEqual(ro.get_json()["openapi"], "3.0.3")
        self.assertIn("/api/hazards", ro.get_json()["paths"])

        rd = self.client.get("/docs")
        self.assertEqual(rd.status_code, 200)
        self.assertIn(b"SwaggerUIBundle", rd.data)

        with self.client.get("/assets/styles.css") as r_css:
            self.assertEqual(r_css.status_code, 200)
            self.assertIn(b'[data-theme="dark"]', r_css.data)
        with self.client.get("/assets/app.js") as r_js:
            self.assertEqual(r_js.status_code, 200)
            js_text = r_js.data.decode("utf-8")
        with self.client.get("/") as r_idx:
            self.assertEqual(r_idx.status_code, 200)
            html_text = r_idx.data.decode("utf-8")

        import re
        html_ids = set(re.findall(r'id="([^"]+)"', html_text))
        js_ids = set(re.findall(r"\$\('([^']+)'\)", js_text))
        self.assertEqual(sorted(js_ids - html_ids), [], "app.js içinde HTML'de bulunmayan DOM kimlikleri var")


if __name__ == "__main__":
    unittest.main()
