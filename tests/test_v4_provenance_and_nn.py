"""Issue #6, #9 ve #12 birim ve API testleri: Zaman Serisi Sinir Ağı (Lag-MLP), SHA-256 köken denetimi ve yeni API uç noktaları."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.network import Station, synthetic_corridor  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.provenance import audit_repository, sha256_file, verify_manifest  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting_ml import (  # noqa: E402
    HourlyMeanWaiting,
    SequenceMLPWaiting,
    generate_acn_like_sessions,
    regression_metrics,
)

try:
    import api as yolenerji_api  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False


class SequenceNNWaitingTests(unittest.TestCase):
    def test_sequence_mlp_beats_hourly_mean_and_integrates_with_planner(self):
        df = generate_acn_like_sessions(n_samples=1200, seed=17)
        tr, te = df.iloc[:960], df.iloc[960:]
        y_te = te["wait_min"].to_numpy()

        base = HourlyMeanWaiting().fit(tr)
        nn = SequenceMLPWaiting(hidden1=32, hidden2=16, epochs=70, lr=0.015, seed=17).fit(tr)

        r_base = regression_metrics(y_te, base.predict(te))
        r_nn = regression_metrics(y_te, nn.predict(te))
        self.assertLess(r_nn["mae_min"], r_base["mae_min"] * 0.65)
        self.assertGreater(r_nn["r2"], 0.80)

        st = Station("S_DC", "DC 180", 40.0, 31.0, "op", 180.0, True, frozenset({"CCS2"}), 10.0)
        self.assertGreater(nn.minutes(st, 18.0), nn.minutes(st, 3.0))

        net = synthetic_corridor(400, 8, seed=4)
        res = plan_trip(net, PROFILES["orta"], 60.0, nn, Params(depart_hour=18.0),
                        with_baselines=False, include_recommendations=False, mc_n=10)
        self.assertTrue(res["feasible"])


class ProvenanceTests(unittest.TestCase):
    def test_audit_real_repository_integrity(self):
        report = audit_repository()
        self.assertTrue(report["integrity_ok"])
        self.assertGreaterEqual(report["manifest_count"], 2)
        self.assertEqual(report["network_count"], 4)
        self.assertGreater(report["total_corridor_stations"], 50)
        self.assertTrue(report["ai_backends"]["waiting_gbdt"])
        self.assertTrue(report["ai_backends"]["waiting_seq_mlp"])

    def test_verify_manifest_detects_checksum_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            csv_p = tdir / "sample.csv"
            csv_p.write_text("a,b\n1,2\n", encoding="utf-8")
            man_p = tdir / "sample.manifest.json"
            man_p.write_text(json.dumps({
                "source": "test",
                "files": {"sample.csv": sha256_file(csv_p)},
            }), encoding="utf-8")
            self.assertTrue(verify_manifest(man_p)["integrity_ok"])

            # Dosya değiştirildiğinde SHA-256 bozulmayı yakalamalı
            csv_p.write_text("a,b\n1,999\n", encoding="utf-8")
            res = verify_manifest(man_p)
            self.assertFalse(res["integrity_ok"])
            self.assertEqual(res["files"][0]["status"], "checksum_mismatch")


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil")
class ProvenanceAndWaitProfileAPITests(unittest.TestCase):
    def setUp(self):
        self.client = yolenerji_api.app.test_client()

    def test_provenance_endpoint(self):
        r = self.client.get("/api/provenance")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d["integrity_ok"])
        self.assertEqual(d["network_count"], 4)

    def test_waiting_profile_endpoint_returns_24h_series(self):
        r = self.client.get("/api/waiting-profile?scenario=istanbul-ankara&is_weekend=0")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(len(d["hours"]), 24)
        for key in ("synthetic", "ml_gbdt", "ml_nn"):
            self.assertEqual(len(d["series"][key]), 24)

    def test_plan_endpoint_supports_ml_nn_waiting_model(self):
        r = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara",
            "vehicle": "orta",
            "soc": 75,
            "departure_hour": 18.0,
            "month": 7,
            "mode": "balanced",
            "waiting_model": "ml_nn",
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d["feasible"])
        self.assertEqual(d["world"]["waiting_model"], "ml_nn")


if __name__ == "__main__":
    unittest.main()
