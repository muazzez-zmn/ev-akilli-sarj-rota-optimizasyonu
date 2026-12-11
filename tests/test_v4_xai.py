"""Karşı-Olgusal XAI ('Ne Olurdu?') ve açıklanabilir karar motoru testleri (issue #10, #12)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.explain import explain_pareto_choice, run_what_if  # noqa: E402
from yolenerji.network import synthetic_corridor  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

try:
    import api as yolenerji_api  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False


class ExplainXAITests(unittest.TestCase):
    def test_explain_pareto_choice_returns_turkish_rationales(self):
        net = synthetic_corridor(420, 10, seed=2)
        res = plan_trip(
            net, PROFILES["orta"], 65.0, SyntheticHourly(), Params(depart_hour=12.0, month=7),
            how="comfort", with_baselines=False, vehicle_key="orta", mc_n=15, road_rdi=0.5,
        )
        reasons = explain_pareto_choice(res, "comfort")
        self.assertGreaterEqual(len(reasons), 3)
        joined = " ".join(reasons)
        self.assertIn("Mola Kalitesi", joined)
        self.assertIn("YOLO", joined)

    def test_run_what_if_evaluates_five_counterfactuals(self):
        net = synthetic_corridor(420, 10, seed=3)
        out = run_what_if(
            net, PROFILES["orta"], 65.0, SyntheticHourly(), Params(depart_hour=18.0, month=7),
            scenario_name="istanbul-ankara", vehicle_key="orta", mode="balanced",
        )
        self.assertTrue(out["feasible"])
        self.assertEqual(len(out["counterfactuals"]), 5)
        ids = {c["id"] for c in out["counterfactuals"]}
        self.assertEqual(ids, {"soc_shift", "depart_hour", "season_shift", "road_condition", "mode_shift"})
        # %65 -> %100 başlangıç şarjı süreyi azaltmalı veya aynı tutmalı
        soc_cf = next(c for c in out["counterfactuals"] if c["id"] == "soc_shift")
        self.assertTrue(soc_cf["feasible"])
        self.assertLessEqual(soc_cf["delta_min"], 1.0)
        self.assertTrue(out["top_recommendation"])


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil")
class WhatIfAPITests(unittest.TestCase):
    def setUp(self):
        self.client = yolenerji_api.app.test_client()

    def test_plan_includes_explanation_and_whatif_endpoint_works(self):
        r_plan = self.client.post("/api/plan", json={
            "scenario": "istanbul-ankara",
            "vehicle": "orta",
            "soc": 70,
            "departure_hour": 13.0,
            "month": 7,
            "mode": "balanced",
        })
        self.assertEqual(r_plan.status_code, 200)
        self.assertGreaterEqual(len(r_plan.get_json()["explanation"]), 2)

        r_wi = self.client.post("/api/what-if", json={
            "scenario": "istanbul-ankara",
            "vehicle": "orta",
            "soc": 70,
            "departure_hour": 18.0,
            "month": 7,
            "mode": "balanced",
            "waiting_model": "ml_nn",
        })
        self.assertEqual(r_wi.status_code, 200)
        d = r_wi.get_json()
        self.assertTrue(d["feasible"])
        self.assertEqual(len(d["counterfactuals"]), 5)
        self.assertEqual(d["waiting_model"], "ml_nn")


if __name__ == "__main__":
    unittest.main()
