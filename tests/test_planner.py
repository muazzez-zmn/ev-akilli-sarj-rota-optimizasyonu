"""Arayüzün kullandığı plan_trip çıktısı tutarlı mı?"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.network import synthetic_corridor  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402


class PlannerTests(unittest.TestCase):
    def test_plan_trip_is_consistent(self):
        net = synthetic_corridor(450, 16, seed=1)
        r = plan_trip(net, PROFILES["orta"], 70, SyntheticHourly(), Params(depart_hour=17))
        self.assertTrue(r["feasible"])
        self.assertEqual(int(r["pareto"]["Seçilen"].sum()), 1)
        c = r["chosen"]
        self.assertEqual(len(r["stops"]), c["stops"])
        st = r["stops"]
        self.assertAlmostEqual(st["Ücret (TL)"].sum() + st["Yıpranma (TL)"].sum(), c["cost_try"], delta=0.5)
        self.assertAlmostEqual(st["CO2 (kg)"].sum(), c["co2_kg"], delta=0.05)
        self.assertTrue(0.0 <= c["reliability"]["success"] <= 1.0)
        self.assertEqual(len(r["path"]), c["stops"] + 2)
        self.assertTrue(all(isinstance(x, float) for p in r["path"] for x in p))
        d = r["baselines"].set_index("Strateji").loc["(d) Önerilen (v3)"]
        self.assertAlmostEqual(d["Süre (dk)"], round(c["total_min"], 1), delta=0.11)

    def test_modes_respect_their_objective(self):
        net = synthetic_corridor(450, 16, seed=1)
        args = (net, PROFILES["orta"], 70, SyntheticHourly(), Params(depart_hour=17))
        kw = dict(vehicle_key="orta", temp_c=-2.0, with_baselines=False, mc_n=50)
        fast = plan_trip(*args, how="fastest", **kw)["chosen"]
        green = plan_trip(*args, how="greenest", **kw)["chosen"]
        cheap = plan_trip(*args, how="cheapest", **kw)["chosen"]
        self.assertLessEqual(fast["total_min"], green["total_min"] + 1e-6)
        self.assertLessEqual(green["co2_kg"], fast["co2_kg"] + 1e-6)
        self.assertLessEqual(cheap["cost_try"], fast["cost_try"] + 1e-6)
        robust = plan_trip(*args, how="robust", **kw)
        if robust["feasible"]:
            self.assertGreaterEqual(robust["chosen"]["reliability"]["success"] + 1e-9,
                                    plan_trip(*args, how="balanced", **kw)["chosen"]["reliability"]["success"] - 0.15)

    def test_infeasible_is_reported(self):
        r = plan_trip(synthetic_corridor(900, 2, seed=2), PROFILES["kompakt"], 20, SyntheticHourly())
        self.assertFalse(r["feasible"])
        self.assertIn("bulunamadı", r["message"])


if __name__ == "__main__":
    unittest.main()
