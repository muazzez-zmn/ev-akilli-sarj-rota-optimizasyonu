"""Issue #33 birim ve API testleri: 81-il dinamik rota, gerçek Türkiye EV kataloğu ve 3D segment eğim."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.dynamic_route import (  # noqa: E402
    TURKEY_CITIES,
    build_dynamic_network,
    corridor_3d_ascent_descent,
    resolve_city,
)
from yolenerji.energy import BODIES, EnergyModel  # noqa: E402
from yolenerji.network import DEST, ORIGIN  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

try:
    import api as yolapi  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False


class DynamicRouteAndEVCatalogTests(unittest.TestCase):
    def test_turkey_81_cities_and_real_ev_catalog(self):
        self.assertEqual(len(TURKEY_CITIES), 81)
        name, coords, elev, reg = resolve_city("eskisehir")
        self.assertEqual(name, "Eskişehir")
        self.assertGreater(elev, 500.0)
        self.assertEqual(reg, "ic_anadolu")

        expected_evs = {
            "togg_t10x_v1", "togg_t10x_v2", "tesla_model_y_rwd", "tesla_model_y_lr",
            "byd_atto3", "renault_megane_etech", "hyundai_ioniq5_lr", "volvo_ex30_er", "mg4_comfort",
        }
        self.assertTrue(expected_evs <= set(PROFILES.keys()))
        self.assertTrue(expected_evs <= set(BODIES.keys()))
        # Togg T10X V2 DC hızlı şarj eğrisi geçerli olmalı
        mins, kwh = PROFILES["togg_t10x_v2"].charge_fast(20.0, 80.0, 180.0, True)
        self.assertGreater(mins, 15.0)
        self.assertLess(mins, 45.0)
        self.assertGreater(kwh, 50.0)

    def test_3d_segment_elevation_exceeds_net_dh_on_mountain_corridor(self):
        net_path = Path(__file__).resolve().parents[1] / "data" / "networks" / "istanbul-ankara.json"
        net = load_network(net_path)
        veh = PROFILES["togg_t10x_v2"]
        body = BODIES["togg_t10x_v2"]
        em_net = EnergyModel(net, veh, body, temp_c=20.0)
        asc, dsc = corridor_3d_ascent_descent(net)
        em_3d = EnergyModel(net, veh, body, temp_c=20.0, ascent_m=asc, descent_m=dsc)

        # Fiziksel korunum: ascent - descent == net Δh
        elev = net.meta["elev_m"]
        self.assertAlmostEqual(float(asc[ORIGIN, DEST] - dsc[ORIGIN, DEST]), float(elev[DEST] - elev[ORIGIN]), places=5)
        # Bolu/Gerede geçidi nedeniyle 3D kümülatif enerji net Δh'den kesinlikle yüksek olmalı
        self.assertGreater(float(em_3d.kwh[ORIGIN, DEST]), float(em_net.kwh[ORIGIN, DEST]) + 1.0)

    def test_dynamic_network_builds_and_plans_unseen_turkish_corridor(self):
        net = build_dynamic_network("İstanbul", "Samsun", use_osrm=False)
        self.assertGreaterEqual(len(net.stations), 5)
        self.assertTrue(net.meta["dynamic"])
        self.assertIn("ascent_m", net.meta)
        res = plan_trip(
            net, PROFILES["togg_t10x_v2"], 80.0, SyntheticHourly(),
            Params(depart_hour=9.0, month=7), how="balanced",
            with_baselines=False, vehicle_key="togg_t10x_v2", include_recommendations=False, mc_n=10,
        )
        self.assertTrue(res["feasible"])
        self.assertGreaterEqual(res["chosen"]["stops"], 1)


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil")
class DynamicRouteAPITests(unittest.TestCase):
    def setUp(self):
        self.client = yolapi.app.test_client()

    def test_cities_and_plan_custom_endpoints(self):
        r_c = self.client.get("/api/cities")
        self.assertEqual(r_c.status_code, 200)
        self.assertEqual(r_c.get_json()["count"], 81)

        r = self.client.post("/api/plan-custom", json={
            "origin_city": "İzmir",
            "dest_city": "Antalya",
            "vehicle": "togg_t10x_v1",
            "soc": 85,
            "departure_hour": 10.0,
            "month": 7,
            "mode": "balanced",
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d["feasible"])
        self.assertTrue(d["dynamic"])
        self.assertEqual(d["origin_name"], "İzmir")
        self.assertEqual(d["dest_name"], "Antalya")
        self.assertTrue(d["world"]["elevation_3d"])


if __name__ == "__main__":
    unittest.main()
