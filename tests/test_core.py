"""Araç modeli, arama doğruluğu ve değerlendirme testleri: python -m unittest discover -s tests"""
import itertools
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.evaluate import plan_cheapest, plan_search, plan_shortest_greedy, simulate  # noqa: E402
from yolenerji.network import DEST, ORIGIN, Network, Station, synthetic_corridor  # noqa: E402
from yolenerji.search import Params, choose, legs, search, summarize  # noqa: E402
from yolenerji.vehicle import PROFILES, Vehicle  # noqa: E402
from yolenerji.waiting import ConstantWaiting, SyntheticHourly  # noqa: E402


class VehicleTests(unittest.TestCase):
    def test_constant_power_matches_analytic_time(self):
        v = Vehicle("düz", usable_kwh=60, consumption_kwh_per_100km=18, max_dc_kw=200,
                    curve=((0, 1.0), (100, 1.0)), plug_overhead_min=0)
        minutes, kwh = v.charge(20, 80, station_kw=50, dc=True)
        self.assertAlmostEqual(minutes, 0.6 * 60 / 50 * 60, places=6)  # 36 kWh / 50 kW = 43,2 dk
        self.assertAlmostEqual(kwh, 36 / v.charge_efficiency, places=6)

    def test_fast_table_matches_integration(self):
        v = PROFILES["orta"]
        for a, b, kw in [(5, 80, 150), (30, 95, 50), (10, 60, 300)]:
            m1, k1 = v.charge(a, b, kw, True)
            m2, k2 = v.charge_fast(a, b, kw, True)
            self.assertAlmostEqual(m1, m2, delta=0.05)
            self.assertAlmostEqual(k1, k2, places=6)

    def test_taper_makes_high_soc_slower(self):
        v = PROFILES["orta"]
        low, _ = v.charge_fast(20, 40, 150, True)
        high, _ = v.charge_fast(75, 95, 150, True)
        self.assertGreater(high, low)

    def test_ac_power_limited_by_onboard_charger(self):
        v = PROFILES["orta"]
        self.assertEqual(v.power_kw(50, 22, dc=False), v.max_ac_kw)

    def test_invalid_profiles_rejected(self):
        with self.assertRaises(ValueError):
            Vehicle("x", usable_kwh=0, consumption_kwh_per_100km=18, max_dc_kw=100)
        with self.assertRaises(ValueError):
            Vehicle("x", usable_kwh=50, consumption_kwh_per_100km=18, max_dc_kw=100, curve=((10, 1), (100, 1)))


def small_net(seed=3, n=5):
    return synthetic_corridor(length_km=320, n_stations=n, seed=seed)


def brute_force(net, vehicle, soc0, waiting, p):
    """Aynı geçiş kuralıyla, budama ve baskınlık OLMADAN bütün rotalar → (süre, ücret) Pareto cephesi."""
    stations = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    finals = []

    def rec(node, soc, t, cost, stops, path):
        for v in [DEST] + stations:
            if v in path:
                continue
            km = net.km[node, v]
            e = vehicle.soc_used(km)
            need = e + (p.arrival_floor if v == DEST else p.reserve_soc)
            if node == ORIGIN:
                opts = [(soc, False)] if soc >= need - 1e-9 else []
            else:
                if stops >= p.max_stops or km > vehicle.range_km(p.max_target, p.reserve_soc) + 1e-9:
                    continue
                tmin = math.ceil(max(need, soc + 1.0) - 1e-9)
                if tmin > p.max_target:
                    continue
                first = math.ceil(tmin / p.level_step) * p.level_step
                lv = [tmin] + [x for x in np.arange(first, p.max_target + 1e-9, p.level_step) if x > tmin]
                opts = [(float(x), True) for x in lv]
            for tgt, charged in opts:
                tt, cc = t, cost
                if charged:
                    st = net.station(node)
                    tt += waiting.minutes(st, p.depart_hour + t / 60)
                    m, k = vehicle.charge_fast(soc, tgt, st.power_kw, st.dc)
                    tt += m
                    cc += k * st.price_try_per_kwh
                tt += net.minutes[node, v]
                if v == DEST:
                    finals.append((tt, cc))
                else:
                    rec(v, tgt - e, tt, cc, stops + charged, path | {v})

    rec(ORIGIN, float(soc0), 0.0, 0.0, 0, frozenset({ORIGIN}))
    front = [a for a in finals if not any(b[0] <= a[0] and b[1] <= a[1] and b != a for b in finals)]
    return sorted(set((round(a, 6), round(b, 6)) for a, b in front))


class SearchTests(unittest.TestCase):
    def test_exact_search_equals_brute_force(self):
        p = Params(eps_min=0.0, eps_try=0.0, eps_soc=0.0, progress_only=False, max_stops=3, depart_hour=8.0)
        for seed, soc0 in [(3, 40), (4, 60), (5, 90)]:
            net = small_net(seed)
            v, w = PROFILES["kompakt"], SyntheticHourly(seed=seed)
            got = sorted((round(r.time, 6), round(r.cost, 6)) for r in search(net, v, soc0, w, p))
            self.assertEqual(got, brute_force(net, v, soc0, w, p), f"seed={seed}")

    def test_constraints_hold_on_every_leg(self):
        net = synthetic_corridor(450, 14, seed=1)
        p = Params(depart_hour=8)
        for name in PROFILES:
            for lab in search(net, PROFILES[name], 60, SyntheticHourly(), p):
                lg = legs(lab)
                self.assertGreaterEqual(lab.soc, p.arrival_floor - 1e-6)
                self.assertLessEqual(lab.stops, p.max_stops)
                for leg in lg:
                    if "station" in leg:
                        self.assertLessEqual(leg["depart_soc"], p.max_target + 1e-9)
                        self.assertGreaterEqual(leg["arrive_soc"], p.reserve_soc - 1e-6)
                s = summarize(lab, net)
                self.assertAlmostEqual(s["total_min"], s["drive_min"] + s["wait_min"] + s["charge_min"], places=6)

    def test_incompatible_connectors_never_used(self):
        net = synthetic_corridor(450, 14, seed=1)
        chademo = {s.id for s in net.stations if s.connectors == frozenset({"CHADEMO"})}
        stations = [replace(s, connectors=frozenset({"CHADEMO"})) if i % 2 else s for i, s in enumerate(net.stations)]
        net2 = Network(net.origin, net.dest, stations, net.km, net.minutes)
        banned = {s.id for s in stations if s.connectors == frozenset({"CHADEMO"})} | chademo
        for lab in search(net2, PROFILES["orta"], 70, SyntheticHourly()):
            used = {leg["station"] for leg in legs(lab) if "station" in leg}
            self.assertFalse(used & banned)

    def test_unreachable_returns_empty(self):
        net = synthetic_corridor(900, 2, seed=2)
        self.assertEqual(search(net, PROFILES["kompakt"], 20, SyntheticHourly()), [])


class EvaluateTests(unittest.TestCase):
    def test_simulator_reproduces_search(self):
        net = synthetic_corridor(450, 14, seed=1)
        p = Params(depart_hour=17)
        v, w = PROFILES["orta"], SyntheticHourly()
        plan, front = plan_search(net, v, 55, w, p)
        s = summarize(choose(front), net)
        r = simulate(net, v, 55, plan, w, p)
        self.assertTrue(r["feasible"])
        self.assertAlmostEqual(r["total_min"], s["total_min"], places=6)
        self.assertAlmostEqual(r["cost_try"], s["cost_try"], places=6)

    def test_baselines_move_forward_and_are_feasible(self):
        net = synthetic_corridor(450, 14, seed=1)
        p = Params()
        for name in PROFILES:
            for fn in (plan_shortest_greedy, plan_cheapest):
                plan = fn(net, PROFILES[name], 60, p)
                self.assertIsNotNone(plan)
                ids = {s.id: i + 2 for i, s in enumerate(net.stations)}
                dist = [net.km[ids[sid], DEST] for sid, _ in plan]
                self.assertEqual(dist, sorted(dist, reverse=True))
                self.assertTrue(simulate(net, PROFILES[name], 60, plan, SyntheticHourly(), p)["feasible"])

    def test_simulator_detects_stranding(self):
        net = synthetic_corridor(450, 14, seed=1)
        r = simulate(net, PROFILES["kompakt"], 30, [], ConstantWaiting(0))
        self.assertFalse(r["feasible"])


class DataTests(unittest.TestCase):
    def test_station_validation(self):
        with self.assertRaises(ValueError):
            Station("x", "x", 0, 0, "op", 0, True, frozenset({"CCS2"}), 10)
        with self.assertRaises(ValueError):
            Station("x", "x", 0, 0, "op", 50, True, frozenset(), 10)

    def test_network_shape_checked(self):
        with self.assertRaises(ValueError):
            Network((0, 0), (1, 1), [], np.zeros((3, 3)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
