"""v3 katkıları: fiziksel enerji, karbon, yıpranma ve belirsizliğe dayanıklılık testleri."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.carbon import ConstantCarbon, HourlyCarbon, IPCC_LIFECYCLE, mix_intensity  # noqa: E402
from yolenerji.energy import (BODIES, T_COLD_C, T_HOT_C, T_REF_C, V_REF_KMH, ConstantEnergy,  # noqa: E402
                              EnergyModel, hvac_kw, temperature_factor)
from yolenerji.evaluate import plan_search, simulate  # noqa: E402
from yolenerji.network import DEST, ORIGIN, Network, Station, synthetic_corridor  # noqa: E402
from yolenerji.robust import backup_need, monte_carlo  # noqa: E402
from yolenerji.search import Params, choose, legs, search, search_relaxed, summarize  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import ConstantWaiting, SyntheticHourly  # noqa: E402
from yolenerji.wear import WearModel, crate_stress  # noqa: E402


def two_node_net(km=100.0, kmh=V_REF_KMH, elev=(0.0, 0.0)):
    """Yalnız başlangıç ve varıştan oluşan ağ (kenar enerjisini tek başına sınamak için)."""
    m = np.array([[0.0, km], [km, 0.0]])
    t = m / kmh * 60.0
    return Network((39.0, 30.0), (39.0, 31.0), [], m, t, meta={"elev_m": list(elev)})


def hilly(net, seed=0, amp=600.0):
    rng = np.random.default_rng(seed)
    net.meta["elev_m"] = list(rng.uniform(0, amp, net.n))
    return net


def hourly_table(lo=250.0, hi=550.0):
    """Gündüz (güneş) düşük, akşam yüksek yoğunluklu yapay ay × saat tablosu (test için)."""
    rows = []
    for m in range(1, 13):
        for h in range(24):
            g = lo if 10 <= h <= 15 else hi
            rows.append({"month": m, "hour": h, "g_per_kwh": g})
    return pd.DataFrame(rows)


class RelaxedTargetTests(unittest.TestCase):
    def test_relaxed_search_charges_above_90_only_when_needed(self):
        v = PROFILES["kompakt"]                       # 50 kWh, 16 kWh/100 km: %100 ≈ 312 km
        st = Station("S", "S", 39.0, 30.1, "op", 150, True, frozenset({"CCS2"}), 10.0)
        km = np.array([[0, 300, 30], [300, 0, 270], [30, 270, 0]], dtype=float)  # ORIGIN, DEST, S
        net = Network((39.0, 30.0), (39.0, 33.0), [st], km, km / 90 * 60)
        p = Params(arrival_floor=10.0)                # S → varış 270 km = %86,4 + %10 taban > %90
        self.assertEqual(search(net, v, 80, ConstantWaiting(0), p), [])
        front = search_relaxed(net, v, 80, ConstantWaiting(0), p)
        self.assertTrue(front)
        self.assertGreater(summarize(front[0], net)["plan"][0][1], 90.0)
        km[1, 2] = km[2, 1] = 150                     # kolay ağ: %90 sınırı korunur
        easy = search_relaxed(Network((39.0, 30.0), (39.0, 33.0), [st], km, km / 90 * 60), v, 80, ConstantWaiting(0), p)
        self.assertTrue(all(t <= 90.0 for r in easy for _, t in summarize(r, net)["plan"]))


class EnergyTests(unittest.TestCase):
    def test_calibrated_to_nominal_on_flat_reference(self):
        for name, v in PROFILES.items():
            em = EnergyModel(two_node_net(), v, BODIES[name], temp_c=T_REF_C, hvac=True)
            self.assertAlmostEqual(em.kwh[0, 1], v.consumption_kwh_per_100km, places=6)

    def test_speed_and_grade_effects(self):
        v, b = PROFILES["orta"], BODIES["orta"]
        slow = EnergyModel(two_node_net(kmh=70), v, b).kwh[0, 1]
        fast = EnergyModel(two_node_net(kmh=120), v, b).kwh[0, 1]
        self.assertGreater(fast, slow)
        up = EnergyModel(two_node_net(elev=(0, 800)), v, b).kwh[0, 1]
        flat = EnergyModel(two_node_net(), v, b).kwh[0, 1]
        down = EnergyModel(two_node_net(elev=(800, 0)), v, b).kwh[0, 1]
        self.assertGreater(up, flat)
        self.assertGreater(flat, down)
        # inişte geri kazanılan enerji, tırmanışta harcanandan azdır (rejenerasyon < 1)
        self.assertGreater(up - flat, flat - down)
        pot = b.mass_kg * 9.81 * 800 / 3.6e6
        self.assertAlmostEqual(up - flat, pot / b.drive_eff, places=9)
        self.assertAlmostEqual(flat - down, pot * b.regen_eff, places=9)

    def test_temperature_calibration_matches_aaa(self):
        self.assertAlmostEqual(temperature_factor(T_REF_C), 1.0)
        self.assertAlmostEqual(temperature_factor(T_COLD_C), 1 / 0.88)
        self.assertAlmostEqual(temperature_factor(T_HOT_C), 1 / 0.96)
        self.assertAlmostEqual(hvac_kw(T_REF_C, 18), 0.0)
        # −6,7 °C'de ısıtıcı: (1/0,59 − 1/0,88) × 18 kWh/100 km × 45 km/s
        self.assertAlmostEqual(hvac_kw(T_COLD_C, 18), (1 / 0.59 - 1 / 0.88) * 0.18 * 45, places=9)
        v, b = PROFILES["orta"], BODIES["orta"]
        e = {t: EnergyModel(two_node_net(), v, b, temp_c=t).kwh[0, 1] for t in (-5, 10, T_REF_C, 35)}
        self.assertGreater(e[-5], e[10])
        self.assertGreater(e[10], e[T_REF_C])
        self.assertGreater(e[35], e[T_REF_C])

    def test_constant_energy_reproduces_v2_search(self):
        net = synthetic_corridor(450, 12, seed=2)
        v, w, p = PROFILES["orta"], SyntheticHourly(), Params(depart_hour=9)
        a = [(r.time, r.cost) for r in search(net, v, 60, w, p)]
        b = [(r.time, r.cost) for r in search(net, v, 60, w, p, energy=ConstantEnergy(net, v))]
        self.assertEqual(a, b)

    def test_elevation_shape_checked(self):
        net = synthetic_corridor(300, 5, seed=0)
        net.meta["elev_m"] = [0.0, 1.0]
        with self.assertRaises(ValueError):
            EnergyModel(net, PROFILES["orta"], BODIES["orta"])


class CarbonTests(unittest.TestCase):
    def test_mix_intensity(self):
        self.assertAlmostEqual(mix_intensity({"coal": 1.0, "wind": 1.0}), (820 + 11) / 2)
        self.assertEqual(IPCC_LIFECYCLE["gas"], 490)
        with self.assertRaises(ValueError):
            mix_intensity({"coal": 0.0})

    def test_hourly_lookup_and_validation(self):
        c = HourlyCarbon(hourly_table())
        self.assertEqual(c.intensity(12.0, 6), 250.0)
        self.assertEqual(c.intensity(20.0), 550.0)
        self.assertAlmostEqual(c.intensity(9.5, 1), 400.0)  # 09–10 arası doğrusal
        bad = hourly_table()
        bad = bad[bad.hour != 3]
        with self.assertRaises(ValueError):
            HourlyCarbon(bad)

    def test_co2_equals_sum_of_sessions(self):
        net = synthetic_corridor(450, 12, seed=1)
        v, w, c = PROFILES["orta"], SyntheticHourly(), HourlyCarbon(hourly_table())
        front = search(net, v, 40, w, Params(depart_hour=8), carbon=c)
        r = front[0]
        sessions = [l for l in legs(r) if "station" in l]
        self.assertAlmostEqual(r.co2, sum(l["grid_kwh"] * l["g_per_kwh"] / 1000 for l in sessions), places=9)

    def test_co2_objective_keeps_greener_options(self):
        net = synthetic_corridor(450, 14, seed=4)
        v, w, c = PROFILES["orta"], ConstantWaiting(5.0), HourlyCarbon(hourly_table())
        two = search(net, v, 50, w, Params(depart_hour=7), carbon=c)
        three = search(net, v, 50, w, Params(depart_hour=7, co2_objective=True), carbon=c)
        self.assertTrue(two)
        self.assertGreaterEqual(len(three), len(two))
        self.assertLessEqual(choose(three, "greenest").co2, min(r.co2 for r in two) + 1e-9)

    def test_constant_carbon_ignores_time(self):
        c = ConstantCarbon(400)
        self.assertEqual(c.intensity(3), c.intensity(15))


class WearTests(unittest.TestCase):
    def test_stress_is_one_at_reference_and_increasing(self):
        s = crate_stress([0.5, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(s[0], 1.0)
        self.assertTrue(np.all(np.diff(s) > 0))

    def test_additive_and_faster_charging_wears_more(self):
        w, v = WearModel(), PROFILES["orta"]
        a = w.session_try(v, 10, 50, 150, True) + w.session_try(v, 50, 80, 150, True)
        self.assertAlmostEqual(a, w.session_try(v, 10, 80, 150, True), places=6)
        self.assertGreater(w.session_try(v, 10, 80, 150, True), w.session_try(v, 10, 80, 50, True))
        self.assertGreater(w.session_try(v, 10, 80, 50, True), w.session_try(v, 10, 80, 22, False))
        flat = WearModel(crate_effect=False)
        self.assertAlmostEqual(flat.session_try(v, 10, 80, 150, True), 0.7 * v.usable_kwh * flat.base_try_per_kwh, places=6)

    def test_search_cost_includes_wear(self):
        net = synthetic_corridor(450, 12, seed=1)
        v, w, wm = PROFILES["orta"], SyntheticHourly(), WearModel()
        r = search(net, v, 40, w, Params(depart_hour=8), wear=wm)[0]
        self.assertGreater(r.wear, 0)
        self.assertAlmostEqual(r.cost, r.fee + r.wear, places=9)


class ConsistencyTests(unittest.TestCase):
    def test_simulator_reproduces_search_with_all_models(self):
        net = hilly(synthetic_corridor(450, 14, seed=1))
        v, w, p = PROFILES["orta"], SyntheticHourly(), Params(depart_hour=17, month=1)
        em, c, wm = EnergyModel(net, v, BODIES["orta"], temp_c=0.0), HourlyCarbon(hourly_table()), WearModel()
        plan, front = plan_search(net, v, 55, w, p, energy=em, carbon=c, wear=wm)
        s = summarize(choose(front), net)
        r = simulate(net, v, 55, plan, w, p, energy=em, carbon=c, wear=wm)
        self.assertTrue(r["feasible"])
        for k in ("total_min", "cost_try", "co2_kg", "wear_try", "fee_try", "arrival_soc"):
            self.assertAlmostEqual(r[k], s[k], places=6, msg=k)

    def test_three_objective_search_equals_brute_force(self):
        """Budamasız tam arama: (süre, maliyet, CO2) Pareto cephesi kaba kuvvetle birebir aynı olmalı."""
        net = hilly(synthetic_corridor(320, 5, seed=3), seed=1)
        v, w = PROFILES["kompakt"], SyntheticHourly()
        p = Params(eps_min=0.0, eps_try=0.0, eps_soc=0.0, eps_co2=0.0, co2_objective=True, progress_only=False, max_stops=3,
                   depart_hour=8.0)
        em, c, wm = EnergyModel(net, v, BODIES["kompakt"], temp_c=5.0), HourlyCarbon(hourly_table()), WearModel()
        got = sorted({(round(r.time, 6), round(r.cost, 6), round(r.co2, 6))
                      for r in search(net, v, 60, w, p, energy=em, carbon=c, wear=wm)})
        self.assertEqual(got, brute3(net, v, 60, w, p, em, c, wm))
        self.assertGreater(len(got), 0)


def brute3(net, vehicle, soc0, waiting, p, energy, carbon, wear):
    stations = [i for i in range(2, net.n) if vehicle.compatible(net.station(i).connectors)]
    finals = []

    def rec(node, soc, t, cost, co2, stops, path):
        for v in [DEST] + stations:
            if v in path:
                continue
            e = energy.soc_used(node, v)
            need = e + (p.arrival_floor if v == DEST else p.reserve_soc)
            if node == ORIGIN:
                opts = [(soc, False)] if soc >= need - 1e-9 else []
            else:
                if stops >= p.max_stops or e > p.max_target - p.reserve_soc + 1e-9:
                    continue
                tmin = math.ceil(max(need, soc + 1.0) - 1e-9)
                if tmin > p.max_target:
                    continue
                first = math.ceil(tmin / p.level_step) * p.level_step
                lv = [tmin] + [x for x in np.arange(first, p.max_target + 1e-9, p.level_step) if x > tmin]
                opts = [(float(x), True) for x in lv]
            for tgt, charged in opts:
                tt, cc, gg = t, cost, co2
                if charged:
                    st = net.station(node)
                    clock = p.depart_hour + t / 60
                    wt = waiting.minutes(st, clock)
                    m, k = vehicle.charge_fast(soc, tgt, st.power_kw, st.dc)
                    gg += k * carbon.intensity(clock + (wt + m / 2) / 60, p.month) / 1000
                    tt += wt + m
                    cc += k * st.price_try_per_kwh + wear.session_try(vehicle, soc, tgt, st.power_kw, st.dc)
                tt += net.minutes[node, v]
                if v == DEST:
                    finals.append((tt, cc, gg))
                else:
                    rec(v, tgt - e, tt, cc, gg, stops + charged, path | {v})

    rec(ORIGIN, float(soc0), 0.0, 0.0, 0.0, 0, frozenset({ORIGIN}))
    front = [a for a in finals if not any(all(bi <= ai for bi, ai in zip(b, a)) and b != a for b in finals)]
    return sorted({tuple(round(x, 6) for x in a) for a in front})


class RobustTests(unittest.TestCase):
    def setUp(self):
        self.net = synthetic_corridor(450, 16, seed=2)
        self.v, self.w, self.p = PROFILES["orta"], SyntheticHourly(), Params(depart_hour=9)
        self.plan, _ = plan_search(self.net, self.v, 45, self.w, self.p)

    def test_no_uncertainty_reproduces_simulator(self):
        mc = monte_carlo(self.net, self.v, 45, self.plan, self.w, self.p, n=20, p_fail=0.0, wait_cv=0.0)
        r = simulate(self.net, self.v, 45, self.plan, self.w, self.p)
        self.assertEqual(mc["success"], 1.0)
        self.assertAlmostEqual(mc["mean_min"], r["total_min"], places=6)
        self.assertAlmostEqual(mc["p95_min"], r["total_min"], places=6)

    def test_all_stations_down_strands_when_stops_needed(self):
        self.assertTrue(self.plan)
        mc = monte_carlo(self.net, self.v, 45, self.plan, self.w, self.p, n=20, p_fail=1.0)
        self.assertEqual(mc["success"], 0.0)

    def test_backup_constraint_holds(self):
        p = Params(depart_hour=9, backup=True)
        need = backup_need(self.net, self.v)
        r = choose(search(self.net, self.v, 45, self.w, p))
        for leg in legs(r):
            if "station" in leg:
                self.assertGreaterEqual(leg["arrive_soc"], p.reserve_soc + need[leg["from"]] - 1e-6)

    def test_backup_plans_are_at_least_as_reliable(self):
        ok_plain, ok_backup = [], []
        for seed in range(4):
            net = synthetic_corridor(450, 16, seed=seed)
            plain, _ = plan_search(net, self.v, 45, self.w, self.p)
            robust, _ = plan_search(net, self.v, 45, self.w, Params(depart_hour=9, backup=True))
            if plain is None or robust is None:
                continue
            ok_plain.append(monte_carlo(net, self.v, 45, plain, self.w, self.p, n=200, p_fail=0.3, seed=seed)["success"])
            ok_backup.append(monte_carlo(net, self.v, 45, robust, self.w, self.p, n=200, p_fail=0.3, seed=seed)["success"])
        self.assertTrue(ok_plain)
        self.assertGreaterEqual(np.mean(ok_backup), np.mean(ok_plain) - 0.02)


if __name__ == "__main__":
    unittest.main()


class RobustConsistencyTests(unittest.TestCase):
    def test_mc_without_failures_matches_simulator_stranding(self):
        """p = 0'da Monte Carlo, deterministik simülatörün yolda kalma sonucunu aynen vermeli."""
        net = hilly(synthetic_corridor(450, 14, seed=5), seed=2, amp=900)
        v, w = PROFILES["orta"], ConstantWaiting(5.0)
        p = Params(depart_hour=9)
        plan, _ = plan_search(net, v, 50, w, p)  # sabit tüketimle planlanan (v2) plan
        em = EnergyModel(net, v, BODIES["orta"], temp_c=-5.0)
        r = simulate(net, v, 50, plan, w, p, energy=em)
        mc = monte_carlo(net, v, 50, plan, w, p, n=10, p_fail=0.0, wait_cv=0.0, energy=em)
        self.assertEqual(mc["success"], 1.0 if "total_min" in r else 0.0)
