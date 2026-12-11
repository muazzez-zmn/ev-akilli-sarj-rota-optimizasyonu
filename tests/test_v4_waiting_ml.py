"""Issue #5 ve #9 birim testleri: ACN-Data yükleyici ve ML tabanlı bekleme kestirimi."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.network import Station, synthetic_corridor  # noqa: E402
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting_ml import (  # noqa: E402
    GBDTWaitingModel,
    HourlyMeanWaiting,
    RidgeFourierWaiting,
    extract_features,
    generate_acn_like_sessions,
    load_acn_sessions,
    regression_metrics,
)


class WaitingMLTests(unittest.TestCase):
    def test_load_acn_json_and_csv(self):
        acn_payload = {
            "_items": [
                {"connectionTime": "2026-06-01T08:10:00Z", "disconnectTime": "2026-06-01T09:05:00Z", "kWhDelivered": 14.2},
                {"connectionTime": "2026-06-01T08:25:00Z", "disconnectTime": "2026-06-01T09:20:00Z", "kWhDelivered": 18.0},
                {"connectionTime": "2026-06-01T18:15:00Z", "disconnectTime": "2026-06-01T19:00:00Z", "kWhDelivered": 11.5},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            jp = Path(tmp) / "acn.json"
            jp.write_text(json.dumps(acn_payload), encoding="utf-8")
            df_j = load_acn_sessions(jp)
            self.assertEqual(len(df_j), 3)
            self.assertTrue({"hour", "wait_min", "dc", "power_kw", "sockets"} <= set(df_j.columns))
            self.assertTrue((df_j["wait_min"] >= 0.0).all())

            cp = Path(tmp) / "wait.csv"
            df_j.to_csv(cp, index=False)
            df_c = load_acn_sessions(cp)
            self.assertEqual(len(df_c), 3)

    def test_feature_matrix_shape_and_gbdt_beats_baseline(self):
        df = generate_acn_like_sessions(n_samples=1200, seed=11)
        x = extract_features(df)
        self.assertEqual(x.shape, (1200, 12))

        split = 960
        tr, te = df.iloc[:split], df.iloc[split:]
        y_te = te["wait_min"].to_numpy()

        m_mean = HourlyMeanWaiting().fit(tr)
        m_ridge = RidgeFourierWaiting().fit(tr)
        m_gbdt = GBDTWaitingModel(n_estimators=40, learning_rate=0.10, max_depth=3).fit(tr)

        r_mean = regression_metrics(y_te, m_mean.predict(te))
        r_ridge = regression_metrics(y_te, m_ridge.predict(te))
        r_gbdt = regression_metrics(y_te, m_gbdt.predict(te))

        self.assertLess(r_gbdt["mae_min"], r_mean["mae_min"])
        self.assertLess(r_gbdt["rmse_min"], r_ridge["rmse_min"])
        self.assertGreater(r_gbdt["r2"], 0.55)

    def test_ml_waiting_integrates_with_planner(self):
        df = generate_acn_like_sessions(n_samples=600, seed=3)
        model = GBDTWaitingModel(n_estimators=20, learning_rate=0.12, max_depth=3).fit(df)
        st_fast = Station("S1", "DC Hızlı", 40.0, 31.0, "op", 180.0, True, frozenset({"CCS2"}), 10.0)
        # Akşam pik saatinde bekleme gece 03:00'ten yüksek olmalı
        self.assertGreater(model.minutes(st_fast, 18.5), model.minutes(st_fast, 3.0))

        net = synthetic_corridor(400, 8, seed=2)
        res = plan_trip(net, PROFILES["orta"], 60.0, model, Params(depart_hour=18.0),
                        with_baselines=False, include_recommendations=False, mc_n=10)
        self.assertTrue(res["feasible"])
        self.assertGreaterEqual(res["chosen"]["wait_min"], 0.0)

    def test_conformal_quantiles_feature_importance_and_robust_sampling(self):
        from yolenerji.robust import monte_carlo
        from yolenerji.waiting_ml import SequenceMLPWaiting, conformal_coverage, permutation_importance

        boulder_csv = Path(__file__).resolve().parents[1] / "data" / "acn" / "boulder_ev_sessions_6000.csv"
        df = load_acn_sessions(boulder_csv) if boulder_csv.exists() else generate_acn_like_sessions(n_samples=800, seed=5)
        sub = df.iloc[:900].reset_index(drop=True)
        tr, cal, te = sub.iloc[:600], sub.iloc[600:750], sub.iloc[750:]

        model = SequenceMLPWaiting(hidden1=24, hidden2=12, epochs=35, seed=7).fit(tr).calibrate_conformal(cal, alpha=0.20)
        self.assertTrue(model.is_calibrated)
        q10, q50, q90 = model.predict_quantiles(te)
        self.assertTrue((q10 <= q50 + 1e-6).all())
        self.assertTrue((q50 <= q90 + 1e-6).all())
        cov = conformal_coverage(te["wait_min"].to_numpy(), q10, q90)
        self.assertGreater(cov["coverage_pct"], 55.0)

        fi = permutation_importance(model, te, n_repeats=3, seed=7)
        self.assertGreaterEqual(len(fi), 3)
        self.assertIn("mae_increase_min", fi[0])

        # Robust Monte Carlo kalibre artık örneklemesini sorunsuz kullanmalı
        net = synthetic_corridor(400, 8, seed=2)
        res = plan_trip(net, PROFILES["orta"], 60.0, model, Params(depart_hour=14.0),
                        with_baselines=False, include_recommendations=False, mc_n=10)
        mc = monte_carlo(net, PROFILES["orta"], 60.0, res["chosen"]["plan"], model, Params(depart_hour=14.0), n=25, p_fail=0.1, wait_cv=1.0, seed=1)
        self.assertGreater(mc["success"], 0.0)
        self.assertGreater(mc["p95_min"], 0.0)


if __name__ == "__main__":
    unittest.main()
