"""v4 #22 ve #23 birim testleri: POI veri modeli, OSM normalizasyonu ve Türkçe ABSA motoru."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.network import Network, Station, synthetic_corridor  # noqa: E402
from yolenerji.nlp_absa import (  # noqa: E402
    ASPECTS,
    LexiconABSA,
    aggregate_poi_sentiment,
    get_absa_analyzer,
    tr_lower,
)
from yolenerji.planner import plan_trip  # noqa: E402
from yolenerji.poi import (  # noqa: E402
    POI,
    corridor_pois,
    haversine_km,
    load_poi_file,
    load_smart_tourism_absa,
    normalize_osm_poi,
    save_pois,
)
from yolenerji.recommender import (  # noqa: E402
    BREAK_PROFILES,
    recommend_for_stop,
    route_break_quality,
    score_poi_for_stop,
    station_break_scores,
)
from yolenerji.search import Params, choose, search  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import ConstantWaiting, SyntheticHourly  # noqa: E402
import numpy as np  # noqa: E402


class POITests(unittest.TestCase):
    def test_haversine_distance_sanity(self):
        # İstanbul - Ankara kuş uçuşu ~350 km
        d = haversine_km(41.0082, 28.9784, 39.9208, 32.8541)
        self.assertGreater(d, 330.0)
        self.assertLess(d, 370.0)
        self.assertAlmostEqual(haversine_km(40.0, 30.0, 40.0, 30.0), 0.0, places=9)

    def test_normalize_osm_poi_categories_and_hours(self):
        cafe = normalize_osm_poi({
            "type": "node",
            "id": 101,
            "lat": 40.72,
            "lon": 31.46,
            "tags": {"name": "Bolu Kahvecisi", "amenity": "cafe", "opening_hours": "24/7"},
        })
        self.assertIsNotNone(cafe)
        self.assertEqual(cafe.category, "kahve")
        self.assertTrue(cafe.open_24h)
        self.assertTrue(cafe.is_open_at(3.0))

        museum = normalize_osm_poi({
            "type": "way",
            "id": 202,
            "center": {"lat": 40.73, "lon": 31.47},
            "tags": {"name": "Bolu Müzesi", "tourism": "museum"},
        })
        self.assertIsNotNone(museum)
        self.assertEqual(museum.category, "turizm")
        self.assertTrue(museum.is_open_at(14.0))
        self.assertFalse(museum.is_open_at(2.0))

        # İsimsiz veya desteklenmeyen etiket elenir
        self.assertIsNone(normalize_osm_poi({"type": "node", "id": 3, "lat": 40.0, "lon": 30.0, "tags": {"amenity": "cafe"}}))
        self.assertIsNone(normalize_osm_poi({"type": "node", "id": 4, "lat": 40.0, "lon": 30.0, "tags": {"name": "X"}}))

    def test_save_and_load_poi_roundtrip(self):
        sample = [
            POI("P1", "Test Kafe", "kahve", 40.72, 31.46, typical_min=20, open_24h=True, reviews=("Kahve harika",)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_poi.json"
            save_pois(sample, path, meta={"scenario": "test"})
            loaded = load_poi_file(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].name, "Test Kafe")
            self.assertEqual(loaded[0].reviews, ("Kahve harika",))

    def test_load_smart_tourism_absa_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "absa.csv"
            p.write_text(
                "review,aspect,polarity\n"
                "Kahvesi harika ama fiyat pahalı,yemek_kahve,olumlu\n"
                "Tuvalet kirliydi,temizlik,neg\n",
                encoding="utf-8",
            )
            df = load_smart_tourism_absa(p)
            self.assertEqual(list(df.polarity), ["positive", "negative"])
            self.assertEqual(len(df), 2)

    def test_corridor_pois_returns_entries_for_every_station(self):
        net = synthetic_corridor(400, 6, seed=1)
        mapping = corridor_pois(net, scenario="nonexistent-scenario")
        self.assertEqual(len(mapping), len(net.stations))
        for st in net.stations:
            self.assertGreaterEqual(len(mapping[st.id]), 3)
            for poi, dist in mapping[st.id]:
                self.assertGreaterEqual(dist, 0.0)
                self.assertTrue(poi.reviews)


class ABSATests(unittest.TestCase):
    def setUp(self):
        self.absa = LexiconABSA()

    def test_turkish_lowercase_handles_dotted_I(self):
        self.assertEqual(tr_lower("İSTANBUL IĞDIR"), "istanbul ığdır")

    def test_mixed_sentiment_clause_separation(self):
        text = "Kahvesi çok güzel ve tazeydi ama tuvaletler çok kirli, fiyatlar da aşırı pahalı."
        res = self.absa.analyze(text)
        self.assertEqual(set(res.aspects.keys()), set(ASPECTS))
        self.assertTrue(res.aspects["yemek_kahve"].mentioned)
        self.assertEqual(res.aspects["yemek_kahve"].polarity, "positive")
        self.assertGreater(res.aspects["yemek_kahve"].score, 0.7)

        self.assertTrue(res.aspects["temizlik"].mentioned)
        self.assertEqual(res.aspects["temizlik"].polarity, "negative")
        self.assertLess(res.aspects["temizlik"].score, 0.35)

        self.assertTrue(res.aspects["fiyat"].mentioned)
        self.assertEqual(res.aspects["fiyat"].polarity, "negative")
        self.assertLess(res.aspects["fiyat"].score, 0.35)

    def test_negation_flips_polarity(self):
        pos = self.absa.analyze("Tuvaletler gayet temizdi, çok memnun kaldık.")
        neg = self.absa.analyze("Tuvaletler temiz değildi, hiç memnun kalmadık.")
        self.assertEqual(pos.aspects["temizlik"].polarity, "positive")
        self.assertEqual(neg.aspects["temizlik"].polarity, "negative")
        self.assertGreater(pos.overall_score, neg.overall_score + 0.3)

    def test_aggregate_poi_sentiment_smoothing_and_ordering(self):
        good = aggregate_poi_sentiment([
            "Kahve harika, personel çok güler yüzlü ve tuvaletler tertemiz.",
            "Ortam ferah ve güvenli, fiyatlar gayet makul.",
        ], self.absa)
        bad = aggregate_poi_sentiment([
            "Tuvaletler çok kirli ve bakımsız, fiyatlar fahiş.",
            "Personel ilgisiz, kahve soğuk geldi.",
        ], self.absa)
        empty = aggregate_poi_sentiment([], self.absa)
        self.assertEqual(empty["overall_score"], 0.5)
        self.assertGreater(good["overall_score"], 0.65)
        self.assertLess(bad["overall_score"], 0.35)
        self.assertGreater(good["aspects"]["temizlik"], bad["aspects"]["temizlik"])

    def test_factory_auto_and_lexicon(self):
        a = get_absa_analyzer("lexicon")
        self.assertEqual(a.name, "lexicon-tr-absa")
        auto = get_absa_analyzer("auto")
        self.assertTrue(auto.name)
        with self.assertRaises(ValueError):
            get_absa_analyzer("invalid")


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.absa = LexiconABSA()
        self.pois = [
            (
                POI(
                    "P_QUICK", "Hızlı Kafe & Dinlenme", "dinlenme", 40.72, 31.46,
                    typical_min=15, open_24h=True,
                    reviews=("Servis çok hızlı, tuvaletler temiz ve otopark güvenli.",),
                ),
                0.1,
            ),
            (
                POI(
                    "P_FOOD", "Bolu Yöresel Lokanta", "yemek", 40.72, 31.461,
                    typical_min=35, open_24h=False, open_hour=8.0, close_hour=22.0,
                    reviews=("Yemekler çok lezzetli ve taze, fiyatlar makul, ortam temiz.",),
                ),
                0.2,
            ),
            (
                POI(
                    "P_TOUR", "Abant Seyir Parkı", "turizm", 40.723, 31.462,
                    typical_min=50, open_24h=False, open_hour=8.0, close_hour=20.0,
                    reviews=("Manzara muhteşem, yürüyüş alanı ferah ve aile için güvenli.",),
                ),
                0.3,
            ),
        ]

    def test_duration_and_profile_change_top_recommendation(self):
        short_quick = recommend_for_stop(self.pois, break_min=15.0, arrive_hour=10.0, profile="hizli_mola", analyzer=self.absa)
        long_tour = recommend_for_stop(self.pois, break_min=55.0, arrive_hour=15.0, profile="turistik", analyzer=self.absa)
        lunch_food = recommend_for_stop(self.pois, break_min=40.0, arrive_hour=12.5, profile="yemek_kahve", analyzer=self.absa)
        self.assertEqual(short_quick[0].poi.poi_id, "P_QUICK")
        self.assertEqual(long_tour[0].poi.poi_id, "P_TOUR")
        self.assertEqual(lunch_food[0].poi.poi_id, "P_FOOD")

    def test_closed_venue_penalized_at_night(self):
        night = recommend_for_stop(self.pois, break_min=40.0, arrive_hour=2.0, profile="yemek_kahve", analyzer=self.absa)
        self.assertEqual(night[0].poi.poi_id, "P_QUICK")
        self.assertTrue(night[0].open_now)
        closed = [r for r in night if r.poi.poi_id == "P_FOOD"][0]
        self.assertFalse(closed.open_now)
        self.assertIn("kapalı", closed.reason.lower())

    def test_absa_sentiment_drives_ranking_between_identical_pois(self):
        good = POI("G", "İyi Kafe", "kahve", 40.0, 30.0, typical_min=20, open_24h=True,
                   reviews=("Kahve harika, tuvaletler tertemiz, personel çok güler yüzlü.",))
        bad = POI("B", "Kötü Kafe", "kahve", 40.0, 30.0, typical_min=20, open_24h=True,
                  reviews=("Kahve soğuk ve bayat, tuvaletler çok kirli, fiyatlar fahiş.",))
        r_good = score_poi_for_stop(good, 0.2, 30.0, 12.0, "dengeli", self.absa)
        r_bad = score_poi_for_stop(bad, 0.2, 30.0, 12.0, "dengeli", self.absa)
        self.assertGreater(r_good.score, r_bad.score + 0.15)
        self.assertGreater(r_good.absa_score, r_bad.absa_score + 0.35)


class ComfortModeBridgeTests(unittest.TestCase):
    def test_comfort_choose_prefers_higher_break_quality_on_pareto_front(self):
        v = PROFILES["kompakt"]  # 50 kWh, 16 kWh/100 km
        s_bad = Station("S_BAD", "Zayıf Durak", 39.0, 31.0, "op", 150, True, frozenset({"CCS2"}), 10.0)
        s_good = Station("S_GOOD", "Harika Durak", 39.1, 31.0, "op", 150, True, frozenset({"CCS2"}), 10.4)
        # İki paralel durak: S_BAD biraz daha ucuz ama 3 dk yavaş; S_GOOD biraz daha pahalı ama 3 dk hızlı değil -> Pareto cephesinde ikisi de var
        km = np.array([
            [0, 300, 150, 152],
            [300, 0, 150, 152],
            [150, 150, 0, 20],
            [152, 152, 20, 0],
        ], dtype=float)
        mins = np.array([
            [0, 200, 100, 99],
            [200, 0, 100, 99],
            [100, 100, 0, 15],
            [99, 99, 15, 0],
        ], dtype=float)
        net = Network((39.0, 30.0), (39.0, 33.0), [s_bad, s_good], km, mins)
        front = search(net, v, 65.0, ConstantWaiting(5.0), Params(eps_min=0.0, eps_try=0.0, eps_soc=0.0))
        self.assertGreaterEqual(len(front), 2)
        b_scores = {"S_BAD": 0.25, "S_GOOD": 0.92}
        chosen_comfort = choose(front, "comfort", vot_try_per_hour=300.0, break_scores=b_scores, net=net)
        self.assertGreater(route_break_quality(chosen_comfort, net, b_scores), 0.85)

    def test_plan_trip_comfort_mode_returns_stop_recommendations(self):
        net = synthetic_corridor(420, 10, seed=3)
        res = plan_trip(
            net, PROFILES["orta"], 60.0, SyntheticHourly(), Params(depart_hour=12.0),
            how="comfort", with_baselines=False, break_profile="yemek_kahve", mc_n=20,
        )
        self.assertTrue(res["feasible"])
        self.assertIsNotNone(res["chosen"]["break_quality"])
        self.assertEqual(res["world"]["break_profile"], "yemek_kahve")
        self.assertEqual(len(res["stop_recommendations"]), res["chosen"]["stops"])
        for stop_rec in res["stop_recommendations"]:
            self.assertGreater(len(stop_rec["recommendations"]), 0)
            first = stop_rec["recommendations"][0]
            self.assertIn("aspects", first)
            self.assertTrue(first["reason"])
        scores, _, _ = station_break_scores(net, profile="aile")
        self.assertEqual(len(scores), len(net.stations))
        self.assertIn("yemek_kahve", BREAK_PROFILES)


class FetchPOIScriptTests(unittest.TestCase):
    def test_cluster_stations_and_batch_query(self):
        from scripts.fetch_poi import build_batch_query, cluster_stations

        stations = [
            {"lat": 40.7200, "lon": 31.4600, "dc": True, "corridor_km": 1.0},
            {"lat": 40.7210, "lon": 31.4610, "dc": True, "corridor_km": 2.0},  # < 2.5 km, kümelenmeli
            {"lat": 40.9000, "lon": 31.8000, "dc": False, "corridor_km": 0.5},
        ]
        centers = cluster_stations(stations, min_sep_km=2.5, max_clusters=10)
        self.assertEqual(len(centers), 2)
        self.assertAlmostEqual(centers[0][0], 40.7200, places=4)
        q = build_batch_query(centers, radius_m=1200)
        self.assertIn("[out:json][timeout:30];", q)
        self.assertIn("nwr[\"amenity\"", q)
        self.assertIn("out center;", q)


class Issue31RealABSAAndStatsTests(unittest.TestCase):
    def test_tfidf_linear_absa_learns_turkish_sentiment_and_analyzes(self):
        from yolenerji.nlp_absa import TfidfLinearABSA

        texts = [
            "Tuvaletler tertemiz, kahvesi harika ve personel güler yüzlü.",
            "Yemekler çok lezzetli, ortam ferah ve fiyatlar uygun.",
            "Manzara muhteşem, yürüyüş alanı temiz ve sakin.",
            "Tuvaletler çok kirli ve bakımsız, koku berbat.",
            "Fiyatlar fahiş ve kazık, personel kaba ve ilgisiz.",
            "Kahve soğuk ve bayat, servis çok yavaş, hiç beğenmedim.",
            "Tesis otoyol kenarında yer alıyor, otopark mevcut.",
            "Müze saat dokuzda açılıyor ve bilet gişesi girişte.",
            "İçeride self servis düzeni ve masa sandalyeler var.",
        ] * 4
        aspects = ["temizlik", "yemek_kahve", "ortam_guvenlik", "temizlik", "fiyat", "yemek_kahve", "ortam_guvenlik", "servis", "servis"] * 4
        labels = ["positive", "positive", "positive", "negative", "negative", "negative", "neutral", "neutral", "neutral"] * 4
        for loss in ("softmax", "svm"):
            clf = TfidfLinearABSA(loss=loss, max_features=300, epochs=40, lr=0.08, seed=7)
            clf.fit(texts, aspects, labels)
            pol_pos, sc_pos = clf.predict_aspect_polarity("Tuvaletler tertemiz ve kahvesi harika!", "temizlik")
            pol_neg, sc_neg = clf.predict_aspect_polarity("Tuvaletler çok kirli, fiyatlar fahiş ve berbat!", "temizlik")
            self.assertEqual(pol_pos, "positive")
            self.assertEqual(pol_neg, "negative")
            self.assertGreater(sc_pos, sc_neg + 0.3)
            analysis = clf.analyze("Kahvesi harika ama tuvaletler kirli.")
            self.assertEqual(analysis.backend, clf.name)

    def test_stats_eval_mcnemar_wilcoxon_and_bootstrap(self):
        from yolenerji.stats_eval import bootstrap_ci, mcnemar_test, wilcoxon_signed_rank

        y = ["positive"] * 30
        a = ["positive"] * 10 + ["negative"] * 20
        b = ["positive"] * 28 + ["negative"] * 2
        mc = mcnemar_test(y, a, b)
        self.assertEqual(mc["n01"], 18)
        self.assertEqual(mc["n10"], 0)
        self.assertTrue(mc["significant_005"])
        self.assertLess(mc["p_value"], 0.001)

        wx = wilcoxon_signed_rank([10, 12, 14, 16, 18, 20, 22, 24], [5, 6, 7, 8, 9, 10, 11, 12])
        self.assertTrue(wx["significant_005"])

        lo, hi = bootstrap_ci(y, b, lambda yt, yp: sum(t == p for t, p in zip(yt, yp)) / len(yt), n_boot=100)
        self.assertLessEqual(lo, hi)
        self.assertGreater(lo, 0.7)

    def test_rich_osm_metadata_roundtrip_and_4obj_break_search(self):
        el = {
            "type": "node",
            "id": 999,
            "lat": 40.72,
            "lon": 31.46,
            "tags": {
                "name": "Bolu Highway Kafe",
                "amenity": "cafe",
                "wheelchair": "yes",
                "internet_access": "wlan",
                "outdoor_seating": "yes",
                "cuisine": "coffee_shop",
                "brand": "Starbucks",
            },
        }
        p = normalize_osm_poi(el)
        self.assertTrue(p.wheelchair)
        self.assertTrue(p.wifi)
        self.assertTrue(p.outdoor_seating)
        self.assertEqual(p.brand, "Starbucks")
        self.assertEqual(p.osm_tag_count, 7)

        # 4-ölçütlü arama: biraz daha pahalı ve yavaş ama yüksek mola kaliteli durak budanmamalı!
        v = PROFILES["kompakt"]
        s_fast_bad = Station("S_FAST_BAD", "Düşük Kalite", 39.0, 31.0, "op", 150, True, frozenset({"CCS2"}), 10.0)
        s_slow_good = Station("S_SLOW_GOOD", "Yüksek Kalite", 39.1, 31.0, "op", 150, True, frozenset({"CCS2"}), 10.5)
        km = np.array([[0, 300, 150, 154], [300, 0, 150, 154], [150, 150, 0, 20], [154, 154, 20, 0]], dtype=float)
        mins = np.array([[0, 200, 100, 104], [200, 0, 100, 104], [100, 100, 0, 15], [104, 104, 15, 0]], dtype=float)
        net = Network((39.0, 30.0), (39.0, 33.0), [s_fast_bad, s_slow_good], km, mins)
        b_scores = {"S_FAST_BAD": 0.25, "S_SLOW_GOOD": 0.95}
        front_3d = search(net, v, 65.0, ConstantWaiting(5.0), Params(eps_min=0.0, eps_try=0.0, eps_soc=0.0))
        front_4d = search(net, v, 65.0, ConstantWaiting(5.0), Params(eps_min=0.0, eps_try=0.0, eps_soc=0.0), break_scores=b_scores)
        # 3D aramada S_SLOW_GOOD hem daha yavaş hem daha pahalı olduğu için elenir; 4D aramada korunur!
        self.assertEqual(len(front_3d), 1)
        self.assertGreaterEqual(len(front_4d), 2)
        chosen = choose(front_4d, "comfort", vot_try_per_hour=300.0, break_scores=b_scores, net=net, break_value_try=450.0)
        self.assertGreater(route_break_quality(chosen, net, b_scores), 0.90)


if __name__ == "__main__":
    unittest.main()
