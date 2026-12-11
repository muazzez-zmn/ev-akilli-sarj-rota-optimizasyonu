"""v4 #30 Türkçe Doğal Dil Anlama (NLU) asistanı birim ve API testleri."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yolenerji.nlu_assistant import parse_turkish_query, tool_schema  # noqa: E402

try:
    import api as yolenerji_api  # noqa: E402
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False


class TurkishNLUTests(unittest.TestCase):
    def test_complex_turkish_trip_query_extracts_all_slots(self):
        q = "Ocak ayında sabah 7'de İstanbul'dan Ankara'ya kompakt araçla %65 şarjla ailece çıkacağız, mola kalitesi yüksek olsun"
        res = parse_turkish_query(q)
        self.assertEqual(res.intent, "plan_trip")
        self.assertEqual(res.slots["scenario"], "istanbul-ankara")
        self.assertEqual(res.slots["month"], 1)
        self.assertEqual(res.slots["departure_hour"], 7.0)
        self.assertEqual(res.slots["vehicle"], "kompakt")
        self.assertEqual(res.slots["soc"], 65.0)
        self.assertEqual(res.slots["break_profile"], "aile")
        self.assertEqual(res.slots["mode"], "comfort")
        self.assertGreaterEqual(res.confidence, 0.95)

    def test_road_damage_and_ml_waiting_and_evening_hour(self):
        q = "Ankara'dan Antalya'ya akşam 6'da %75 şarjla en güvenli rotayı bul, Toroslar ağır çukur 70 km/s, sinir ağı bekleme kullansın"
        res = parse_turkish_query(q)
        self.assertEqual(res.intent, "plan_trip")
        self.assertEqual(res.slots["scenario"], "ankara-antalya")
        self.assertEqual(res.slots["departure_hour"], 18.0)
        self.assertEqual(res.slots["mode"], "robust")
        self.assertEqual(res.slots["road_rdi"], 0.75)
        self.assertEqual(res.slots["speed_limit_kmh"], 70.0)
        self.assertEqual(res.slots["waiting_model"], "ml_nn")

    def test_other_intents_whatif_review_and_vision(self):
        wi = parse_turkish_query("Başlangıç şarjım %100 olsaydı ne olurdu?")
        self.assertEqual(wi.intent, "what_if")
        self.assertEqual(wi.slots["soc"], 100.0)

        rev = parse_turkish_query("Bu yorumu analiz et: Kahvesi harika ama tuvaletler kirli.")
        self.assertEqual(rev.intent, "analyze_review")
        self.assertEqual(rev.review_text, "Kahvesi harika ama tuvaletler kirli.")

        vis = parse_turkish_query("Dashcam fotoğrafında Bolu yolu hasarlarını YOLO ile tespit et")
        self.assertEqual(vis.intent, "detect_road")
        self.assertEqual(vis.sample_scene, "bolu_cracks")

    def test_guardrail_clamps_soc_and_exposes_tool_schema(self):
        res = parse_turkish_query("Şarjım %5 ile İstanbul'dan İzmir'e git")
        self.assertEqual(res.slots["soc"], 20.0)  # alt sınır koruması
        schema = tool_schema()
        self.assertEqual(schema["name"], "yolenerji_plan_trip")
        self.assertIn("waiting_model", schema["parameters"]["properties"])
        with self.assertRaises(ValueError):
            parse_turkish_query("   ")

    def test_ood_rejection_typo_repair_81_cities_and_multiturn_context(self):
        # 1) Kapsam dışı (OOD) sorguda uydurma rota üretmeden güvenli reddetme
        ood = parse_turkish_query("Yarın İstanbul'da yağmur yağacak mı hava durumu tahmini ver")
        self.assertEqual(ood.intent, "out_of_domain")
        self.assertEqual(ood.extracted_keys, ())
        self.assertIn("kapsamı dışında", ood.reply.lower())

        # 2) Yazım hatası düzeltme + 81 il + gerçek EV modeli çıkarımı
        typo = parse_turkish_query("istanbldan samsna togg uzun menzil ile %75 sarjla yolda kalmadan gidelim")
        self.assertEqual(typo.intent, "plan_trip")
        self.assertEqual(typo.slots["origin_city"], "İstanbul")
        self.assertEqual(typo.slots["dest_city"], "Samsun")
        self.assertEqual(typo.slots["vehicle"], "togg_t10x_v2")
        self.assertEqual(typo.slots["soc"], 75.0)
        self.assertEqual(typo.slots["mode"], "robust")

        # 3) Çok-turlu bağlam koruma: önceki rotayı koruyup "peki kışın olsaydı?" takibi
        turn2 = parse_turkish_query("Peki kışın ocak ayında olsaydı ne olurdu?", defaults=typo.slots)
        self.assertEqual(turn2.intent, "what_if")
        self.assertEqual(turn2.slots["origin_city"], "İstanbul")
        self.assertEqual(turn2.slots["dest_city"], "Samsun")
        self.assertEqual(turn2.slots["vehicle"], "togg_t10x_v2")
        self.assertEqual(turn2.slots["month"], 1)

        # 4) Eksik şehirde netleştirme sorusu
        amb = parse_turkish_query("En ucuz şarj rotası planla")
        self.assertTrue(amb.needs_clarification)
        self.assertTrue(amb.clarification_question)


@unittest.skipUnless(HAS_FLASK, "Flask kurulu değil")
class AssistantAPITests(unittest.TestCase):
    def setUp(self):
        self.client = yolenerji_api.app.test_client()

    def test_assistant_endpoint_validation_and_parsing(self):
        r_bad = self.client.post("/api/assistant", json={"query": ""})
        self.assertEqual(r_bad.status_code, 400)

        r = self.client.post("/api/assistant", json={
            "query": "Bursa'dan Ankara'ya tam dolu şarjla en ucuz rota, GBDT bekleme kullansın",
            "defaults": {"month": 7},
        })
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["intent"], "plan_trip")
        self.assertEqual(d["slots"]["scenario"], "bursa-ankara")
        self.assertEqual(d["slots"]["soc"], 100.0)
        self.assertEqual(d["slots"]["mode"], "cheapest")
        self.assertEqual(d["slots"]["waiting_model"], "ml_gbdt")
        self.assertEqual(d["slots"]["month"], 7)


if __name__ == "__main__":
    unittest.main()
