"""v4 #30 Deneyi: Türkçe Doğal Dil Anlama (NLU) — 24 sorguluk niyet ve slot çıkarımı değerlendirmesi.

Çıktılar: `results/v4_nlu_eval.csv` ve `results/v4_nlu_eval.md`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.nlu_assistant import parse_turkish_query  # noqa: E402

RESULTS_DIR = ROOT / "results"

NLU_BENCHMARK: list[tuple[str, str, dict]] = [
    ("Ocak ayında sabah 7'de İstanbul'dan Ankara'ya kompakt araçla %65 şarjla ailece çıkacağız, mola kalitesi yüksek olsun",
     "plan_trip", {"scenario": "istanbul-ankara", "month": 1, "departure_hour": 7.0, "vehicle": "kompakt", "soc": 65.0, "break_profile": "aile", "mode": "comfort"}),
    ("Temmuz'da İstanbul'dan İzmir'e orta araçla %80 şarjla en hızlı rotayı planla",
     "plan_trip", {"scenario": "istanbul-izmir", "month": 7, "vehicle": "orta", "soc": 80.0, "mode": "fastest"}),
    ("Ankara'dan Antalya'ya akşam 6'da yüzde 75 şarjla en ucuz rotayı bul",
     "plan_trip", {"scenario": "ankara-antalya", "departure_hour": 18.0, "soc": 75.0, "mode": "cheapest"}),
    ("Bursa'dan Ankara'ya uzun menzil araçla tam dolu çıkacağım, en yeşil rota olsun",
     "plan_trip", {"scenario": "bursa-ankara", "vehicle": "uzun", "soc": 100.0, "mode": "greenest"}),
    ("Kışın İstanbul'dan Ankara'ya yedek istasyonlu güvenli rota lazım, 08:30 kalkış",
     "plan_trip", {"scenario": "istanbul-ankara", "month": 1, "mode": "robust", "departure_hour": 8.5}),
    ("İzmir'e giderken yemek ve kahve molası verebileceğimiz dengeli bir plan yap",
     "plan_trip", {"scenario": "istanbul-izmir", "break_profile": "yemek_kahve", "mode": "balanced"}),
    ("Antalya'ya çocuklarla gideceğiz, mola kalitesi iyi olsun, sinir ağı bekleme kullansın",
     "plan_trip", {"scenario": "ankara-antalya", "break_profile": "aile", "mode": "comfort", "waiting_model": "ml_nn"}),
    ("Bursa Ankara arası hızlı mola ile acele gitmem lazım, şarjım 90",
     "plan_trip", {"scenario": "bursa-ankara", "break_profile": "hizli_mola", "mode": "fastest", "soc": 90.0}),
    ("Yazın öğlen İstanbul'dan İzmir'e turistik gezi molalı rota çıkar",
     "plan_trip", {"scenario": "istanbul-izmir", "month": 7, "departure_hour": 12.5, "break_profile": "turistik"}),
    ("Bolu yolunda çatlak ve bozuk yol var, 80 km/s hızla İstanbul Ankara rotası hesapla",
     "plan_trip", {"scenario": "istanbul-ankara", "road_rdi": 0.45, "speed_limit_kmh": 80.0}),
    ("Toroslar tarafı çok bozuk ve ağır çukur var, 70 km/s ile Ankara Antalya rotası",
     "plan_trip", {"scenario": "ankara-antalya", "road_rdi": 0.75, "speed_limit_kmh": 70.0}),
    ("Gece 11'de İstanbul'dan Ankara'ya GBDT bekleme modeliyle ekonomik rota",
     "plan_trip", {"scenario": "istanbul-ankara", "departure_hour": 23.0, "waiting_model": "ml_gbdt", "mode": "cheapest"}),
    ("Nisan ayında bahar havasında Bursa'dan Ankara'ya %55 şarjla dayanıklı rota",
     "plan_trip", {"scenario": "bursa-ankara", "month": 4, "soc": 55.0, "mode": "robust"}),
    ("Karbon salımı en düşük rotayı göster, İstanbul'dan İzmir'e saat 14:15 çıkış",
     "plan_trip", {"scenario": "istanbul-izmir", "mode": "greenest", "departure_hour": 14.25}),
    # what_if
    ("Başlangıç şarjım %100 olsaydı ne olurdu?", "what_if", {"soc": 100.0}),
    ("İstanbul'dan Ankara'ya 18:00 yerine sabah 7'de çıksaydım ne olurdu?", "what_if", {"scenario": "istanbul-ankara", "departure_hour": 7.0}),
    ("Bu rota neden seçildi, karşı olgusal olarak açıkla", "what_if", {}),
    ("Kışın Ocak ayında gitseydik ne olurdu? Ankara Antalya", "what_if", {"month": 1, "scenario": "ankara-antalya"}),
    ("What-if analizi çalıştır, Bursa'dan Ankara'ya %70 şarjla", "what_if", {"scenario": "bursa-ankara", "soc": 70.0}),
    # analyze_review
    ("Bu yorumu analiz et: Kahvesi harika ama tuvaletler çok kirli.", "analyze_review", {}),
    ("Yorum analizi yap: Yemekler lezzetli ve fiyatlar makul, personel güler yüzlü.", "analyze_review", {}),
    ("ABSA ile değerlendir: Otopark karanlık ve servis çok yavaştı.", "analyze_review", {}),
    # detect_road
    ("Dashcam fotoğrafında Bolu yolu hasarlarını YOLO ile tespit et", "detect_road", {"road_rdi": 0.45}),
    ("Toroslar kamera görüntüsünü YOLO ile tara ve çukurları algıla", "detect_road", {"road_rdi": 0.75}),
]


def evaluate_nlu() -> pd.DataFrame:
    t0 = time.perf_counter()
    intent_ok = 0
    tp = fp = fn = 0
    exact_match = 0

    for query, gold_intent, gold_slots in NLU_BENCHMARK:
        res = parse_turkish_query(query)
        if res.intent == gold_intent:
            intent_ok += 1
        pred_slots = {k: res.slots[k] for k in res.extracted_keys}
        if res.intent == gold_intent and all(pred_slots.get(k) == v for k, v in gold_slots.items()):
            exact_match += 1
        for k, v in gold_slots.items():
            if pred_slots.get(k) == v:
                tp += 1
            else:
                fn += 1
        for k, v in pred_slots.items():
            if k not in gold_slots:
                fp += 1

    ms = (time.perf_counter() - t0) * 1000.0 / len(NLU_BENCHMARK)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    return pd.DataFrame([{
        "veri_seti": "builtin_tr_nlu_24",
        "sorgu_sayisi": len(NLU_BENCHMARK),
        "niyet_dogrulugu_pct": round(100.0 * intent_ok / len(NLU_BENCHMARK), 1),
        "slot_precision": round(prec, 4),
        "slot_recall": round(rec, 4),
        "slot_f1": round(f1, 4),
        "tam_eslesme_pct": round(100.0 * exact_match / len(NLU_BENCHMARK), 1),
        "ort_gecikme_ms": round(ms, 3),
    }])


def main():
    df = evaluate_nlu()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_nlu_eval.csv", index=False)
    cols = list(df.columns)
    md = [
        "# v4 #30 — Türkçe Doğal Dil Anlama (NLU) Niyet & Kısıt Çıkarımı Değerlendirmesi",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
        "| " + " | ".join(str(df.iloc[0][c]) for c in cols) + " |",
    ]
    (RESULTS_DIR / "v4_nlu_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== Türkçe NLU Değerlendirmesi (24 Sorgu) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
