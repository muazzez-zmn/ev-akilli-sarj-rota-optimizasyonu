"""Issue #34 Deneyi: 105 Zorlayıcı Türkçe Sorguda Nöro-Sembolik NLU 3'lü Ablasyonu.

Kapsam:
  * 35 `plan_trip` (yazım hataları, günlük konuşma Türkçesi, 81 il, 12 gerçek EV modeli)
  * 20 `what_if` (çok-turlu takip, dolaylı karşı-olgusal sorular)
  * 15 `analyze_review` (doğal tesis/kafe yorumu değerlendirme talepleri)
  * 15 `detect_road` (dashcam / kamera / asfalt hasarı ve trafik levhası talepleri)
  * 20 `out_of_domain` (hava durumu, döviz, spor, yemek tarifi, kod, sağlık, genel sohbet)

Kıyaslanan 3 sistem (aynı 105 sorguda, eğitim tohumlarından tamamen bağımsız):
  1. `Regex-Only` (eski saf kural baz çizgisi; OOD yok, bulanık şehir düzeltme yok)
  2. `Neural-Only` (Türkçe Alt-Kelime Char+Word MLP sinir ağı; sembolik kural birleştirme yok)
  3. `Neuro-Symbolic Hybrid` (Sinirsel MLP + 81-İl Bulanık & Fiziksel Guardrail)

Çıktılar (`results/`):
  * v4_nlu_eval.csv / .md — Intent Accuracy, Intent Macro-F1, 95% CI, OOD Rejection F1, Slot F1, McNemar p, ms/sorgu
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.nlu_assistant import INTENTS, parse_turkish_query  # noqa: E402
from yolenerji.stats_eval import bootstrap_ci, format_p_value, mcnemar_test  # noqa: E402

RESULTS_DIR = ROOT / "results"

# 105 zorlayıcı, gerçekçi ve alan-dışı (OOD) Türkçe değerlendirme sorgusu
ADVERSARIAL_BENCHMARK: list[tuple[str, str, dict]] = [
    # ---- 35 plan_trip (yazım hatası, günlük dil, 81 il, gerçek EV modelleri) ----
    ("istanbldan ankaraya %45 sarjla cikicam en hizli rota ne", "plan_trip", {"scenario": "istanbul-ankara", "soc": 45.0, "mode": "fastest"}),
    ("Ocak ayında sabah 7'de İstanbul'dan Ankara'ya kompakt araçla %65 şarjla ailece çıkacağız", "plan_trip", {"scenario": "istanbul-ankara", "vehicle": "kompakt", "soc": 65.0, "departure_hour": 7.0, "month": 1, "break_profile": "aile"}),
    ("Togg T10X V2 ile İzmir'den Antalya'ya %80 batarya ile gidiyoruz", "plan_trip", {"origin_city": "İzmir", "dest_city": "Antalya", "vehicle": "togg_t10x_v2", "soc": 80.0}),
    ("çoluk çocuk rahat yemek yiyelim, yolda kalmayalım, İstanbul'dan Samsun'a gideceğiz", "plan_trip", {"origin_city": "İstanbul", "dest_city": "Samsun", "mode": "robust", "break_profile": "aile"}),
    ("eskisehrden izmire togg v1 ile %70 sarjla en ucuz rota", "plan_trip", {"origin_city": "Eskişehir", "dest_city": "İzmir", "vehicle": "togg_t10x_v1", "soc": 70.0, "mode": "cheapest"}),
    ("Tesla Model Y Long Range aracımla Ankara'dan Gaziantep'e saat 08:30'da yola çıkacağım", "plan_trip", {"origin_city": "Ankara", "dest_city": "Gaziantep", "vehicle": "tesla_model_y_lr", "departure_hour": 8.5}),
    ("BYD Atto 3 ile Bursa'dan Antalya'ya yazın öğlen çıkalım, mola kalitesi yüksek olsun", "plan_trip", {"origin_city": "Bursa", "dest_city": "Antalya", "vehicle": "byd_atto3", "month": 7, "departure_hour": 12.5, "mode": "comfort"}),
    ("ankarya gitmem lazim istanbuldan, acelem var %90 sarj", "plan_trip", {"scenario": "istanbul-ankara", "soc": 90.0, "mode": "fastest"}),
    ("Renault Megane E-Tech ile İstanbul'dan Edirne'ye en çevreci güzergah", "plan_trip", {"origin_city": "İstanbul", "dest_city": "Edirne", "vehicle": "renault_megane_etech", "mode": "greenest"}),
    ("Hyundai Ioniq 5 ile İstanbul'dan Adana'ya tam dolu bataryayla çıkıyoruz", "plan_trip", {"origin_city": "İstanbul", "dest_city": "Adana", "vehicle": "hyundai_ioniq5_lr", "soc": 100.0}),
    ("Volvo EX30 ile Ankara'dan Konya'ya kışın %60 şarjla gidebilir miyim", "plan_trip", {"origin_city": "Ankara", "dest_city": "Konya", "vehicle": "volvo_ex30_er", "month": 1, "soc": 60.0}),
    ("MG4 ile İstanbul'dan İzmir'e akşam 6'da çıkacağım, sinir ağı bekleme kullansın", "plan_trip", {"scenario": "istanbul-izmir", "vehicle": "mg4_comfort", "departure_hour": 18.0, "waiting_model": "ml_nn"}),
    ("samsna gidicem ankaradan, %55 sarj var, yolda kalmamak onemli", "plan_trip", {"origin_city": "Ankara", "dest_city": "Samsun", "soc": 55.0, "mode": "robust"}),
    ("Bursa'dan Ankara'ya GBDT bekleme tahminiyle %70 şarjla dengeli rota", "plan_trip", {"scenario": "bursa-ankara", "waiting_model": "ml_gbdt", "soc": 70.0, "mode": "balanced"}),
    ("Toroslar tarafı çok bozuk ve 70 km/s levhası var, Ankara Antalya güvenli rota", "plan_trip", {"scenario": "ankara-antalya", "road_rdi": 0.75, "speed_limit_kmh": 70.0, "mode": "robust"}),
    ("Bolu yolunda çatlaklar var 80 km/s hızla İstanbul Ankara planı", "plan_trip", {"scenario": "istanbul-ankara", "road_rdi": 0.45, "speed_limit_kmh": 80.0}),
    ("Turistik manzaralı molalarla Bursa'dan Ankara'ya Nisan ayında yolculuk", "plan_trip", {"scenario": "bursa-ankara", "break_profile": "turistik", "month": 4}),
    ("Gece 11'de İstanbul'dan İzmir'e durmadan hızlı mola ile çıkacağız", "plan_trip", {"scenario": "istanbul-izmir", "departure_hour": 23.0, "break_profile": "hizli_mola"}),
    ("Kocaeli'den Kayseri'ye Togg uzun menzil ile %85 şarjla seyahat", "plan_trip", {"origin_city": "Kocaeli", "dest_city": "Kayseri", "vehicle": "togg_t10x_v2", "soc": 85.0}),
    ("Trabzon'dan Erzurum'a Şubat ayında %90 şarjla risksiz rota", "plan_trip", {"origin_city": "Trabzon", "dest_city": "Erzurum", "month": 2, "soc": 90.0, "mode": "robust"}),
    ("Tesla Model Y ile İstanbul'dan Bursa'ya kahvaltı molalı yolculuk", "plan_trip", {"origin_city": "İstanbul", "dest_city": "Bursa", "vehicle": "tesla_model_y_rwd", "break_profile": "yemek_kahve"}),
    ("Muğla'dan Denizli'ye %50 şarjla en ekonomik şekilde nasıl giderim", "plan_trip", {"origin_city": "Muğla", "dest_city": "Denizli", "soc": 50.0, "mode": "cheapest"}),
    ("Adana'dan Mersin'e değil de Gaziantep'e gideceğiz, %65 şarj", "plan_trip", {"soc": 65.0}),
    ("Konya'dan Antalya'ya Ağustos sıcağında öğlen 13:30'da yola çıkalım", "plan_trip", {"origin_city": "Konya", "dest_city": "Antalya", "month": 8, "departure_hour": 13.5}),
    ("Diyarbakır'dan Şanlıurfa'ya %75 batarya ile en hızlı şarj durakları", "plan_trip", {"origin_city": "Diyarbakır", "dest_city": "Şanlıurfa", "soc": 75.0, "mode": "fastest"}),
    ("Çanakkale'den İzmir'e sonbaharda keyifli mola vererek inelim", "plan_trip", {"origin_city": "Çanakkale", "dest_city": "İzmir", "month": 10, "mode": "comfort"}),
    ("Sakarya'dan Bolu'ya %40 şarjla çıkacağım, sentetik bekleme olsun", "plan_trip", {"origin_city": "Sakarya", "dest_city": "Bolu", "soc": 40.0, "waiting_model": "synthetic"}),
    ("uzun menzil suv ile istanbul izmir %80 sarjla sabah 9da", "plan_trip", {"scenario": "istanbul-izmir", "vehicle": "uzun", "soc": 80.0, "departure_hour": 9.0}),
    ("Sivas'tan Malatya'ya Aralık ayında %85 şarjla güvenli rota planla", "plan_trip", {"origin_city": "Sivas", "dest_city": "Malatya", "month": 12, "soc": 85.0, "mode": "robust"}),
    ("Karnımız acıktı, Ankara'dan Eskişehir'e giderken güzel lokanta molalı şarj", "plan_trip", {"origin_city": "Ankara", "dest_city": "Eskişehir", "break_profile": "yemek_kahve"}),
    ("Aydın'dan Muğla'ya %60 batarya ve doğa dostu en yeşil rota", "plan_trip", {"origin_city": "Aydın", "dest_city": "Muğla", "soc": 60.0, "mode": "greenest"}),
    ("Tekirdağ'dan İstanbul'a saat 17:45'te %35 şarjla dönüyorum", "plan_trip", {"origin_city": "Tekirdağ", "dest_city": "İstanbul", "departure_hour": 17.75, "soc": 35.0}),
    ("Hatay'dan Adana'ya Haziran'da %70 şarjla hızlıca geçelim", "plan_trip", {"origin_city": "Hatay", "dest_city": "Adana", "month": 6, "soc": 70.0, "mode": "fastest"}),
    ("Kayseri'den Nevşehir'e turistik gezi rotası, %80 şarj", "plan_trip", {"origin_city": "Kayseri", "dest_city": "Nevşehir", "break_profile": "turistik", "soc": 80.0}),
    ("Ordu'dan Trabzon'a akşam 7'de %65 şarjla en hesaplı rota", "plan_trip", {"origin_city": "Ordu", "dest_city": "Trabzon", "departure_hour": 19.0, "soc": 65.0, "mode": "cheapest"}),

    # ---- 20 what_if (karşı-olgusal / takip / XAI açıklaması) ----
    ("Peki başlangıç şarjım %100 olsaydı ne kadar zaman kazanırdım?", "what_if", {"soc": 100.0}),
    ("Kışın Ocak ayında gitseydik tüketim nasıl değişirdi?", "what_if", {"month": 1}),
    ("Bu rota neden seçildi, bana gerekçesini açıkla", "what_if", {}),
    ("What-if karşı olgusal senaryoları Bursa Ankara için çalıştır", "what_if", {"scenario": "bursa-ankara"}),
    ("Eğer akşam 18:00'de çıksaydık kuyruk beklemesi ne olurdu?", "what_if", {"departure_hour": 18.0}),
    ("Yol ağır çukurlu olsaydı durak sayısı değişir miydi?", "what_if", {"road_rdi": 0.75}),
    ("Mola kalitesi yerine en ucuzu tercih etseydik fark ne olurdu?", "what_if", {"mode": "cheapest"}),
    ("Peki yazın Temmuz'da olsaydı kaç TL daha az öderdik?", "what_if", {"month": 7}),
    ("Neden bu durak seçildi, alternatif durakla kıyaslar mısın?", "what_if", {}),
    ("Şarjım %50 yerine %90 başlasaydı tek durakta biter miydi?", "what_if", {}),
    ("Karşı-olgusal duyarlılık analizini çalıştır", "what_if", {}),
    ("Peki Togg yerine Tesla Model Y ile çıksaydık ne değişirdi?", "what_if", {"vehicle": "tesla_model_y_rwd"}),
    ("Hız sınırı 80 km/s olsaydı yolculuk kaç dakika uzardı?", "what_if", {"speed_limit_kmh": 80.0}),
    ("Yedek istasyon kısıtı ekleseydik varış olasılığı ne olurdu?", "what_if", {"mode": "robust"}),
    ("Seçilen rotanın diğer Pareto seçeneklerinden üstünlüğü nedir açıkla", "what_if", {}),
    ("Akşam yerine sabah 07:00'de çıksaydım ne kadar fark ederdi?", "what_if", {"departure_hour": 7.0}),
    ("Kış şartlarında batarya yıpranması nasıl değişirdi ne olurdu?", "what_if", {"month": 1}),
    ("Peki İstanbul Ankara rotasında %20 fazla şarjla çıksaydık?", "what_if", {"scenario": "istanbul-ankara", "soc": 20.0}),
    ("Ne olurdu analizi: en yeşil moda geçsek kaç kg CO2 düşer?", "what_if", {"mode": "greenest"}),
    ("Bu kararın XAI karşı olgusal özetini göster", "what_if", {}),

    # ---- 15 analyze_review (Türkçe tesis/kafe ABSA değerlendirme) ----
    ("Yorumu analiz et: Kahvesi harika ama tuvaletler çok kirli ve fiyatlar pahalı.", "analyze_review", {}),
    ("Şu dinlenme tesisi yorumunu puanla: Yemekler lezzetliydi, personel çok ilgili.", "analyze_review", {}),
    ("ABSA duygu analizi yap: Otopark karanlıktı ama çay sıcak ve tazeydi.", "analyze_review", {}),
    ("Müşteri yorumunu değerlendir: Servis berbat, bizi yarım saat beklettiler.", "analyze_review", {}),
    ("Bu kafe hakkında yazılan yorumu incele: Ortam çok ferah, çocuk alanı temiz.", "analyze_review", {}),
    ("yorum: Tuvaletler tertemizdi fakat tatlı ücretleri fahiş geldi.", "analyze_review", {}),
    ("Tesis yorumunun 5 boyutlu duygu skorunu çıkar: Her şey ortalama ve sakin.", "analyze_review", {}),
    ("Restoran yorumunu analiz eder misin: Köfte enfes ama hesap kazıktı.", "analyze_review", {}),
    ("Şu yorumdaki temizlik ve fiyat duygusunu bul: Lavabo pis, kahve ucuz.", "analyze_review", {}),
    ("yorum analiz: Ailece çok rahat ettik, otopark güvenli ve servis hızlı.", "analyze_review", {}),
    ("Duygu analizi: Manzara harikaydı ancak çalışanlar oldukça kabaydı.", "analyze_review", {}),
    ("Bu tesis değerlendirmesini puanlar mısın: Kahvaltı zayıftı, çay bayattı.", "analyze_review", {}),
    ("ABSA ile şu yorumu çöz: Fiyatlar makul, personel güler yüzlü, hijyen süper.", "analyze_review", {}),
    ("Mekân yorumu analizi: Gece aydınlatma iyi ama yemek porsiyonu küçük.", "analyze_review", {}),
    ("Şu yorumu değerlendir: Şarj olurken beklemek için harika sakin bir kafe.", "analyze_review", {}),

    # ---- 15 detect_road (dashcam / kamera / YOLO yol hasarı & levha) ----
    ("Dashcam fotoğrafını tara, yolda çukur var mı tespit et", "detect_road", {}),
    ("Ön kamera görüntüsünde YOLO ile yol hasarı ve levha algıla", "detect_road", {}),
    ("Bolu Dağı dashcam fotoğrafını analiz et, RDI skoru çıkar", "detect_road", {"road_rdi": 0.45}),
    ("Toroslar yol fotoğrafına bak, ağır çukur ve hız sınırı tespit et", "detect_road", {"road_rdi": 0.75}),
    ("Kameradaki asfalt çatlaklarını tara ve yuvarlanma direncini hesapla", "detect_road", {"road_rdi": 0.45}),
    ("Yol fotoğrafındaki trafik işaretlerini ve çukurları YOLO ile bul", "detect_road", {}),
    ("Temiz asfalt dashcam görüntüsünü analiz et", "detect_road", {"road_rdi": 0.0}),
    ("Ön kameradan gelen kareyi tara, 80 km/s levhası var mı bak", "detect_road", {"speed_limit_kmh": 80.0}),
    ("Dashcam video karelerinde yol bozulması tespiti çalıştır", "detect_road", {}),
    ("Fotoğrafı incele ve asfalt hasar indeksini hesapla", "detect_road", {}),
    ("YOLO nesne tespitiyle yol yüzeyindeki timsah çatlaklarını algıla", "detect_road", {"road_rdi": 0.45}),
    ("Kamera görüntüsünden çukur ve yol çalışması levhası tara", "detect_road", {"road_rdi": 0.45}),
    ("Dashcam sahnesini analiz et, sürüş güvenliği riskini raporla", "detect_road", {}),
    ("Yol yüzeyi fotoğrafını tarayıp D40 çukur tespiti yap", "detect_road", {"road_rdi": 0.45}),
    ("Kamera görüntüsünde hız sınırı levhası ve çatlak analizi yap", "detect_road", {"road_rdi": 0.45}),

    # ---- 20 out_of_domain (kapsam dışı — asla rota uydurulmamalı!) ----
    ("Yarın İstanbul'da hava durumu nasıl olacak yağmur var mı?", "out_of_domain", {}),
    ("Bugün Amerikan doları ve euro kaç lira oldu?", "out_of_domain", {}),
    ("Bana fırında pratik tavuk yemeği tarifi verir misin?", "out_of_domain", {}),
    ("Beşiktaş Trabzonspor maçı kaç kaç bitti?", "out_of_domain", {}),
    ("C++ dilinde bağlı liste nasıl yazılır örnek kod ver", "out_of_domain", {}),
    ("Gram altın bugün kaç TL seviyesinde işlem görüyor?", "out_of_domain", {}),
    ("Hafta sonu izlemek için en iyi komedi filmleri hangileri?", "out_of_domain", {}),
    ("144'ün karekökü artı 37 kaç eder?", "out_of_domain", {}),
    ("Boğazım ağrıyor ve ateşim var ne yapmalıyım?", "out_of_domain", {}),
    ("İngilizce iş görüşmesi için örnek sorular hazırla", "out_of_domain", {}),
    ("Osmanlı İmparatorluğu ne zaman kuruldu?", "out_of_domain", {}),
    ("Bana kısa bir doğum günü kutlama mesajı yazar mısın?", "out_of_domain", {}),
    ("Bitcoin fiyatı bu ay yüzde kaç değişti?", "out_of_domain", {}),
    ("Kedi maması seçerken nelere dikkat etmeliyim?", "out_of_domain", {}),
    ("Ankara'da yarın okullar kar tatili mi olacak?", "out_of_domain", {}),
    ("Süper Lig puan durumunda lider hangi takım?", "out_of_domain", {}),
    ("Evde soğuk kahve yapmanın püf noktaları nelerdir?", "out_of_domain", {}),
    ("JavaScript'te async await nasıl çalışır özetle", "out_of_domain", {}),
    ("Türkiye'nin en yüksek dağı hangisidir kaç metre?", "out_of_domain", {}),
    ("Bana motivasyon verici bir söz söyler misin?", "out_of_domain", {}),
]


def _intent_macro_f1(y_true: list[str], y_pred: list[str]) -> tuple[float, float, float]:
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, len(y_true))
    f1s = {}
    for cls in INTENTS:
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred))
        fp = sum(t != cls and p == cls for t, p in zip(y_true, y_pred))
        fn = sum(t == cls and p != cls for t, p in zip(y_true, y_pred))
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[cls] = (2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0
    return acc, sum(f1s.values()) / len(INTENTS), f1s["out_of_domain"]


def evaluate_engine(engine: str, label: str, baseline_preds: list[str] | None = None) -> tuple[dict, list[str]]:
    y_true = [y for _, y, _ in ADVERSARIAL_BENCHMARK]
    y_pred = []
    slot_tp, slot_fp, slot_fn = 0, 0, 0
    # Isınma çağrısı (model başlangıç gecikmesini ölçüm dışında bırak)
    _ = parse_turkish_query(ADVERSARIAL_BENCHMARK[0][0], engine=engine)
    t0 = time.perf_counter()

    for query, exp_intent, exp_slots in ADVERSARIAL_BENCHMARK:
        res = parse_turkish_query(query, engine=engine)
        y_pred.append(res.intent)
        if exp_intent != "out_of_domain" and exp_slots:
            got = {k: res.slots.get(k) for k in res.extracted_keys}
            for k, v in exp_slots.items():
                if k in got and got[k] == v:
                    slot_tp += 1
                else:
                    slot_fn += 1
            for k in got:
                if k not in exp_slots:
                    slot_fp += 1

    ms = (time.perf_counter() - t0) * 1000.0 / len(ADVERSARIAL_BENCHMARK)
    acc, mf1, ood_f1 = _intent_macro_f1(y_true, y_pred)
    lo, hi = bootstrap_ci(y_true, y_pred, lambda yt, yp: _intent_macro_f1(list(yt), list(yp))[1], n_boot=1000, seed=42)
    s_prec = slot_tp / max(1, slot_tp + slot_fp)
    s_rec = slot_tp / max(1, slot_tp + slot_fn)
    s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) else 0.0
    mc_p = "—" if baseline_preds is None else format_p_value(mcnemar_test(y_true, baseline_preds, y_pred)["p_value"])

    return {
        "sistem": label,
        "sorgu_n": len(ADVERSARIAL_BENCHMARK),
        "niyet_dogruluk_pct": round(100.0 * acc, 2),
        "niyet_macro_f1": round(mf1, 4),
        "f1_ci95": f"[{lo:.3f}, {hi:.3f}]",
        "ood_red_f1": round(ood_f1, 4),
        "slot_f1": round(s_f1, 4),
        "slot_recall": round(s_rec, 4),
        "mcnemar_p_vs_regex": mc_p,
        "ort_ms": round(ms, 3),
    }, y_pred


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    row_rx, pred_rx = evaluate_engine("regex", "Regex-Only (Eski Baz Çizgi)")
    row_nn, _ = evaluate_engine("neural", "Neural-Only (Char+Word MLP)", baseline_preds=pred_rx)
    row_hyb, _ = evaluate_engine("hybrid", "Neuro-Symbolic Hybrid (MLP + 81-İl Guardrail)", baseline_preds=pred_rx)

    df = pd.DataFrame([row_rx, row_nn, row_hyb])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_nlu_eval.csv", index=False)
    (RESULTS_DIR / "v4_nlu_eval.md").write_text(
        "# Issue #34 — 105 Zorlayıcı Türkçe Sorguda Nöro-Sembolik NLU 3'lü Ablasyonu (OOD + Yazım Hatası + 81 İl)\n\n"
        + _to_markdown(df),
        encoding="utf-8",
        newline="\n",
    )
    print("\n=== Issue #34: 105 Zorlayıcı Türkçe Sorgu NLU 3'lü Ablasyonu ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
