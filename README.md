# YolEnerji v4: Elektrikli Araç Yolculukları İçin Çok Modlu Akıllı Asistan Platformu

**Bilgisayar Mühendisliği Bitirme Çalışması.** Türkiye karayollarında elektrikli araç (EV) yolculukları için **üç bütüncül yapay zekâ ve optimizasyon katmanını** tek platformda birleştirir:

1. **Çok Ölçütlü Fiziksel Rota Optimizasyonu (`yolenerji/` çekirdek):** Süre, ücret, batarya yıpranması (Wang ve ark. 2011 C-oranı stresi), şebeke yaşam döngüsü CO2 salımı (EPİAŞ + IPCC AR5) ve istasyon arızasına dayanıklılığı (Monte Carlo + yedek istasyon kısıtı) birlikte optimize eden üç ölçütlü Pareto arama.
2. **Türkçe NLP (ABSA) & Kişiselleştirilmiş Şarj Molası Öneri Motoru (`poi.py`, `nlp_absa.py`, `recommender.py`):** Şarj istasyonu çevresindeki kafe, restoran, dinlenme tesisi ve turistik noktaları (OSM Overpass POI) 5 boyutta (**temizlik, yemek/kahve, fiyat, servis, ortam/güvenlik**) Türkçe özellik bazlı duygu analiziyle (**BERTurk ABSA** + hafif tümcecik/olumsuzluk baz çizgisi) değerlendirir; bekleme+şarj süresi, varış saati ve 5 sürücü profiline göre kişiselleştirilmiş mola önerisi ve **Mola-Duyarlı Pareto Seçimi (`mode="comfort"`)** sunar.
3. **Bilgisayarlı Görü (YOLOv8) Yol Hasarı & Trafik İşareti Algılama + Fizik Köprüsü (`road_vision.py`, `road_risk.py`):** Dashcam görüntülerinden **YOLOv8 (RDD2022)** ile yol hasarlarını (boyuna/enine/timsah çatlağı, çukur) ve **TTVS / YOLOv8** ile hız sınırı/uyarı levhalarını tespit eder; üretilen **Yol Hasar İndeksi (`RDI ∈ [0, 1]`)** ve hız sınırı doğrudan `energy.py` içindeki yuvarlanma direncine (`crr_eff`) ve etkin seyir hızına (`v_eff`) aktarılır.

Ana SKA: **13** (İklim Eylemi); ilişkili: **7, 9, 11**.

---

## Araştırma Soruları (AS1 – AS6)

- **AS1 (Fiziksel Enerji):** Sabit tüketimle yapılan planlar (v2), hız, eğim ve sıcaklığı içeren fiziksel tüketim modeli altında güvenli midir?
- **AS2 (Karbon & Yıpranma):** Batarya yıpranması ve şebeke karbonu maliyete katıldığında rota ve şarj kararları nasıl değişir?
- **AS3 (Dayanıklılık):** Yedek istasyon kısıtı, istasyon arızası altında varış olasılığını ne kadar artırır ve bunun süre/maliyet bedeli nedir?
- **AS4 (Türkçe ABSA & Mola Öneri):** Tümcecik/olumsuzluk duyarlı Türkçe ABSA ve süre/saat uyumlu hibrit sıralama, mola öneri kalitesini (Precision@1, NDCG@3) ne kadar artırır; mola kalitesini Pareto seçimine (`comfort`) katmanın süre/maliyet takası nedir?
- **AS5 (Yol Algılama & Fizik Köprüsü):** Dashcam görüntülerinden tespit edilen yol hasarı (`RDI`) ve hız levhaları fiziksel enerji modeline aktarıldığında, 4 Türkiye koridorunda enerji tüketimi (yuvarlanma direnci ↑ vs. aerodinamik direnç ↓) ve yolculuk süresi nasıl değişir?
- **AS6 (ML Bekleme Kestirimi & Veri Kalitesi — Issue #9, #11):** ACN-Data uyumlu makine öğrenmesi (GBDT) bekleme kestirimi baz çizgiye göre hatayı ne kadar azaltır; bayat envanter, eksik güç ve tarife sapması planlamayı nasıl etkiler?

---

## Ana Deney Bulguları (Gerçek Türkiye Koridorları)

4 koridor (İstanbul–Ankara, İstanbul–İzmir, Bursa–Ankara, Ankara–Antalya; OSM istasyonları 08.12.2026, OSRM yol ağı, Copernicus DEM GLO-90 yükseklik, ERA5 2025 aylık sıcaklık).

### 1. Rota Optimizasyonu ve Dayanıklılık (AS1 – AS3, 144 senaryo)
Ayrıntılar: [`results/v3_summary.md`](results/v3_summary.md), [`results/v3_sensitivity_vref.md`](results/v3_sensitivity_vref.md).

| Strateji | Plan / güvenli | Süre (dk) | Ücret (TL) | Yıpranma (TL) | CO2 (kg) | Varış olasılığı p=0,15 / 0,25 |
|---|---|---|---|---|---|---|
| (a) En kısa rota + açgözlü şarj | 144 / 144 | 720 | 1093 | 313 | 40,7* | %97 / %93 |
| (b) En ucuz istasyon | 144 / 144 | 806 | 1007 | 295 | 40,0* | %97 / %94 |
| (c) v2: sabit tüketim | 144 / **10** | — | — | — | — | — |
| (d) v3 dengeli | 144 / 144 | 475 | 920 | 266 | 30,2 | %94 / %90 |
| (e) v3 yeşil | 144 / 144 | 490 | 899 | 256 | 29,6 | %96 / %92 |
| (f) v3 dayanıklı | 138 / 138 | 467 | 923 | 264 | 30,1 | **%99 / %97** |

\* (a) ve (b) varışa ortalama %47 şarjla ulaşır (diğerleri %15,5). Kalan enerji düzeltmesiyle CO2 farkı +0,6 kg civarındadır.

- **AS1:** v2 planları fiziksel modelde **%69 (100/144) yolda kalıyor**; sonuç nominal kalibrasyon hızı varsayımına çok duyarlıdır (90 → 120 km/s'de %69 → %0).
- **AS2:** Batarya yıpranması şarj ücretinin ortalama **%29'u** kadar görünmez ek maliyet oluşturur; dengeli plan açgözlü stratejiye göre **245 dk daha kısa** ve **47 TL daha az yıpranmalıdır**.
- **AS3:** Yedek istasyon kısıtı %15 arızada varış olasılığını **%94 → %99**'a (+5 puan), %25 arızada **%90 → %97**'ye çıkarır (bedel: +7 dk).

### 2. Türkçe ABSA & Şarj Molası Öneri Motoru (AS4)
Ayrıntılar: [`results/v4_absa_eval.md`](results/v4_absa_eval.md), [`results/v4_recommender_eval.md`](results/v4_recommender_eval.md), [`results/v4_comfort_pareto_eval.md`](results/v4_comfort_pareto_eval.md).

**AS4.1 — Türkçe ABSA Değerlendirmesi (30 etiketli zıtlık/olumsuzluk içeren mola yorumu):**
| Model | Doğruluk (Accuracy) | Macro-F1 | F1-Pozitif | F1-Nötr | F1-Negatif | Süre (ms/yorum) |
|---|---:|---:|---:|---:|---:|---:|
| Cümle-geneli duygu (ABSA yok) | %83,3 | 0,781 | 0,880 | 0,546 | 0,917 | 0,27 |
| **LexiconABSA (Tümcecik + Olumsuzluk)** | **%93,3** | **0,906** | **0,917** | **0,800** | **1,000** | **0,19** |

**AS4.2 — Şarj Molası Sıralama Kıyaslaması (5 profil × 4 saat × 2 süre = 40 sorgu):**
| Strateji | Precision@1 | Precision@3 | NDCG@3 | Süre Uyumu (%) | Açıklık Uyumu (%) |
|---|---:|---:|---:|---:|---:|
| Rastgele | 0,375 | 0,300 | 0,386 | %47,5 | %75,0 |
| Yalnız Mesafe (En Yakın) | 0,000 | 0,500 | 0,560 | %83,3 | %100,0 |
| Yalnız Yıldız Puanı | 0,000 | 0,125 | 0,089 | %33,3 | %66,7 |
| **Önerilen Hibrit (ABSA + Süre + Saat + Profil)** | **0,925** | **0,617** | **0,965** | **%75,0** | **%100,0** |

**AS4.3 — Mola-Duyarlı Pareto Seçimi (`comfort` vs. `balanced`, 16 koridor senaryosu):**
- İstanbul–İzmir koridorunda `comfort` modu 4 senaryonun 2'sinde rotayı daha yüksek mola kaliteli durağa kaydırarak **+3,95 puan mola kalitesi artışı** ve **−33,3 TL maliyet avantajı** sağlar (süre farkı: yalnızca **+8,5 dk**). Tüm 4 koridor genelinde ortalama **+2,1 dk** karşılığında **−8,3 TL** maliyet ve **+1,0 puan** mola kalitesi kazanımı elde edilir.

### 3. Dashcam Yol Hasarı & Fiziksel Enerji Köprüsü (AS5)
Ayrıntılar: [`results/v4_vision_benchmark.md`](results/v4_vision_benchmark.md), [`results/v4_vision_energy.md`](results/v4_vision_energy.md).

| Yol Koşulu (Koridorun %50'sinde) | RDI | `crr` Çarpanı | Direkt Enerji (kWh) | Δ Enerji (%) | Toplam Süre (dk) | Ücret (TL) | Durak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz Otoyol (v3 baz) | 0,00 | ×1,00 | 105,94 | %0,0 | 460,7 | 930,4 | 2,00 |
| Orta Çatlak + 100 km/s Levha | 0,35 | ×1,08 | 104,04 | −%1,8 | 474,9 (+14,2) | 907,8 | 2,00 |
| Bolu Geçidi Hasarı + 80 km/s | 0,55 | ×1,12 | 100,47 | −%5,1 | 488,2 (+27,5) | 863,1 | 2,00 |
| Ağır Çukurlu Kesim + 70 km/s | 0,80 | ×1,18 | 97,10 | −%8,3 | 505,4 (+44,7) | 831,0 | 2,12 |

- **AS5 Bulgusu (Fiziksel Rekabet Etkisi):** Bozuk asfalt yuvarlanma direncini +%18'e kadar artırırken, çukur/levha kaynaklı hız düşüşü (110 → 70 km/s) aerodinamik direnci ($v^2$) belirgin biçimde azaltır. Sonuç olarak direkt sürüş enerjisi ortalama %8,3 azalırken, yolculuk süresi **+44,7 dk** uzar (ve sabit hızda bozuk asfaltta gitme durumunda yuvarlanma direnci tüketimi doğrudan artırır).

### 4. ML Bekleme Kestirimi ve Veri Kalitesi Ablasyonu (AS6 — Issue #9 & #11)
Ayrıntılar: [`results/v4_waiting_ml.md`](results/v4_waiting_ml.md), [`results/v4_data_quality_ablation.md`](results/v4_data_quality_ablation.md).

| Bekleme Modeli (2000 oturum, zaman sıralı %80/%20) | MAE (dk) | RMSE (dk) | $R^2$ | P90 Hata (dk) |
|---|---:|---:|---:|---:|
| Saatlik Ortalama (Baz Çizgi) | 6,32 | 9,05 | 0,483 | 15,95 |
| Fourier Ridge Regresyon | 4,96 | 6,77 | 0,711 | 11,02 |
| Gradient Boosting (GBDT) | 3,42 (−%46) | 4,85 | 0,852 | 8,10 |
| **Zaman Serisi Sinir Ağı (Lag-MLP)** | **2,72 (−%57)** | **3,70** | **0,914** | **6,14** |

- **Veri Kalitesi Ablasyonu:** %30 istasyon arızasında (bayat envanter) dengeli planın varış olasılığı **%93,2**'ye inerken dayanıklı plan **%97,1**'de korur; akşam pik saatinde (18:00) sabit 5 dk bekleme varsayımı ML (GBDT) altında ortalama **37,0 dk** yanılır; +%20 tarife artışı yolculuk başına **163,7 TL** maliyet sapması yaratır.

---

## Mimari ve Dosya Yapısı

```
api.py                          Çok modlu Flask API (/api/plan, /api/analyze-review, /api/detect-road)
web/index.html                  Etkileşimli harita + Durak mola önerileri + Canlı ABSA Lab + YOLO Paneli
yolenerji/
  vehicle.py, energy.py         Araç şarj eğrisi + fiziksel enerji modeli (hız, eğim, sıcaklık, RDI/crr)
  carbon.py, wear.py, robust.py Karbon yoğunluğu, C-oranı batarya yıpranması, Monte Carlo dayanıklılık
  search.py, evaluate.py        Üç ölçütlü Pareto arama (comfort modu dahil) ve ortak simülatör
  poi.py                        OSM Overpass POI normalizasyonu, Smart Tourism ABSA korpus yükleyici
  nlp_absa.py                   5 boyutlu Türkçe ABSA (BERTurkABSA + LexiconABSA baz çizgisi)
  recommender.py                Hibrit şarj molası mekân/turizm öneri motoru ve Mola Kalitesi Skoru
  road_vision.py                YOLOv8 (RDD2022 + TTVS) yol hasarı/levha tespiti + hafif CV geri düşüşü
  road_risk.py                  Yol hasarı (RDI) ve hız levhası → fiziksel enerji/süre ve harita riski
  waiting_ml.py                 ACN-Data yükleyici + Fourier Ridge / GBDT / Lag-MLP / PyTorch LSTM modelleri
  provenance.py                 Ortak veri şeması, SHA-256 manifest doğrulama ve AI köken denetimi (#6)
  explain.py                    Açıklanabilir Karar (XAI) & 5 senaryolu Karşı-Olgusal 'Ne Olurdu?' motoru (#10, #12)
  nlu_assistant.py              Türkçe Doğal Dil Anlama (NLU) niyet/kısıt çıkarımı & LLM araç şeması (#30)
  planner.py                    Tüm katmanları birleştiren tek giriş noktası
scripts/
  fetch_osm.py, fetch_poi.py    OSM istasyon ve istasyon çevresi POI veri çekimi (Overpass API)
  eval_nlp_recommender.py       AS4 nicel deneyleri → results/v4_*_eval.*
  eval_vision_energy.py         AS5 nicel deneyleri → results/v4_vision_*.*
  eval_waiting_ml.py            Issue #9 ML bekleme kıyaslaması → results/v4_waiting_ml.*
  eval_data_quality.py          Issue #11 veri kalitesi ablasyonu → results/v4_data_quality_ablation.*
  eval_xai_whatif.py            Karşı-Olgusal XAI ('Ne Olurdu?') deneyleri → results/v4_whatif_xai.*
  eval_nlu_assistant.py         24 sorguluk Türkçe NLU niyet/slot kıyaslaması → results/v4_nlu_eval.*
tests/                          91 birim ve API entegrasyon testi (v3 + v4)
docs/
  V4_ISSUES.md                  v4 yol haritası (#22–#29)
  TEZ_RAPORU_TASLAK.md          7 bölümlü tam Türkçe bitirme tezi rapor taslağı (#14)
  kaynakca.bib                  12 akademik kaynağın BibTeX kayıtları
.github/workflows/v4_deney.yml  Tek tıkla tüm v4 deneylerini ve OSM POI çekimini çalıştıran CI akışı (#13)
```

---

## Kurulum ve Çalıştırma

```bash
# 1. Çekirdek ve web arayüzü kurulumu (hafif, GPU gerektirmez)
pip install -r requirements-app.txt Pillow
python api.py                                    # http://127.0.0.1:5000

# 2. İsteğe bağlı: Gerçek BERTurk ABSA + YOLOv8 RDD2022 ağırlıkları için
pip install -r requirements-ai.txt

# 3. Tüm testler (91 birim + API entegrasyon testi)
python -m unittest discover -s tests -v

# 4. v4 Tez Deneyleri (AS4, AS5 & AS6)
python scripts/eval_nlp_recommender.py           # + --berturk --corpus <yol>
python scripts/eval_vision_energy.py
python scripts/eval_waiting_ml.py                # + --acn <acn_json_yolu>
python scripts/eval_data_quality.py
```

---

## Kapsam ve Sınırlar
- **Yapay Zekâ Arka Uçları:** CI hızını ve taşınabilirliği korumak için `requirements.txt` yalnız `numpy` ve `pandas` içerir. `requirements-ai.txt` kurulduğunda `BERTurkABSA` (`Sengil/ABSA-Turkish-bert-based-small`) ve `YOLORoadDetector` (`dronefreak/rdd2022-yolov8m`, `nezahatkorkmaz/traffic-sign-detection`) doğrudan etkinleşir; kurulu değilken aynı veri sözleşmesiyle şeffaf biçimde etiketli baz çizgi motorlar çalışır.
- **Mekân & Yorum Verisi:** Gerçek OSM POI kayıtları `scripts/fetch_poi.py` ile çekilebilir; çekilmemiş senaryolarda deterministik sentetik koridor kataloğu (`katalog-sentez`) açık etiketle kullanılır.
- **Karbon / İstasyon Verisi:** EPİAŞ saatlik verisi için `EPIAS_USERNAME` / `EPIAS_PASSWORD` gerekir (yoksa TR 2023 sabit 411 gCO2/kWh). İstasyon fiyatları ve bekleme profilleri simülasyon amaçlıdır.

## Kaynaklar ve Açık Kaynak Atıfları
- **Fizik, Batarya & Karbon:** AAA (2019) *Electric Vehicle Range Testing*; BloombergNEF (2025) *Lithium-ion Battery Price Survey*; IPCC AR5 WG3 Annex III (2014); Climate Analytics (2023); Wang J. ve ark. (2011) *J. Power Sources* 196:3942–3948; Rempel D. ve ark. (2022); EPİAŞ Şeffaflık Platformu; Open-Meteo (Copernicus DEM GLO-90, ERA5).
- **Türkçe NLP & ABSA:** `Sengil/ABSA-Turkish-bert-based-small` (BERTurk `dbmdz/bert-base-turkish-cased` tabanlı); `salurumut/Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism`; `savasy/TurkishSentimentAnalysis`.
- **Bilgisayarlı Görü (YOLO):** Arya D. ve ark. (2022) *RDD2022: Multi-National Road Damage Dataset*; Ultralytics YOLOv8; `dronefreak/rdd2022-yolov8m`; İTÜ Racing Driverless **TTVS** (*Türkiye Trafik İşaretleri Veriseti*, `ituracingdriverless/TTVS`); `nezahatkorkmaz/traffic-sign-detection`.
- **Harita & Mekân Verisi:** © OpenStreetMap katkıcıları (ODbL 1.0), OSRM.
