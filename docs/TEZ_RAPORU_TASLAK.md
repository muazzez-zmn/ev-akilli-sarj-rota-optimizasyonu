# YolEnerji / Yörünge v5: Elektrikli Araç Yolculukları İçin Çok Modlu, Kapalı-Döngü Akıllı Asistan ve Aktif Kamera Yol İzleme Platformu

**Bilgisayar Mühendisliği Bitirme Çalışması Raporu**

---

## Özet

Elektrikli araçların (EV) şehirlerarası yolculuklarında menzil kaygısı, şarj istasyonu kuyruk belirsizliği, yol yüzeyi bozulmalarının enerji tüketimine etkisi ve şarj molası kalitesi birbirinden bağımsız değil, doğrudan etkileşimli problemlerdir. Bu çalışmada **YolEnerji / Yörünge v5** adlı, Türkiye'nin **81 ili** için çalışan, beş bütünleşik yapay zekâ ve fizik katmanlı kapalı-döngü karar destek platformu tasarlanmış, uygulanmış ve gerçek açık veri kümeleri üzerinde doğrulanmıştır.

Platform; (1) **3B kümülatif eğim, sıcaklık, batarya C-oranı yıpranması, yaşam döngüsü $\text{CO}_2$ ve Mola Kalitesi** amaçlarını eniyileyen 4-amaçlı Pareto rota motorunu, (2) 1.500 gerçek Türkçe turizm yorumu üzerinde **%91,00 doğruluk** ve **0,9102 Macro-F1** sağlayan ince ayarlı **BERTurk ABSA** + 4.876 gerçek OSM POI mola önericisini, (3) 60 gerçek RDD2022 karesinde **mAP@0.5 = 0,5326** ve **RDI Pearson r = +0,7785** veren **`ONNX YOLOv8s-RDD`** tabanlı **gerçek zamanlı aktif kamera, yamuk şerit ROI, N-of-M çoklu kare takipçi, Dashcam HUD, Türkçe sesli uyarı (TTS) ve 30 m GPS kümelemeli kitle haritasını**, (4) 6.000 gerçek City of Boulder oturumunda **MAE = 5,538 dk** elde eden **PyTorch LSTM + Split-Conformal `[P10, P90]`** bekleme kestirimini ve (5) 105 çekişmeli sorguda **%98,10 doğruluk** ve **0,9474 OOD F1** veren **Nöro-Sembolik Türkçe NLU** + Karşı-Olgu XAI katmanını tek açık kaynaklı web/PWA platformunda birleştirir. Sistemin tamamı **123 otomatik birim/entegrasyon testi** ve **10/10 SHA-256 veri bütünlüğü** denetimiyle doğrulanmıştır.

---

## 1. Giriş ve Problem Tanımı

Mevcut ticari EV rota planlayıcıları yol yüzeyinin fiziksel durumunu (çukur, timsah çatlağı), istasyon çevresindeki mola tesislerinin Türkçe kullanıcı yorumlarına dayalı kalitesini ve kuyruk bekleme belirsizliğini birlikte modellememektedir. Bu çalışmanın amacı, yalnızca statik rota hesaplayan bir harita aracı değil, **aktif kamerayla yolu izleyen, sürücüyü anlık sesli/görsel uyaran, tespit edilen hasarı fiziksel yuvarlanma direnci (`crr`) üzerinden enerji ve yeniden rotalama motoruna kapalı-döngü aktaran** uçtan uca bir mühendislik platformu geliştirmektir.

---

## 2. Sistem Mimarisi

Genel sistem mimarisi `figures/fig1_system_architecture.png` şeklide özetlenmiştir.

- **Fizik & 4-Amaçlı Pareto Rota Motoru (`yolenerji/energy.py`, `search.py`, `dynamic_route.py`):** 9 gerçek Türkiye EV profili (`Togg T10X V1/V2`, `Tesla Model Y`, `BYD Atto 3` vb.), 81 il dinamik ağı, 3B DEM tırmanış/rejenerasyon (`figures/fig2_pareto_front_tradeoffs.png`, `figures/fig7_vision_energy_and_3d_grade.png`).
- **Türkçe ABSA & Mola Öneri Katmanı (`yolenerji/nlp_absa.py`, `recommender.py`, `poi.py`):** Canlı API'de yerel önbellekli `BERTurk` (`Sengil/ABSA-Turkish-bert-based-small`) ve yedek `TfidfLinearABSA` (Softmax ML); 4.876 OSM POI üzerinde çok-kriterli (MCDM) hibrit mola sıralaması (`figures/fig4_absa_comparison_and_ci.png`).
- **Gerçek Zamanlı Aktif Kamera, ONNX YOLOv8s-RDD & Dashcam HUD (`yolenerji/road_vision.py`, `road_tracker.py`, `web/assets/realtime_dashcam.js`):**
  - Kazanan `oracl4/RoadDamageDetection` (`YOLOv8_Small_RDD`) modeli ONNX formatında CPU üzerinde **53,0 ms/kare (18,9 FPS)** çalışır.
  - Yamuk (trapezoid) şerit ROI maskesi + IoU/merkez mesafesi tabanlı **N-of-M (3/5) çoklu kare takipçisi** tek karelik yanlış alarmları 200 karelik akışta **83 → 1 (%98,8 azalma)** indirir (`figures/fig10_realtime_latency_vs_map.png`).
  - Karanlık tam ekran **Dashcam HUD**, öncelik kuyruklu Türkçe TTS + Web Audio ikaz tonu, 30 m Haversine SQLite kümeleme + TTL, 100–550 m proaktif look-ahead uyarısı ve histerezis korumalı kapalı-döngü SoC yeniden rotalama.
- **Zaman Serisi Bekleme Kestirimi & OCPI 2.2.1 Adaptörü (`yolenerji/waiting_ml.py`, `live_ocpi.py`):** 6.000 gerçek City of Boulder oturumunda PyTorch LSTM, GBDT, Lag-MLP ve Split-Conformal `[P10, P90]` belirsizlik bantları (`figures/fig6_waiting_ml_boulder_conformal.png`); canlı operatör akışına hazır OCPI 2.2.1 `/api/stations/live-status` adaptörü.
- **Nöro-Sembolik Türkçe NLU, XAI & Ürün Platformu (`yolenerji/nlu_assistant.py`, `explain.py`, `api.py`, `Dockerfile`):** 19+ uç noktalı OpenAPI 3.0 API, SQLite kalıcı depo, mobil kurulabilir **PWA (`manifest.json`, `sw.js`)** ve **Gunicorn** üretim konteyneri (`figures/fig5_recommender_and_nlu_ablation.png`, `figures/fig8_xai_whatif_tornado.png`).

---

## 3. Deneysel Sonuçlar

| Deney Kulvarı | Veri Kümesi | Kazanan Yöntem | Doğrulanmış Sonuç | İlgili Şekil |
|---|---|---|---|---|
| **Türkçe ABSA** | 1.500 Smart Tourism ABSA | Fine-Tuned BERTurk | **%91,00 Doğruluk**, **0,9102 Macro-F1** (`McNemar p < 0,0001`) | `figures/fig4_absa_comparison_and_ci.png` |
| **Yol Hasarı (Statik)** | 60 RDD2022 `val` (123 GT) | `YOLOv8s-RDD (oracl4)` | **mAP@0.5 = 0,5326**, **RDI Pearson r = +0,7785** | `figures/fig3_yolo_real_detections.png`, `figures/fig3b_yolo_benchmark_and_cm.png` |
| **Aktif Kamera (v5)** | 200 kare gürültü + RDD2022 video | ONNX + ROI + N-of-M | **5,47 ms** stream hattı, **53,0 ms** ONNX CPU (**18,9 FPS**), **%98,8** yanlış alarm düşüşü | `figures/fig10_realtime_latency_vs_map.png` |
| **Bekleme Kestirimi** | 6.000 City of Boulder EV | PyTorch LSTM + Conformal | **MAE = 5,538 dk** (`Wilcoxon p < 0,0001`), `%77,9–%78,4` kapsama | `figures/fig6_waiting_ml_boulder_conformal.png` |
| **3B Eğim Fiziği** | 4 koridor DEM + 8 yeni rota | 3B Kümülatif Tırmanış | `bursa-ankara` **+%3,32** gizli tüketim farkı | `figures/fig7_vision_energy_and_3d_grade.png` |
| **Türkçe NLU** | 105 çekişmeli sorgu + OOD | Char+Word MLP + 81-İl | **%98,10 Doğruluk**, **0,9474 OOD F1**, `1,01 ms` | `figures/fig5_recommender_and_nlu_ablation.png` |
| **XAI & Yük Testi** | 4 koridor × 5 What-If | Counterfactual XAI | `%100` API başarısı, **123** birim/entegrasyon testi yeşil | `figures/fig8_xai_whatif_tornado.png` |

---

## 4. Kısıtlar, Alan Kayması (Domain Shift) ve Gelecek Çalışmalar

Bilimsel şeffaflık gereği mevcut sistemin başlıca kısıtları aşağıda açıkça raporlanmaktadır:
1. **Şarj Bekleme Verisi Alan Kayması (Boulder → Türkiye):** 6.000 oturumluk açık veri kümesi ABD City of Boulder kaynaklıdır ve doğrudan kuyruk bekleme sütunu içermediğinden saatlik eşzamanlı doluluktan M/M/c yaklaşımıyla etiket türetilmiştir. Türkiye operatörlerinden (ZES, Eşarj, Trugo) gerçek zamanlı soket durumu almak üzere standart **OCPI 2.2.1** adaptörü (`yolenerji/live_ocpi.py`) mimariye eklenmiştir; operatör API anahtarı sağlandığında doğrudan canlı veriye geçilebilir.
2. **Yol Hasarı Alan Kayması (RDD2022 → Türkiye Asfaltı):** `YOLOv8s-RDD` Japonya, Çekya ve Hindistan verileriyle eğitilmiştir. Gelecek çalışmada Türkiye karayollarından toplanacak etiketli dashcam görüntüleriyle ince ayar (fine-tuning) ve canlı trafik işareti (TTVS) ONNX birleştirmesi hedeflenmektedir.
3. **Mola Öneri Motoru & NLU Kapsamı:** Mola önericisi (`recommender.py`) sabit ağırlıklı çok-kriterli karar modeli (MCDM) olup gelecek çalışmada kullanıcı geri bildirimleriyle öğrenen sıralama (Learning-to-Rank) modeline genişletilebilir; rota planlamadaki 4.876 POI puanlaması ise çevrimdışı `BERTurk` ön-hesaplama önbelleğiyle hızlandırılabilir.
4. **Gerçek Araç OBD-II Kalibrasyonu:** 3B enerji tüketimi ve yuvarlanma direnci (`crr`) katsayıları literatür fizik parametrelerine dayanmaktadır; gerçek bir Togg T10X / EV aracından OBD-II telemetrisi ile saha kalibrasyonu planlanmaktadır.
