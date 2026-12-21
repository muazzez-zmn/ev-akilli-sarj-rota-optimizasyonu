# YolEnerji v4: Elektrikli Araç Yolculukları İçin Çok Modlu, Kapalı-Döngü Akıllı Asistan Platformu

**Bilgisayar Mühendisliği Bitirme Çalışması.** Türkiye karayollarında elektrikli araç (EV) yolculukları için **beş bütünleşik yapay zekâ, fizik ve yazılım mühendisliği katmanını** kapalı-döngü mimari köprülerle tek platformda birleştirir:

1. **4-Amaçlı 3B Fiziksel Pareto Rota Optimizasyonu (`yolenerji/`):** Hız, **3B segment kümülatif tırmanış/rejenerasyon**, sıcaklık, batarya C-oranı yıpranması (Wang ve ark., 2011), EPİAŞ/IPCC yaşam döngüsü $\text{CO}_2$, yedek istasyon dayanıklılığı ve **Mola Kalitesi** amaçlarını birlikte eniyileyen Pareto arama + **9 gerçek Türkiye EV modeli** (`Togg T10X V1/V2`, `Tesla Model Y`, `BYD Atto 3` vb.) + **81-İl Dinamik Türkiye Ağı**.
2. **Fine-Tuned 3-Sınıf BERTurk ABSA & Kişiselleştirilmiş Mola Öneri Motoru (`poi.py`, `nlp_absa.py`, `recommender.py`):** **4.876 gerçek Overpass OSM POI** ve **Salur & Aydın (IEEE ASYU 2021) 1.500 gerçek Türkçe turizm yorumu** üzerinde **%91,00 doğruluk / 0,9102 Macro-F1** (`McNemar p < 0,0001`) ile 5 boyutlu duygu analizi; `NDCG@3 = 0,965` hibrit mola önerisi ve Pareto `comfort` geri beslemesi.
3. **Gerçek RDD2022 YOLOv8s-RDD Yol Hasarı Algılama + Fizik & Kitle Haritası Köprüsü (`road_vision.py`, `road_risk.py`):** 60 gerçek RDD2022 `val` karesinde (`123` GT kutu) **mAP@0.5 = 0,5326**, **F1 = 0,6071**, **RDI Pearson r = +0,7785** (`159,4 ms/kare`, CPU `6,3 FPS`). Tespit edilen hasarlar GPS/km-segment bazında doğrudan yuvarlanma direncine (`crr`) ve SQLite kitle kaynaklı hasar haritasına işlenir.
4. **PyTorch LSTM + Split-Conformal Bekleme Kestirimi (`waiting_ml.py`, `robust.py`):** **6.000 gerçek City of Boulder (CC0) EV şarj oturumu** üzerinde 5-katlı zaman-sıralı CV'de en düşük MAE (**5,538 ± 0,539 dk**, `Wilcoxon p < 0,0001`) ve Monte Carlo gürbüzlük motoruna bağlı **Split-Conformal `[P10, P90]`** belirsizlik bandı (`%77,9–%78,4` ampirik kapsama).
5. **Nöro-Sembolik Türkçe NLU, Karşı-Olgu XAI & Kalıcı Ürün Platformu (`nlu_assistant.py`, `explain.py`, `db.py`, `api.py`):** 105 çekişmeli sorguda **%98,10 doğruluk** ve **0,9474 OOD red F1** (`1,011 ms/sorgu`), 5-senaryolu XAI What-If, SQLite kalıcı depo, OpenAPI/Swagger (`/docs`), modüler ön yüz ve Docker kurulumu.

![YolEnerji v4 Sistem Mimarisi](figures/fig1_system_architecture.png)

Ana SKA: **13** (İklim Eylemi); ilişkili: **7, 9, 11**.

---

## Doğrulanmış Ana Deney Sonuçları (Gerçek Veri Kümeleri)

Tüm istatistiksel anlamlılık testlerinin birleşik özeti: [`results/v4_statistical_summary.md`](results/v4_statistical_summary.md).

| Deney Kulvarı | Gerçek Veri Kümesi | Kazanan Model / Yöntem | Ana Sonuç & İstatistiksel Kanıt | Ayrıntı & Şekil |
|---|---|---|---|---|
| **1. Türkçe ABSA (Derin Öğrenme)** | 1.500 Smart Tourism ABSA (IEEE ASYU 2021) | **Fine-Tuned 3-Sınıf BERTurk (3 ep)** | **%91,00 Doğruluk**, `Macro-F1 = 0,9102` `[0,877, 0,939]`, `McNemar p < 0,0001` | [`v4_absa_berturk_eval.md`](results/v4_absa_berturk_eval.md), [`fig4`](figures/fig4_absa_comparison_and_ci.png) |
| **2. Türkçe ABSA (5-Katlı CV)** | 1.500 Smart Tourism ABSA (`n=1500`) | **TfidfSoftmaxABSA** vs `LexiconABSA` | `%60,73` vs `%48,07` (`Macro-F1 = 0,6069`), `McNemar p < 0,0001` | [`v4_absa_eval.md`](results/v4_absa_eval.md), [`fig4`](figures/fig4_absa_comparison_and_ci.png) |
| **3. Mola Öneri & 4-Amaçlı Pareto** | 4.876 gerçek Overpass OSM POI | **Hibrit (ABSA+Süre+Saat)** + `comfort` | **NDCG@3 = 0,965**, **P@1 = 0,925**, `%100` açıklık; `ankara-antalya` `+2,90` puan (`+0,64 dk`) | [`v4_recommender_eval.md`](results/v4_recommender_eval.md), [`fig2`](figures/fig2_pareto_front_tradeoffs.png) |
| **4. Dashcam Yol Hasarı (YOLO)** | 60 gerçek RDD2022 `val` (`JP+CZ+IN`, `123` kutu) | **YOLOv8s-RDD (`oracl4`)** vs Sezgisel | **mAP@0.5 = 0,5326**, **F1 = 0,6071**, **RDI Pearson r = +0,7785**, `6,3 FPS` CPU | [`v4_vision_real_yolov8.md`](results/v4_vision_real_yolov8.md), [`fig3`](figures/fig3_yolo_real_detections.png), [`fig3b`](figures/fig3b_yolo_benchmark_and_cm.png) |
| **5. ML Bekleme & Conformal** | 6.000 City of Boulder EV (CC0, 5-Katlı CV) | **PyTorch LSTM** & **GBDT** + Conformal | **MAE = 5,538 ± 0,539 dk** (`Wilcoxon p < 0,0001`), `[P10, P90]` kapsama `%77,9–%78,4` | [`v4_waiting_ml.md`](results/v4_waiting_ml.md), [`fig6`](figures/fig6_waiting_ml_boulder_conformal.png) |
| **6. 3B Eğim & 81-İl Dinamik Ağ** | 4 koridor DEM + 8 görünmemiş TR rotası | **3B Kümülatif Tırmanış** + 9 TR EV | `bursa-ankara` **+3,18 kWh (+%3,32)** gizli enerji; **8/8** yeni il rotası uygulanabilir | [`v4_3d_elevation_eval.md`](results/v4_3d_elevation_eval.md), [`fig7`](figures/fig7_vision_energy_and_3d_grade.png) |
| **7. Nöro-Sembolik Türkçe NLU** | 105 çekişmeli sorgu (5 sınıf + OOD) | **Char+Word MLP + 81-İl Guardrail** | **%98,10 Doğruluk**, `OOD F1 = 0,9474`, `Slot Duyarlılık = 0,9576`, `McNemar p < 0,0001`, `1,01 ms` | [`v4_nlu_eval.md`](results/v4_nlu_eval.md), [`fig5`](figures/fig5_recommender_and_nlu_ablation.png) |
| **8. XAI What-If & API Yük Testi** | 4 koridor × 5 karşı-olgu + 8 API uç noktası | **Counterfactual XAI** + **SQLite/Flask** | **%100 API başarısı** (`/cities 0,28 ms / 2.479 RPS`, `/assistant 0,80 ms / 988 RPS`) | [`v4_load_test.md`](results/v4_load_test.md), [`fig8`](figures/fig8_xai_whatif_tornado.png) |
| **9. Gerçek Zamanlı Aktif Kamera & HUD (v5)** | Canlı kamera / GPS simülatörü + 200 kare gürültü akışı | **Compact JSON Stream + ROI + N-of-M Takipçi** | **5,47 ms/kare (`182,7 FPS`)**, yanlış alarm **83 → 1 (`%98,8` azalma)**, Türkçe TTS & 25m GPS kümeleme | [`v5_realtime_benchmark.md`](results/v5_realtime_benchmark.md), [`fig10`](figures/fig10_realtime_latency_vs_map.png) |

---

## Mimari ve Dosya Yapısı

```
api.py                          Flask REST API (14+ uç nokta, /docs Swagger, /openapi.json, /health)
Dockerfile, docker-compose.yml  Tek komutla kalıcı SQLite hacimli konteyner dağıtımı
web/
  index.html                    Temiz modüler giriş sayfası (205 satır)
  assets/styles.css, app.js     Ayrıştırılmış arayüz stili ve Leaflet/Asistan/YOLO/ABSA istemcisi
  assets/realtime_dashcam.js    v5 aktif kamera (getUserMedia), Dashcam HUD, Türkçe TTS & GPS simülatörü
yolenerji/
  vehicle.py, energy.py         9 gerçek TR EV modeli + 3B segment tırmanış/iniş & RDI fiziği
  dynamic_route.py              81-İl Türkiye dinamik koridor ve istasyon haritalama motoru
  carbon.py, wear.py, robust.py EPİAŞ/IPCC CO2, C-oranı batarya yıpranması, Conformal Monte Carlo
  search.py, evaluate.py        4-amaçlı Pareto arama (`comfort` dahil) ve simülatör
  poi.py, nlp_absa.py           4.876 OSM POI, Smart Tourism yükleyici, BERTurk/TF-IDF/Lexicon ABSA
  recommender.py                Hibrit şarj molası öneri motoru (ABSA + süre + saat + profil)
  road_vision.py, road_risk.py  YOLOv8s-RDD / ONNX yol hasarı/levha tespiti + GPS/km-segment fizik köprüsü
  road_tracker.py               v5 yamuk şerit ROI, N-of-M takipçi, GPS map-matching, look-ahead & kapalı-döngü SoC
  waiting_ml.py                 Boulder/ACN yükleyici, PyTorch LSTM, GBDT, Lag-MLP + Split-Conformal
  nlu_assistant.py              Nöro-Sembolik Türkçe NLU (Char+Word MLP + 81-İl + OOD reddi)
  explain.py, stats_eval.py     Karşı-Olgu XAI (What-If) + McNemar/Wilcoxon/Bootstrap testleri
  db.py, provenance.py          SQLite kitle kaynaklı hasar/rota/yorum deposu + 10/10 SHA-256 denetim
  planner.py                    Tüm katmanları birleştiren tek giriş noktası
scripts/
  generate_thesis_figures.py    9 adet 300 DPI yayın kalitesinde tez şekli üretici (figures/fig*.png)
  check_thesis_consistency.py   Rapor–CSV–Test–Manifest otomatik tutarlılık denetleyicisi
  eval_*.py, fetch_*.py         Tüm tekrarlanabilir deney ve açık veri çekme betikleri
figures/                        10 adet 300 DPI akademik şekil + 6 gerçek RDD2022 tespit karesi
tests/                          123 birim ve API entegrasyon testi (GitHub Actions CI yeşil)
docs/
  kaynakca.bib                  26 akademik kaynağın BibTeX kayıtları
  TEZ_RAPORU_TASLAK.md          v5 kodla %100 tutarlı tez raporu ve kısıtlar analizi
  JURI_SAVUNMA_SENARYOSU.md     8 dakikalık canlı demo akışı ve jüri soru-cevap rehberi
```

---

## Hızlı Kurulum ve Çalıştırma

```bash
# Seçenek 1: Tek komutla Docker (önerilen — kalıcı SQLite veritabanı dahil)
docker compose up --build
# Web Arayüzü: http://127.0.0.1:5000  |  Swagger UI: http://127.0.0.1:5000/docs

# Seçenek 2: Yerel Python
pip install -r requirements-app.txt Pillow
python api.py

# İsteğe bağlı ağır yapay zekâ ağırlıkları (Fine-Tuned BERTurk, YOLOv8s-RDD, PyTorch LSTM)
pip install -r requirements-ai.txt

# Tüm 123 birim ve API testi + tez tutarlılık denetimi
python -m unittest discover -s tests -v
python scripts/check_thesis_consistency.py
```

---

## Lisans ve Veri Kaynakları
- **OpenStreetMap & Overpass POI (4.876 kayıt):** © OpenStreetMap contributors (`ODbL 1.0`).
- **City of Boulder EV Şarj Oturumları (6.000 kayıt):** City of Boulder Open Data (`CC0 1.0 Public Domain`).
- **RDD2022 Yol Hasarı Veri Seti (60 `val` kare, 123 GT kutu):** Arya ve ark., IEEE Big Data 2022 (`CC BY 4.0`).
- **Smart Tourism Türkçe ABSA Derlemi (1.500 yorum):** Salur & Aydın, IEEE ASYU 2021 (TÜBİTAK 119E655).
- **Depo Veri Bütünlüğü:** Tüm veri manifestleri (10/10) SHA-256 özetleriyle `yolenerji/provenance.py` üzerinden doğrulanır.
