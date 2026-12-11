# PR: Issue #5, #9, #11, #13 ve #14 — ML Bekleme Kestirimi, Veri Kalitesi Ablasyonu, v4 CI ve Tam Tez Taslağı

## Özet
Bu Pull Request, depoda açık duran çekirdek bitirme issue'larını (**#5, #9, #11, #13, #14**) YolEnerji v4 çok modlu mimarisiyle tam uyumlu biçimde tamamlar.

## Kapsanan Açık Issue'lar
- **#5 & #9 — ACN-Data Yükleyici ve ML Bekleme Kestirimi (`yolenerji/waiting_ml.py`, `scripts/eval_waiting_ml.py`):**
  - Caltech ACN-Data JSON/CSV oturum yükleyici + kalibre oturum üreteci.
  - Zaman sıralı (%80/%20, veri sızıntısız) 3 model kıyaslaması (`results/v4_waiting_ml.md`):
    - Saatlik Ortalama (Baz Çizgi): MAE **6,32 dk**, RMSE **9,05 dk**, $R^2$ = **0,483**
    - Fourier Ridge Regresyon: MAE **4,96 dk**, RMSE **6,77 dk**, $R^2$ = **0,711**
    - **Gradient Boosting (GBDT, saf NumPy):** MAE **3,42 dk (−%46)**, RMSE **4,85 dk**, **$R^2$ = 0,852**, P90 hata **8,10 dk**.
  - Mevcut `waiting.minutes(station, hour)` arayüzüyle `search` ve `plan_trip`'e doğrudan uyumlu.
- **#11 — Veri Kalitesi Ablasyonu (`scripts/eval_data_quality.py`, `results/v4_data_quality_ablation.md`):**
  - Bayat envanter (%30 arıza: dengeli %93,2 vs. dayanıklı %97,1), pik saat bekleme modeli hatası (sabit 5 dk varsayımı 37,0 dk yanılıyor), +%20 tarife sapması (163,7 TL) ve eksik OSM güç etiketi analizi.
- **#13 — v4 GitHub Actions CI Akışı (`.github/workflows/v4_deney.yml`):**
  - Tarayıcıdan tek tıkla (`workflow_dispatch`) tüm v4 deneylerini (AS4 NLP/Öneri, AS5 YOLO/Fizik, #9 ML Bekleme, #11 Veri Kalitesi) ve isteğe bağlı gerçek OSM POI çekimini bulutta çalıştırıp sonuçları `results/` altına işler.
- **#14 — Bilgisayar Mühendisliği Bitirme Tezi Taslağı ve BibTeX (`docs/TEZ_RAPORU_TASLAK.md`, `docs/kaynakca.bib`):**
  - Özet, Abstract, 7 bölümlü tam Türkçe tez taslağı (4 disiplinli literatür taraması, matematiksel formüller, AS1–AS6 nicel bulguları, sınırlılıklar) ve 12 kaynaklı BibTeX dosyası.

## Doğrulama ve Testler
- `tests/test_v4_waiting_ml.py`: 3 yeni ACN-Data + GBDT + planner entegrasyon testi eklendi.
- Tüm test paketi (`python -m unittest discover -s tests -v`): **75 / 75 test başarılı** (0 uyarı, 0 hata).
