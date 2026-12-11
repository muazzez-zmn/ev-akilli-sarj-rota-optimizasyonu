# PR: YolEnerji v4 (Bilgisayarlı Görü + Fizik Köprüsü + Çok Modlu Web Arayüzü) (#25, #26, #27)

## Özet
Bu Pull Request, **YolEnerji v4** yol haritasının ikinci büyük sütununu (**YOLOv8 Yol Hasarı & Trafik İşareti Algılama + Fiziksel Enerji Köprüsü**) ve tüm üç katmanı (Optimizasyon + Türkçe ABSA Mola Öneri + YOLO Yol Algılama) birleştiren **etkileşimli Flask API + Web Arayüzünü** ekler.

## Kapsanan Issue'lar
- **#25 — YOLOv8 Yol Hasarı (RDD2022) & Trafik İşareti Tespit Motoru:**
  - `yolenerji/road_vision.py`:
    - `YOLORoadDetector`: Ultralytics YOLOv8 + Hugging Face (`dronefreak/rdd2022-yolov8m`, `nezahatkorkmaz/traffic-sign-detection`) desteği.
    - `HeuristicRoadDetector`: GPU/ultralytics kurulu olmayan ortamlarda hem yüklenen gerçek yol fotoğrafından doku/kontrast hasar tespiti hem de 3 Türkiye koridoru demo sahnesi (`clean_highway`, `bolu_cracks`, `toros_potholes`) + Pillow ile kutulu/etiketli PNG çıktısı.
    - Şiddet ağırlıklı **Yol Hasar İndeksi (`RDI ∈ [0, 1]`)** ve en kısıtlayıcı hız sınırı çıkarımı.
- **#26 — Fiziksel Enerji & Süre Köprüsü:**
  - `yolenerji/road_risk.py` & `yolenerji/energy.py`:
    - Bozuk zeminde yuvarlanma direnci artışı (`crr_eff = crr · (1 + 0,45 · RDI · s)`) ve güvenli hız / trafik levhası sınırı (`v_eff`).
    - `RDI = 0` ve hız levhası yokken v3 tüketimiyle 12 ondalık basamağa kadar birebir aynı sonuç.
    - Harita üzerinde koridor yol riski işaretçileri (`corridor_risk_markers`).
- **#27 — Çok Modlu Flask API & Etkileşimli Web Arayüzü:**
  - `api.py`: `GET /api/config` genişletmesi, `POST /api/plan` (`break_profile`, `mode="comfort"`, `road_rdi`, `speed_limit_kmh`), `POST /api/analyze-review` ve `POST /api/detect-road` (örnek sahne + dosya yükleme + canlı fiziksel enerji etkisi).
  - `web/index.html`: Durak altı kişiselleştirilmiş mola/mekân öneri kartları ve ABSA boyut çubukları, **Canlı Türkçe ABSA Laboratuvarı**, **YOLO Dashcam Paneli** (fotoğraf yükleme, tespit kutuları, "Rotaya & Enerjiye Uygula" köprüsü) ve haritada kırmızı/amber yol riski işaretçileri.
- **Opsiyonel AI Bağımlılıkları:** `requirements-ai.txt` (`torch`, `transformers`, `ultralytics`, `huggingface_hub`, `Pillow`, `scikit-learn`).

## Doğrulama ve Testler
- `tests/test_v4_vision.py`: 11 yeni birim ve Flask API entegrasyon testi eklendi.
- Tüm test paketi (`python -m unittest discover -s tests -v`): **72 / 72 test başarılı** (46 v3 + 15 v4 NLP/Öneri + 11 v4 Görü/Fizik/API).
- Canlı `python api.py` sunucusu üzerinde uçtan uca HTTP doğrulaması yapıldı.
