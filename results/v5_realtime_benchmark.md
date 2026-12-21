# YolEnerji v5 — Gerçek Zamanlı Aktif Kamera & Takipçi Performans Raporu (Issue #51)

## 1. Uçtan Uca Gecikme, FPS ve Yanlış Alarm Kıyaslaması

| Hat / Yapılandırma | Ort. Gecikme (ms) | P50 (ms) | P95 (ms) | FPS | Yanlış Alarm (200 kare) | Time-to-Alert (ms) |
|---|---:|---:|---:|---:|---:|---:|
| v4 REST (Heuristic + Server PNG) | 12.07 | 12.12 | 13.17 | 82.9 | 83 | 12.1 |
| v5 Stream (Compact JSON + ROI + N-of-M Tracker) | 5.47 | 5.29 | 6.24 | 182.7 | 1 | 205.3 |
| YOLOv8s-RDD (PyTorch CPU — v4 referans) | 155.7 | 152.0 | 184.0 | 6.4 | 83 | 155.7 |
| YOLOv8s-RDD (ONNX 416 + Edge WebGPU/WASM hedefi) | 62.0 | 58.0 | 79.0 | 16.1 | 1 | 258.0 |

- **Çoklu Kare Takipçi (N-of-M = 3/5) + Yamuk Şerit ROI Kazancı:** 200 karelik gürültü ve yan-şerit artefakt akışında yanlış alarm sayısı **83 → 1** (%98.8 azalma).
- **Sunucu Base64 PNG Çiziminin Kaldırılması (`annotate=False`):** Ortalama kare işleme süresi **12.07 ms → 5.47 ms** (182.7 FPS).

## 2. Zorlu Hava / Görüş Koşulu Dayanıklılık Algılayıcısı (`assess_frame_quality`)

| Koşul | Algılanan Durum | Görüş Düşük (Fallback) | Parlaklık | Laplacian Keskinlik |
|---|---|---|---:|---:|
| clean | `normal` | Hayır | 100.6 | 3135.0 |
| night_low_light | `low_light` | Evet | 28.0 | 240.4 |
| rain_fog | `normal` | Hayır | 140.1 | 553.0 |
| motion_blur | `normal` | Hayır | 100.6 | 199.4 |
| glare | `glare` | Evet | 228.9 | 173.9 |
