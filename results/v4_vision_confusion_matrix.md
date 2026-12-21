# Issue #30 — YOLOv8s-RDD (oracl4/RoadDamageDetection) Karışıklık Matrisi (IoU ≥ 0,45, n=60 Gerçek Görüntü)

| Gercek \ Tahmin | D00 | D10 | D20 | D40 | Kaçırılan (FN) |
| --- | --- | --- | --- | --- | --- |
| D00 (Boyuna) | 15 | 0 | 0 | 0 | 21 |
| D10 (Enine) | 1 | 12 | 0 | 0 | 16 |
| D20 (Timsah) | 1 | 0 | 21 | 0 | 5 |
| D40 (Çukur) | 0 | 0 | 1 | 18 | 12 |
| Arka Plan (FP) | 13 | 4 | 9 | 6 | 0 |
