# Issue #9 — Şarj İstasyonu Bekleme Süresi Kestirimi (Zaman Sıralı Kıyaslama)

| model | veri_kaynagi | egitim_n | test_n | mae_min | rmse_min | r2 | p90_err_min | egitim_ms | tahmin_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Saatlik Ortalama (Baz Çizgi) | calibrated_acn_like_2000 | 1600 | 400 | 6.323 | 9.047 | 0.4832 | 15.945 | 0.9 | 0.08 |
| Fourier Ridge Regresyon | calibrated_acn_like_2000 | 1600 | 400 | 4.961 | 6.765 | 0.711 | 11.024 | 1.1 | 0.43 |
| Zaman Serisi Sinir Ağı (Lag-MLP) | calibrated_acn_like_2000 | 1600 | 400 | 2.723 | 3.698 | 0.9137 | 6.139 | 334.2 | 0.58 |
| Gradient Boosting (GBDT) | calibrated_acn_like_2000 | 1600 | 400 | 3.421 | 4.85 | 0.8515 | 8.096 | 1841.5 | 7.93 |
