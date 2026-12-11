# Issue #32 — Gerçek Açık EV Oturum Verisinde Bekleme Kestirimi (5-Katlı Rolling-Origin Temporal CV)

| model | veri_kaynagi | katman | test_n_toplam | mae_ort_dk | mae_std_dk | rmse_ort_dk | r2_ort | p90_err_dk | p10_p90_kapsama_pct | aralik_genisligi_dk | wilcoxon_p_vs_baz | egitim_ms_kat | tahmin_ms_kat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Saatlik Ortalama (Baz Çizgi) | boulder_ev_sessions_6000.csv | 5 | 3600 | 6.049 | 0.507 | 8.859 | 0.0212 | 12.135 | 78.1 | 16.72 | — | 0.5 | 0.06 |
| Fourier Ridge Regresyon | boulder_ev_sessions_6000.csv | 5 | 3600 | 5.717 | 0.516 | 8.366 | 0.1324 | 10.77 | 77.9 | 15.83 | <0.0001 | 1.5 | 0.2 |
| Gradient Boosting (GBDT) | boulder_ev_sessions_6000.csv | 5 | 3600 | 5.62 | 0.492 | 8.36 | 0.1322 | 11.883 | 78.4 | 16.13 | <0.0001 | 1343.4 | 7.04 |
| Zaman Serisi Sinir Ağı (Lag-MLP) | boulder_ev_sessions_6000.csv | 5 | 3600 | 5.713 | 0.496 | 8.543 | 0.0916 | 12.65 | 78.0 | 15.97 | <0.0001 | 505.0 | 0.38 |
| PyTorch LSTM (4-Saat Pencere) | boulder_ev_sessions_6000.csv | 5 | 3600 | 5.538 | 0.539 | 8.419 | 0.1184 | 12.547 | 77.9 | 15.94 | <0.0001 | 1726.0 | 2.16 |
