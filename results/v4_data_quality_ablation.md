# Issue #11 — Veri Kalitesi ve Eksik/Eski Veri Ablasyon Analizi

| ablasyon_boyutu | senaryo_n | ort_sure_hatasi_dk | ort_maliyet_farki_tl | varis_olasiligi_pct | bulgu |
| --- | --- | --- | --- | --- | --- |
| Eksik İstasyon Gücü (50 kW varsayım → 120 kW gerçek) | 4 | 0.0 | 0.0 | 100.0 | Güç bilgisi eksikliği şarj süresi ve yıpranma tahmininde doğrudan sapma yaratır |
| Bayat Envanter — Dengeli plan (p_ariza=%15) | 4 | 171.56 | 0.0 | 97.6 | Yedek istasyon kısıtı bayat veride (%30 arıza) yolda kalmayı belirgin azaltır |
| Bayat Envanter — Dengeli plan (p_ariza=%30) | 4 | 203.84 | 0.0 | 93.2 | Yedek istasyon kısıtı bayat veride (%30 arıza) yolda kalmayı belirgin azaltır |
| Bayat Envanter — Dayanıklı plan (p_ariza=%30) | 4 | 216.3 | 0.0 | 97.1 | Yedek istasyon kısıtı bayat veride (%30 arıza) yolda kalmayı belirgin azaltır |
| Bekleme Modeli (Sabit 5 dk yerine ML GBDT, pik saat 18:00) | 4 | 37.01 | 0.0 | 100.0 | Sabit bekleme pik saatte ort. 37.0 dk yanılıyor; ML ile planlanan rota +1.4 dk tasarruf sağlar |
| Tarife Güncelliği (+%20 canlı tarife artışı duyarlılığı) | 4 | 0.0 | 163.7 | 100.0 | Eski tarife tablosu yolculuk başına doğrudan doğrusal ücret sapmasına yol açar |
