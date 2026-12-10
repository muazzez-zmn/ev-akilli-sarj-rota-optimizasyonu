# AS4.1 — Türkçe Özellik Bazlı Duygu Analizi (ABSA) Değerlendirmesi

| model | dataset | n | accuracy | macro_f1 | f1_pos | f1_neu | f1_neg | ms_per_review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cümle-geneli duygu (ABSA yok) | builtin_tr_rest_area_30 | 30 | 0.8333 | 0.7807 | 0.88 | 0.5455 | 0.9167 | 0.266 |
| LexiconABSA (Tümcecik + Olumsuzluk) | builtin_tr_rest_area_30 | 30 | 0.9333 | 0.9056 | 0.9167 | 0.8 | 1.0 | 0.188 |
