# AS4.1 — Türkçe Özellik Bazlı Duygu Analizi (ABSA) Değerlendirmesi

| model | dataset | n | accuracy | macro_f1 | f1_ci95 | f1_pos | f1_neu | f1_neg | mcnemar_p_vs_lex | ms_per_review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cümle-geneli Sözlük (ABSA yok) | smart_tourism_absa_1500.csv | 1500 | 0.4427 | 0.4162 | [0.392, 0.445] | 0.5318 | 0.3369 | 0.38 | 0.0003 | 0.763 |
| LexiconABSA (Tümcecik + Olumsuzluk) | smart_tourism_absa_1500.csv | 1500 | 0.4807 | 0.4745 | [0.449, 0.501] | 0.5284 | 0.442 | 0.4529 | — | 0.832 |
| TfidfLinearSVM (5-Katlı CV) | smart_tourism_absa_1500.csv | 1500 | 0.5907 | 0.5915 | [0.570, 0.615] | 0.5558 | 0.5726 | 0.6462 | <0.0001 | 0.385 |
| TfidfSoftmaxABSA (Yön-Koşullu, 5-Katlı CV) | smart_tourism_absa_1500.csv | 1500 | 0.6073 | 0.6069 | [0.584, 0.632] | 0.5657 | 0.5898 | 0.6654 | <0.0001 | 0.446 |
