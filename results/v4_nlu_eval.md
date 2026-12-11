# Issue #34 — 105 Zorlayıcı Türkçe Sorguda Nöro-Sembolik NLU 3'lü Ablasyonu (OOD + Yazım Hatası + 81 İl)

| sistem | sorgu_n | niyet_dogruluk_pct | niyet_macro_f1 | f1_ci95 | ood_red_f1 | slot_f1 | slot_recall | mcnemar_p_vs_regex | ort_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Regex-Only (Eski Baz Çizgi) | 105 | 68.57 | 0.6484 | [0.578, 0.698] | 0.0 | 0.9512 | 0.9455 | — | 0.142 |
| Neural-Only (Char+Word MLP) | 105 | 98.1 | 0.9781 | [0.943, 1.000] | 0.9474 | 0.9512 | 0.9455 | <0.0001 | 2.604 |
| Neuro-Symbolic Hybrid (MLP + 81-İl Guardrail) | 105 | 98.1 | 0.9781 | [0.943, 1.000] | 0.9474 | 0.9578 | 0.9636 | <0.0001 | 0.981 |
