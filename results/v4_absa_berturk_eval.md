# AS4.1b — Gerçek BERTurk (Zero-Shot & Fine-Tuned 3-Sınıf) vs. TF-IDF ML vs. LexiconABSA (Smart Tourism Fold-0, n=300)

| model | dataset | accuracy | macro_f1 | f1_ci95 | f1_pos | f1_neu | f1_neg | mcnemar_p_vs_lex | mcnemar_p_vs_tfidf | ms_per_review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LexiconABSA (Tümcecik + Olumsuzluk) | smart_tourism_absa_1500 (fold0, n=300) | 0.5367 | 0.5273 | [0.467, 0.583] | 0.6118 | 0.4536 | 0.5166 | — | 0.0738 | 0.77 |
| TfidfSoftmaxABSA (1.200 eğitim / 300 test) | smart_tourism_absa_1500 (fold0, n=300) | 0.61 | 0.6089 | [0.552, 0.664] | 0.5759 | 0.597 | 0.6538 | 0.0738 | — | 0.37 |
| BERTurk Zero-Shot (Sengil/ABSA-Turkish-bert-based-small) | smart_tourism_absa_1500 (fold0, n=300) | 0.42 | 0.3179 | [0.275, 0.361] | 0.5351 | 0.0 | 0.4186 | 0.0007 | <0.0001 | 76.37 |
| BERTurk Fine-Tuned 3-Sınıf (Sengil/ABSA-Turkish-bert-based-small, 3 ep) | smart_tourism_absa_1500 (fold0, n=300) | 0.91 | 0.9102 | [0.877, 0.939] | 0.94 | 0.8835 | 0.9072 | <0.0001 | <0.0001 | 46.05 |
