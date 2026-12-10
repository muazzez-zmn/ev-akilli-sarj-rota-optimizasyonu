# PR: YolEnerji v4 — Tez Deneyleri (AS4 & AS5) ve Final README v4 Dokümantasyonu (#28, #29)

## Özet
Bu Pull Request, **YolEnerji v4** yol haritasının son iki issue'sunu (**#28 — AS4 & AS5 Nicel Deneyleri** ve **#29 — Final `README.md` v4 & Akademik Atıflar**) tamamlar.

## Eklenenler ve Bulgular
- **#28 — AS4 (Türkçe ABSA & Mola Öneri) Deneyleri (`scripts/eval_nlp_recommender.py`):**
  - `results/v4_absa_eval.md` / `.csv`: Tümcecik + olumsuzluk duyarlı `LexiconABSA`, cümle-geneli duygu baz çizgisine göre doğruluğu **%83,3 → %93,3**'e, Macro-F1'i **0,781 → 0,906**'ya çıkarır (0,19 ms/yorum; `--berturk` ve `--corpus` ile harici BERTurk/Smart Tourism ABSA kıyaslaması desteklenir).
  - `results/v4_recommender_eval.md` / `.csv`: 40 çok-profilli mola sorgusunda önerilen hibrit model **Precision@1 = 0,925**, **NDCG@3 = 0,965** ve **%100 açıklık uyumu** ile rastgele (NDCG@3 0,386), yalnız mesafe (0,560) ve yalnız yıldız puanı (0,089) stratejilerini açık ara geride bırakır.
  - `results/v4_comfort_pareto_eval.md` / `.csv`: 4 gerçek Türkiye koridorunda `comfort` modu İstanbul–İzmir'de **+3,95 puan mola kalitesi** ve **−33,3 TL maliyet** sağlar (süre farkı +8,5 dk).
- **#28 — AS5 (YOLO Yol Algılama & Fiziksel Enerji) Deneyleri (`scripts/eval_vision_energy.py`):**
  - `results/v4_vision_benchmark.md` / `.csv`: 3 koridor dashcam sahnesinde RDI, hız levhası ve çıkarım süresi/FPS kıyaslaması.
  - `results/v4_vision_energy.md` / `.csv`: 4 gerçek Türkiye koridorunda RDI ∈ {0,00; 0,35; 0,55; 0,80} ve hız levhalarının enerji tüketimi (yuvarlanma direnci ↑ vs. aerodinamik direnç ↓) ve toplam yolculuk süresi (+14 ila +45 dk) üzerindeki etkisi.
- **#29 — Final `README.md` v4:**
  - Yeni çok modlu tez başlığı, AS1–AS5 araştırma soruları ve özet deney tabloları, kurulum rehberi (`requirements-ai.txt` dahil) ve tüm açık kaynak model/veri atıfları (RDD2022, TTVS, BERTurk ABSA, Smart Tourism ABSA, OSM).

## Doğrulama
- Tüm test paketi (`python -m unittest discover -s tests -v`): **72 / 72 test başarılı**.
