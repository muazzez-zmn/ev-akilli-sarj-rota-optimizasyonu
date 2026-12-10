# PR: YolEnerji v4 (NLP & Öneri Katmanı) — İstasyon Çevresi POI, Türkçe ABSA ve Mola-Duyarlı Pareto Seçimi (#22, #23, #24)

## Özet
Bu Pull Request, **YolEnerji v4** yol haritasının ilk ana sütununu (**Türkçe NLP / Özellik Bazlı Duygu Analizi + Kişiselleştirilmiş Şarj Molası Öneri Motoru + Pareto Rota Köprüsü**) ekler ve projenin kapsamını yalnızca "şarj istasyonu bulma" çerçevesinden çıkarıp bütüncül bir akıllı yolculuk asistanına taşır.

## Kapatılan / Kapsanan Issue'lar
- **#22 — POI & Yorum Altyapısı:**
  - `yolenerji/poi.py`: `POI` veri modeli, Haversine mesafe eşleme, OpenStreetMap etiket normalizasyonu (`yemek`, `kahve`, `dinlenme`, `turizm`, `alisveris`), açık kaynak `Turkish Smart Tourism ABSA` veri seti yükleyici ve çevrimdışı/demo koridor kataloğu.
  - `scripts/fetch_poi.py`: 4 Türkiye koridorundaki şarj istasyonları çevresindeki gerçek OSM mekânlarını Overpass API'den SHA-256 manifestiyle çeken betik.
- **#23 — Türkçe Özellik Bazlı Duygu Analizi (ABSA) Motoru:**
  - `yolenerji/nlp_absa.py`: 5 mola boyutunda (`temizlik`, `yemek_kahve`, `fiyat`, `servis`, `ortam_guvenlik`) çalışan çift arka uçlu analizci:
    - `BERTurkABSA`: Hugging Face `Sengil/ABSA-Turkish-bert-based-small` (kuruluysa otomatik devreye girer).
    - `LexiconABSA`: Türkçe İ/I uyumlu, tümcecik/zıtlık bağlacı (`ama`, `fakat`, `ancak`) ve olumsuzluk (`değil`, `yok`, `hiç`) duyarlı hafif baz çizgi + Bayesçi yumuşatmalı mekân duygu özetleyici.
- **#24 — Hibrit Mola Öneri Motoru & Pareto Köprüsü:**
  - `yolenerji/recommender.py`: 5 sürücü profili (`dengeli`, `hizli_mola`, `yemek_kahve`, `aile`, `turistik`) için ABSA duygusu (%40) + mola süresi uyumu (%25) + varış saati/açıklık (%15) + kategori tercihi (%12) + yürüme mesafesi (%8) hibrit puanlaması ve Türkçe açıklanabilir gerekçe üretimi.
  - `yolenerji/search.py` & `yolenerji/planner.py`: Yeni `mode="comfort"` seçeneği — mevcut Pareto cephesi bozulmadan, istasyon çevresi Mola Kalitesi Skoru yüksek rotayı seçebilme; `plan_trip()` çıktısına durak bazlı top-3 mekân önerisi (`stop_recommendations`) ve `break_quality` eklenmesi.
- **Yol Haritası & Otomasyon:** `docs/V4_ISSUES.md` ve `scripts/create_github_issues.ps1`.

## Doğrulama ve Testler
- `tests/test_v4_nlp.py` ile **15 yeni birim ve entegrasyon testi** eklendi (OSM normalizasyonu, karışık duygulu cümle ayrıştırma, olumsuzluk çevirme, mola süresi/gece açıklık/profil kişiselleştirme ve `comfort` Pareto seçimi).
- Tüm test paketi (`python -m unittest discover -s tests -v`): **61 / 61 test başarılı** (46 mevcut v3 testi + 15 yeni v4 testi, 0 geriye dönük kırılma).
- GitHub Actions CI (`requirements.txt` — yalnız `numpy` ve `pandas`) ile tam uyumlu; ağır `transformers/torch` bağımlılıkları opsiyonel olarak tutulmuştur.

## Sonraki PR
- **PR #2 (Issue #25 & #26):** YOLOv8 Yol Hasarı (RDD2022) & Trafik İşareti Algılama + `energy.py` fiziksel tüketim köprüsü.
