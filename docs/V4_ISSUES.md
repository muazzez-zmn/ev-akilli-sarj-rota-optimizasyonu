# YolEnerji v4 — Çok Modlu Akıllı EV Yolculuk Platformu Issue Yol Haritası

Bu belge, mevcut **YolEnerji v3** (fiziksel enerji, karbon, batarya yıpranması ve belirsizliğe dayanıklı rota planlama) üzerine eklenecek **iki özgün Bilgisayar Mühendisliği modülünü** ve bunların mevcut çekirdekle çift yönlü teknik köprülerini kapsayan kapsamlı GitHub Issue planıdır.

- **Hedef Mimari:** Optimizasyon (`yolenerji`) + Türkçe NLP & Hibrit Öneri (`BERTurk ABSA` + `OSM POI`) + Bilgisayarlı Görü (`YOLOv8 RDD2022` Yol Hasarı & Trafik İşareti)
- **Yeni Araştırma Soruları:**
  - **AS4 (NLP & Öneri):** Türkçe özellik bazlı duygu analizi (BERTurk ABSA) ve mola süresi uyumu, şarj durağı mekân öneri kalitesini ve sürücü mola memnuniyetini ne ölçüde artırır; mola kalitesini Pareto seçimine dahil etmenin süre/maliyet takası nedir?
  - **AS5 (Bilgisayarlı Görü & Fizik):** Ön kamera görüntülerinden YOLOv8 ile tespit edilen yol hasarı (çukur/çatlak yoğunluğu) ve hız sınırı levhaları fiziksel enerji modeline (`crr` ve `v_eff`) aktarıldığında, Türkiye koridorlarında enerji tüketimi ve şarj durağı kararları nasıl değişir?

---

## Issue #22 — [Veri & Mimari] İstasyon Çevresi Mekân (POI) Toplama ve Türkçe Yorum Şeması
**Etiketler:** `v4`, `data`, `nlp-recommender`

### Amaç
4 gerçek Türkiye koridorundaki şarj istasyonlarının 1,5 km çevresindeki kafe, restoran, dinlenme tesisi, park ve turistik noktaları (POI) OpenStreetMap (Overpass API) üzerinden toplayan ve açık kaynak Türkçe Turizm ABSA veri setiyle uyumlu veri şemasını kuran altyapıyı geliştirmek.

### Kapsam ve Yapılacaklar
- `scripts/fetch_poi.py`: Mevcut `data/networks/*.json` dosyalarındaki şarj istasyonlarının çevresindeki POI kayıtlarını Overpass API'den çekip `data/poi/<senaryo>_poi.json` + manifest olarak kaydetme (anahtar gerektirmez, ODbL atıflı).
- `yolenerji/poi.py`: `POI` ve `Review` veri yapıları, istasyon–mekân Haversine mesafe eşleme, kategori normalizasyonu (`yemek`, `kahve`, `dinlenme`, `turizm`, `alisveris`) ve çevrimdışı/test çalışması için hazır Türkiye koridoru POI + Türkçe yorum kataloğu yükleyici.
- Açık kaynak `salurumut/Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism` veri seti için ayrıştırıcı destek fonksiyonu.

### Kabul Kriterleri
- [ ] `yolenerji/poi.py` tüm 4 koridor için geçerli POI ve yorum kayıtları döndürebiliyor.
- [ ] `scripts/fetch_poi.py` Overpass API'den canlı POI çekip manifest üretebiliyor.
- [ ] Birim testleri (`tests/test_v4_nlp.py`) ile şema, mesafe ve kategori eşleme doğrulanıyor.

---

## Issue #23 — [NLP] Türkçe Özellik Bazlı Duygu Analizi (ABSA) Motoru (`yolenerji/nlp_absa.py`)
**Etiketler:** `v4`, `nlp`, `ai-ml`

### Amaç
Mola noktaları hakkındaki Türkçe kullanıcı yorumlarını 5 mola boyutunda (**temizlik**, **yemek/kahve**, **fiyat**, **servis/hız**, **ortam/güvenlik**) analiz eden çift motorlu (BERTurk + sözlük baz çizgisi) bir ABSA modülü geliştirmek.

### Kapsam ve Yapılacaklar
- `yolenerji/nlp_absa.py`:
  - **BERTurk ABSA Arka Ucu (`transformers`):** `Sengil/ABSA-Turkish-bert-based-small` (veya yedek `incidelen/bert-base-turkish-sentiment-analysis-cased`) ile cümle/özellik çifti bazlı duygu polaritesi (`positive`, `neutral`, `negative`) ve güven skoru.
  - **Türkçe Sözlük + Dilbilgisi Baz Çizgisi (Lightweight Baseline):** `requirements.txt` dışında ağır bağımlılık olmadan çalışan, olumsuzluk (`değil`, `yok`, `-ma/-me`), pekiştirici (`çok`, `aşırı`, `hiç`) ve zıtlık bağlaçlarını (`ama`, `fakat`, `ancak`) işleyen boyut bazlı Türkçe duygu analizcisi (CI testleri ve tezde BERTurk kıyaslaması için).
  - Mekân ve şarj istasyonu düzeyinde `[0, 1]` aralığında **Mola Kalitesi Skoru (Stop Experience Score)** + boyut kırılımı özetleme.

### Kabul Kriterleri
- [ ] Aynı yorumda karışık duygular (*"Kahvesi harika ama tuvaletler kirli ve fiyatlar pahalı"*) boyut bazında doğru ayrıştırılıyor (`yemek_kahve > 0.7`, `temizlik < 0.3`, `fiyat < 0.3`).
- [ ] `backend="auto"` seçildiğinde `transformers` + model mevcutsa BERTurk, yoksa baz çizgi sorunsuz devreye giriyor.
- [ ] Birim testleri geçiyor ve CI ortamında ekstra ağır paket gerektirmiyor.

---

## Issue #24 — [Öneri Sistemi & Rota Köprüsü] Şarj Molası Mekân Öneri Motoru ve Mola-Duyarlı Pareto Seçimi
**Etiketler:** `v4`, `recommender`, `optimization`

### Amaç
Şarj durağının bekleme+şarj süresine, varış saatine ve kullanıcı profiline göre kişiselleştirilmiş mekân önerisi üretmek ve bu **Mola Kalitesi Skorunu** mevcut Pareto rota seçimine bağlamak.

### Kapsam ve Yapılacaklar
- `yolenerji/recommender.py`:
  - Hibrit puanlama fonksiyonu: `ABSA duygu skoru` + `mola süresi uyumu` (ör. 15 dk molada 60 dk müze önermeme) + `varış saati uyumu` (sabah kahvaltı/kahve, öğle/akşam yemek, gece 7/24 tesis) + `mesafe cezası` + `kullanıcı profil ağırlığı` (`hizli_mola`, `yemek_kahve`, `aile`, `turistik`).
  - Her öneri için Türkçe **açıklanabilir gerekçe** üretimi (*"32 dk şarj süresine uygun · 180 m yürüme · Temizlik %88, Kahve %91"*).
- `yolenerji/search.py` & `yolenerji/planner.py` entegrasyonu:
  - `choose()` fonksiyonuna `break_quality` / `comfort` modu desteği: Pareto cephesindeki yakın süreli alternatifler arasından istasyon çevresi mola kalitesi en yüksek rotayı seçebilme.
  - `plan_trip()` çıktısına her durak için top-K mekân önerisi ve rota geneli ortalama mola kalite skoru ekleme.

### Kabul Kriterleri
- [ ] Farklı kullanıcı profilleri (`hizli_mola`, `yemek_kahve`, `aile`, `turistik`) ve farklı şarj süreleri (15 dk vs 45 dk) anlamlı biçimde farklı sıralamalar üretiyor.
- [ ] `mode="comfort"` seçildiğinde mevcut Pareto cephesi bozulmadan mola kalitesi yüksek rota seçiliyor.
- [ ] Mevcut v3 testlerinin tamamı (46 test) geriye dönük uyumlu şekilde geçiyor.

---

## Issue #25 — [Bilgisayarlı Görü] YOLOv8 Yol Hasarı (RDD2022) ve Trafik İşareti Tespit Motoru (`yolenerji/road_vision.py`)
**Etiketler:** `v4`, `computer-vision`, `yolo`, `ai-ml`

### Amaç
Araç ön kamerasından (dashcam) alınan görüntü veya video karelerinden **YOLOv8** kullanarak yol hasarlarını (çukur, çatlak) ve trafik işaretlerini (hız sınırı, uyarı) tespit eden modüler algılama hattını geliştirmek.

### Kapsam ve Yapılacaklar
- `yolenerji/road_vision.py`:
  - **Yol Hasarı Algılayıcı:** `ultralytics` + Hugging Face `dronefreak/rdd2022-yolov8m` ağırlıklarıyla RDD2022 sınıfları (`D00` boyuna çatlak, `D10` enine çatlak, `D20` timsah çatlağı, `D40` çukur).
  - **Trafik İşareti Algılayıcı:** `nezahatkorkmaz/traffic-sign-detection` / TTVS uyumlu hız sınırı ve uyarı levhası tespiti.
  - Kare başına sınırlayıcı kutular (bounding boxes), güven skorları, şiddet ağırlıklı **Yol Hasar İndeksi (RDI ∈ [0, 1])**, tespit edilen hız sınırı (`detected_speed_limit_kmh`) ve görselleştirilmiş (annotated) çıktı üretimi.
  - Çevrimdışı / GPU'suz ortamlar ve CI testleri için deterministik **sentetik/demo algılama arka ucu** (aynı veri sözleşmesiyle).

### Kabul Kriterleri
- [ ] Tek görüntü ve çok kareli video/kare dizisi analizi çalışıyor.
- [ ] RDI değeri hasar türüne göre ağırlıklı (`D40 çukur > D20 timsah > D10/D00 çatlak`) ve `[0, 1]` aralığında normalize ediliyor.
- [ ] `requirements-ai.txt` kuruluysa gerçek YOLOv8 ağırlıkları yükleniyor, değilse açıklayıcı durum bilgisiyle güvenli geri düşüş sağlanıyor.

---

## Issue #26 — [Fizik Köprüsü] Yol Hasarı ve Hız Sınırının Enerji Modeline (`energy.py`) Entegrasyonu (`yolenerji/road_risk.py`)
**Etiketler:** `v4`, `physics`, `computer-vision`, `optimization`

### Amaç
`road_vision.py` tarafından tespit edilen yol hasarı (`RDI`) ve trafik işareti hız sınırını mevcut fiziksel enerji tüketim modeline (`yolenerji/energy.py`) bağlayarak algılama–planlama kapalı döngüsünü kurmak.

### Kapsam ve Yapılacaklar
- `yolenerji/road_risk.py`:
  - Koridor kenarlarına (`u → v`) yol hasarı (`RDI`) ve tespit edilen hız sınırı profilleri atama (`RoadConditionProfile`).
  - **Fiziksel model güncellemesi:**
    - Bozuk zeminde yuvarlanma direnci artışı: `crr_eff = crr * (1 + alpha_crr * RDI)` (literatürde bozuk/çukurlu asfaltta +%20–%50 yuvarlanma direnci artışı).
    - Güvenli seyir hızı ve tabela kısıtı: `v_eff = min(v_osrm, v_sign, v_osrm * (1 - beta_v * RDI))`
  - `yolenerji/energy.py` içinde opsiyonel `road_conditions` parametresi (verilmezse v3 davranışıyla %100 aynı sonuç).

### Kabul Kriterleri
- [ ] `RDI = 0` ve hız kısıtı yokken `EnergyModel` v3 ile virgülden sonra 9 basamağa kadar birebir aynı tüketimi veriyor.
- [ ] `RDI > 0` olduğunda yuvarlanma direnci kaynaklı tüketim ve/veya sürüş süresi fiziksel olarak tutarlı biçimde değişiyor ve rota planlayıcıya yansıyor.

---

## Issue #27 — [API & Web Arayüzü] Çok Modlu Flask API ve Etkileşimli Arayüz (`api.py`, `web/index.html`)
**Etiketler:** `v4`, `backend`, `frontend`, `ui-ux`

### Amaç
Mevcut Flask API ve Leaflet harita arayüzünü; **Mola Öneri & Türkçe ABSA** ve **YOLO Yol Algılama & Risk Haritası** modüllerini canlı gösterecek şekilde genişletmek.

### Kapsam ve Yapılacaklar
- `api.py` yeni uç noktalar:
  - `POST /api/plan` genişletmesi: `break_profile` ve `road_rdi` (veya koridor yol riski) parametrelerini kabul edip her durak için önerilen mekânları, ABSA puanlarını ve mola kalitesi skorunu döndürme.
  - `POST /api/analyze-review`: Kullanıcının yazdığı herhangi bir Türkçe mola yorumunu anlık olarak 5 boyutta ABSA ile analiz etme.
  - `POST /api/detect-road`: Yüklenen yol fotoğrafını (veya hazır koridor test karesini) YOLO ile analiz edip tespit kutuları, RDI, hız sınırı ve enerji/menzil etkisini döndürme.
- `web/index.html` güncellemeleri:
  - Üst menüde 3 ana görünüm / bölüm: **Rota & Mola Planlayıcı**, **NLP Yorum & Mola Analizi**, **YOLO Yol Algılama (Dashcam)**.
  - Her şarj durağı kartının altında kişiselleştirilmiş mekân önerileri + 5 boyutlu duygu çubukları.
  - Harita üzerinde yol hasarı/uyarı işaretçileri ve fotoğraf yükleyip canlı analiz yapma paneli.

### Kabul Kriterleri
- [ ] `python api.py` ile tüm yeni API uç noktaları ve web arayüzü hatasız çalışıyor.
- [ ] Flask test istemcisiyle tüm endpoint'lerin durum kodları ve JSON şemaları test ediliyor.

---

## Issue #28 — [Deneyler & Değerlendirme] Tez İçin Nicel Benchmark ve Ablasyon Deneyleri
**Etiketler:** `v4`, `experiments`, `thesis`

### Amaç
Bitirme tezi raporunun "Deneysel Sonuçlar ve Değerlendirme" bölümü için tekrarlanabilir, tablo ve CSV/Markdown çıktılı nicel deney betikleri üretmek.

### Kapsam ve Yapılacaklar
- `scripts/eval_nlp_recommender.py`:
  - Türkçe ABSA değerlendirmesi: Sözlük Baz Çizgisi vs. BERTurk ABSA (`Accuracy`, `Macro-F1`, sınıf bazlı F1, çıkarım süresi ms).
  - Öneri motoru değerlendirmesi: Rastgele vs. Sadece Mesafe vs. Sadece Yıldız vs. Hibrit ABSA (`Precision@3`, `NDCG@5`, mola süresi uyum oranı).
  - Mola-duyarlı Pareto seçimi (`comfort` vs. `balanced`) 4 koridorda süre/maliyet/mola kalitesi takas tablosu.
- `scripts/eval_vision_energy.py`:
  - YOLOv8 yol hasarı çıkarım hızı (FPS/ms) ve sınıf dağılımı.
  - 4 koridorda yol hasarı şiddeti (`RDI ∈ {0.0, 0.25, 0.50, 0.75}`) ve hız sınırı değişiminin tüketim (kWh), süre (dk), yolda kalma ve şarj durağı sayısına etkisi.
- Çıktılar: `results/v4_nlp_eval.md`, `results/v4_recommender_eval.md`, `results/v4_vision_energy.md`.

### Kabul Kriterleri
- [ ] Deney betikleri tek komutla çalışıp `results/` altına temiz Markdown + CSV tabloları üretiyor.

---

## Issue #29 — [Testler, Bağımlılıklar & Dokümantasyon] v4 Birim Testleri, `requirements-ai.txt` ve `README.md`
**Etiketler:** `v4`, `testing`, `docs`

### Amaç
Tüm v4 modüllerinin kapsamlı birim testlerini yazmak, GitHub Actions CI uyumluluğunu korumak ve `README.md` dosyasını yeni çok modlu tez kapsamına göre güncellemek.

### Kapsam ve Yapılacaklar
- `requirements-ai.txt`: `torch`, `transformers`, `ultralytics`, `huggingface_hub`, `Pillow`, `scikit-learn`.
- `tests/test_v4_nlp.py` ve `tests/test_v4_vision.py` (ve API entegrasyon testleri).
- `README.md`: YolEnerji v4 mimari diyagramı, AS1–AS5 araştırma soruları, yeni deney bulguları, tüm açık kaynak modeller ve veri setleri (RDD2022, TTVS, BERTurk ABSA, Smart Tourism ABSA Corpus, OSM) için akademik atıf ve lisans bölümü.

### Kabul Kriterleri
- [ ] `python -m unittest discover -s tests -v` komutu hem v3 (46 test) hem yeni v4 testlerinin tamamını %100 başarıyla geçiyor.
- [ ] GitHub Actions `test.yml` yalnız `requirements.txt` ile kırılmadan yeşil kalıyor.
