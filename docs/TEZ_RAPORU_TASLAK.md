# BİLGİSAYAR MÜHENDİSLİĞİ BİTİRME ÇALIŞMASI RAPOR TASLAĞI

## Başlık
**YolEnerji v4: Elektrikli Araç Yolculukları İçin Çok Modlu Akıllı Asistan Platformu — Fizik Tabanlı Rota Optimizasyonu, Türkçe ABSA Destekli Mola Öneri Sistemi, ML Bekleme Kestirimi ve YOLOv8 Yol Algılama**

---

## Özet
Elektrikli araçların (EV) şehirlerarası ulaşımda yaygınlaşmasıyla birlikte yolculuk planlaması yalnızca en kısa yol veya en ucuz şarj istasyonu bulma probleminden çıkmış; fiziksel enerji tüketimi, batarya ömrü, şebeke karbon yoğunluğu, istasyon arıza/kuyruk belirsizliği, zorunlu şarj molalarının kalitesi ve yol yüzeyi koşullarının birlikte ele alınmasını gerektiren çok disiplinli bir bilgisayar mühendisliği problemine dönüşmüştür. Bu bitirme çalışmasında, Türkiye'nin dört ana şehirlerarası koridorunda (İstanbul–Ankara, İstanbul–İzmir, Bursa–Ankara, Ankara–Antalya) çalışan çok modlu bir akıllı seyahat ve karar destek platformu (**YolEnerji v4**) tasarlanmış ve geliştirilmiştir.

Platform dört bütünleşik teknik katmandan oluşmaktadır: (1) Hız, yükseklik farkı, dış sıcaklık, batarya C-oranı yıpranması, yaşam döngüsü şebeke CO2 salımı ve yedek istasyon kısıtını birleştiren üç ölçütlü Pareto rota optimizasyon motoru; (2) Caltech ACN-Data şemasıyla uyumlu, Fourier döngüsel zaman öznitelikleri ve Gradient Boosted Decision Trees (GBDT) kullanan istasyon bekleme süresi kestirim modülü; (3) şarj istasyonu çevresindeki mekânları (OpenStreetMap POI) 5 boyutta (temizlik, yemek/kahve, fiyat, servis, ortam/güvenlik) değerlendiren Türkçe Özellik Bazlı Duygu Analizi (BERTurk ABSA + tümcecik/olumsuzluk duyarlı baz çizgi) ve mola süresi/saat uyumlu hibrit öneri motoru; (4) araç ön kamerası (dashcam) görüntülerinden YOLOv8 (RDD2022 + TTVS) ile yol hasarı (çukur/çatlak) ve trafik işareti tespit ederek elde edilen Yol Hasar İndeksini (`RDI`) ve hız sınırını doğrudan fiziksel enerji modeline (`crr` ve `v_eff`) bağlayan bilgisayarlı görü katmanı.

Gerçek Türkiye koridorları üzerindeki deneyler; sabit tüketim varsayımının fiziksel model altında senaryoların %69'unda yolda kalmaya yol açtığını, GBDT bekleme modelinin saatlik ortalama baz çizgiye göre MAE hatasını 6,32 dk'dan 3,42 dk'ya (%46 azalma; $R^2=0,852$) düşürdüğünü, tümcecik duyarlı Türkçe ABSA'nın cümle-geneli duygu analizine göre doğruluğu %83,3'ten %93,3'e (Macro-F1 0,906) çıkardığını, hibrit mola öneri motorunun 40 çok-profilli sorguda NDCG@3 = 0,965 ve %100 açıklık uyumuna ulaştığını ve yol hasarı (`RDI=0,80`) ile 70 km/s hız levhasının koridorlarda yuvarlanma direncini ×1,18 artırırken yolculuk süresini ortalama +44,7 dk uzattığını göstermiştir. Tüm sistem 83 birim/API entegrasyon testi ve GitHub Actions sürekli entegrasyon (CI) hattı ile doğrulanmıştır.

**Anahtar Kelimeler:** Elektrikli Araç Rota Optimizasyonu, Çok Ölçütlü Pareto Arama, Türkçe Özellik Bazlı Duygu Analizi (ABSA), Hibrit Öneri Sistemleri, YOLOv8 Yol Hasarı Tespiti (RDD2022), Makine Öğrenmesi ile Kuyruk Kestirimi.

---

## Abstract
As electric vehicles (EVs) expand into intercity highway travel, trip planning has evolved beyond single-objective shortest-path charging station search into a multidisciplinary computer engineering problem involving physical energy modeling, battery degradation, grid carbon intensity, station reliability and queueing, mandatory charging-break experience, and road surface perception. This thesis presents **YolEnerji v4**, a multimodal intelligent EV journey platform built and evaluated on four real Turkish highway corridors (Istanbul–Ankara, Istanbul–Izmir, Bursa–Ankara, Ankara–Antalya).

The platform integrates four coupled layers: (1) a tri-objective Pareto label-setting planner incorporating speed/grade/temperature physics, C-rate battery wear, lifecycle grid CO2, and backup-station reliability; (2) an ACN-Data-compatible machine learning waiting-time predictor comparing Hourly Mean, Fourier Ridge Regression, and Gradient Boosted Decision Trees (GBDT); (3) a Turkish Aspect-Based Sentiment Analysis (BERTurk ABSA + clause/negation-aware baseline) and context-aware hybrid charging-break Point-of-Interest (POI) recommender coupled back into Pareto route selection (`comfort` mode); and (4) a YOLOv8 dashcam perception module (RDD2022 road damage and TTVS traffic sign detection) feeding a Road Damage Index (`RDI`) and detected speed limits directly into rolling resistance (`crr`) and effective speed (`v_eff`) inside the physical energy model. Experiments demonstrate that GBDT reduces wait-time MAE by 46% ($R^2=0.852$), clause-aware Turkish ABSA raises accuracy from 83.3% to 93.3% (Macro-F1 0.906), hybrid break recommendation achieves NDCG@3 = 0.965, and heavy road damage (`RDI=0.80`) with 70 km/h speed limits increases rolling resistance by 18% and extends trip time by +44.7 minutes. The entire codebase is validated by 83 automated unit/API tests and GitHub Actions CI.

**Keywords:** Electric Vehicle Routing, Multi-Objective Pareto Search, Turkish Aspect-Based Sentiment Analysis, Hybrid Recommender Systems, YOLOv8 Road Damage Detection, Machine Learning Queue Prediction.

---

## 1. Giriş

### 1.1 Problem Tanımı ve Motivasyon
Geleneksel elektrikli araç (EV) rota planlama çalışmaları çoğunlukla tekil bir optimizasyon problemine — sabit tüketim (kWh/100 km) varsayımıyla A noktasından B noktasına en kısa veya en ucuz şarj duraklarını bulmaya — odaklanmaktadır. Ancak gerçek şehirlerarası sürüş koşullarında bu yaklaşım dört temel açıdan yetersiz kalmaktadır:

1. **Fiziksel ve operasyonel gerçeklik açığı:** Otoyol hızlarında aerodinamik direnç ($v^2$), geçitlerdeki eğim değişimleri, kış aylarında ısıtma yükü, yüksek C-oranlı DC şarjın batarya yıpranmasına etkisi, şebekenin karbon yoğunluğu ve istasyon arızaları rota güvenliğini doğrudan belirler.
2. **İstasyon kuyruk belirsizliği:** Şarj istasyonlarında bekleme süreleri günün saati, hafta içi/sonu düzeni, soket kapasitesi ve güç kademesine göre doğrusal olmayan biçimde değişir; sabit bekleme varsayımı pik saatlerde ciddi varış süresi sapmalarına yol açar.
3. **Zorunlu mola deneyimi:** İçten yanmalı bir araçta 3 dakika süren yakıt ikmali, EV yolculuklarında 25–45 dakikalık zorunlu bir şarj molasına dönüşür. Mevcut rota planlayıcılar sürücünün bu süreyi çevredeki hangi güvenli, temiz ve süreye uygun mekânda geçireceğini modellememektedir.
4. **Yol yüzeyi algılama kopukluğu:** Çukurlu veya çatlaklı yol kesimleri ile hız sınırı/yol çalışması levhaları hem sürüş güvenliğini hem yuvarlanma direnci (`crr`) üzerinden enerji tüketimini hem de yolculuk süresini etkiler.

### 1.2 Çalışmanın Özgün Katkısı
Bu çalışma, mevcut EV rota optimizasyon çekirdeğini üç ayrı Bilgisayar Mühendisliği disipliniyle (**Doğal Dil İşleme + Öneri Sistemleri**, **Bilgisayarlı Görü / Nesne Tespiti** ve **Makine Öğrenmesi Zaman Serisi Kestirimi**) kapalı döngü (çift yönlü) teknik köprülerle birleştirmektedir:
- **NLP/Öneri ↔ Optimizasyon Köprüsü:** İstasyon çevresi mekânların 5 boyutlu Türkçe ABSA yorum analizinden elde edilen *Mola Kalitesi Skoru*, Pareto cephesinde yeni `comfort` moduyla rota seçimini doğrudan etkiler.
- **Bilgisayarlı Görü → Fizik Köprüsü:** Dashcam görüntüsünden YOLOv8 ile çıkarılan *Yol Hasar İndeksi (RDI)* ve hız levhası bilgisi `energy.py` içindeki yuvarlanma direnci (`crr_eff`) ve etkin seyir hızı (`v_eff`) denklemlerine doğrudan girdi olur.
- **ML Kestirim → Arama Motoru Köprüsü:** ACN-Data uyumlu GBDT bekleme modeli, arama motorunun `waiting.minutes(station, hour)` arayüzüne doğrudan takılır.

### 1.3 Araştırma Soruları
- **AS1 (Fiziksel Enerji):** Sabit tüketimle yapılan planlar (v2), hız, eğim ve sıcaklığı içeren fiziksel tüketim modeli altında güvenli midir?
- **AS2 (Karbon & Yıpranma):** Batarya yıpranması ve şebeke karbonu maliyete katıldığında rota ve şarj kararları nasıl değişir?
- **AS3 (Dayanıklılık):** Yedek istasyon kısıtı, istasyon arızası altında varış olasılığını ne kadar artırır ve bunun süre/maliyet bedeli nedir?
- **AS4 (Türkçe ABSA & Mola Öneri):** Tümcecik/olumsuzluk duyarlı Türkçe ABSA ve süre/saat uyumlu hibrit öneri modeli, şarj molası öneri kalitesini (Precision@1, NDCG@3) ne kadar artırır; mola kalitesini Pareto seçimine katmanın süre/maliyet takası nedir?
- **AS5 (Yol Algılama & Fizik Köprüsü):** Dashcam görüntülerinden tespit edilen yol hasarı (`RDI`) ve hız levhaları fiziksel enerji modeline aktarıldığında enerji tüketimi ve yolculuk süresi nasıl değişir?
- **AS6 (ML Bekleme & Veri Kalitesi):** Makine öğrenmesi (GBDT) tabanlı bekleme kestirimi baz çizgiye göre hatayı ne kadar azaltır ve eksik güç/bayat envanter gibi veri kalitesi sorunları planlamayı nasıl etkiler?

---

## 2. Literatür Taraması

### 2.1 Elektrikli Araç Rota Optimizasyonu, Fiziksel Enerji ve Batarya Yıpranması
EV rota planlama literatüründe enerji tüketimi genellikle sabit kWh/100 km kabul edilirken, AAA (2019) testleri dış sıcaklığın ve iklimlendirmenin menzili kışın %41'e kadar düşürebildiğini göstermiştir. Batarya sağlığı açısından Wang ve ark. (2011), Arrhenius tabanlı yarı-ampirik modelle yüksek C-oranlı hızlı şarjın kapasite kaybını üstel biçimde artırdığını ortaya koymuş; BloombergNEF (2025) batarya paket birim maliyetlerini (~99 $/kWh) raporlamıştır. Şebeke kaynaklı yaşam döngüsü salımları IPCC AR5 (2014) faktörleriyle, halka açık DC hızlı şarj istasyonlarının çalışırlık belirsizliği ise Rempel ve ark. (2022) (~%23 arıza/kullanılamazlık oranı) tarafından incelenmiştir.

### 2.2 Şarj İstasyonu Bekleme ve Doluluk Kestirimi
Lee ve ark. (2019), Caltech kampüsündeki halka açık şarj oturumlarını içeren **ACN-Data** açık veri setini yayımlayarak şarj talebinin gün içi çok tepeli ve hafta içi/sonu farklılaşan yapısını ortaya koymuştur. Literatürde saatlik ortalamalar ve doğrusal regresyonlar yüksek yoğunluklu kuyruk etkileşimlerini yakalamakta yetersiz kalırken, ağaç tabanlı gradyan artırma (GBDT/XGBoost) yöntemleri doğrusal olmayan güç–soket–saat etkileşimlerinde belirgin biçimde daha düşük MAE/RMSE değerleri vermektedir.

### 2.3 Türkçe Özellik Bazlı Duygu Analizi (ABSA) ve Mola/Turizm Öneri Sistemleri
Cümle düzeyindeki klasik duygu analizi *"Kahvesi harika ama tuvaletler çok kirli"* gibi karışık duygulu değerlendirmeleri tek bir etikete indirgeyerek kritik bilgiyi kaybeder. Türkçe için BERTurk (Schweter, 2020) tabanlı ABSA modelleri ve akıllı turizm alanında etiketlenmiş Türkçe ABSA veri setleri (Salur ve Aydın, 2022), her boyutun ayrı puanlanmasını sağlamaktadır. Öneri sistemlerinde ise yalnızca mesafe veya yıldız puanı yerine bağlam (süre, saat, açıklık) ve yorum duygusunu birleştiren hibrit yaklaşımlar daha yüksek NDCG ve kullanıcı memnuniyeti sunmaktadır.

### 2.4 Derin Öğrenme ile Yol Hasarı (RDD2022) ve Trafik İşareti Tespiti
Arya ve ark. (2022), çok uluslu dashcam görüntülerinden oluşan **RDD2022** veri setini (`D00` boyuna çatlak, `D10` enine çatlak, `D20` timsah çatlağı, `D40` çukur) standartlaştırmıştır. Tek aşamalı nesne tespit mimarisi **YOLOv8** (Jocher ve ark., 2023), gerçek zamanlı çıkarım hızı ve yüksek mAP dengesiyle yol hasarı ve Türkiye trafik işaretleri (**TTVS**, İTÜ Racing Driverless, 2024) tespitinde yaygın biçimde kullanılmaktadır. Bu çalışma, söz konusu algılama çıktısını yalnızca görsel bir uyarı olarak bırakmayıp doğrudan EV fiziksel yuvarlanma direnci (`crr`) modeline bağlamasıyla literatürden ayrışmaktadır.

---

## 3. Sistem Mimarisi ve Yöntem

### 3.1 Fiziksel Enerji ve Yol Hasarı Köprüsü (`energy.py`, `road_risk.py`)
Her yol kenarı $(u \to v)$ için tüketilen enerji, hız ($v$), eğim ($\Delta h$), dış sıcaklık ($T$) ve yol hasarı indeksini ($RDI \in [0, 1]$) içerir:

$$c_{rr,\text{eff}} = c_{rr} \cdot (1 + \alpha_{crr} \cdot RDI \cdot s)$$

$$v_{\text{aff}} = \min\!\big(v_{\text{OSRM}} \cdot (1 - \beta_v \cdot RDI),\; v_{\text{levha}}\big), \qquad v_{\text{eff}} = \frac{1}{\frac{1-s}{v_{\text{OSRM}}} + \frac{s}{v_{\text{aff}}}}$$

$$E(u,v) = k \cdot \frac{(m g c_{rr,\text{eff}} + \tfrac{1}{2}\rho C_d A v_{\text{eff}}^2) d}{\eta_s} f_T(T) + E_{\text{eğim}}(\Delta h) + P_{\text{HVAC}}(T)\cdot t_{\text{eff}}$$

Burada $s \in [0,1]$ koridorun hasarlı kesim oranıdır. $RDI=0$ ve hız levhası yokken model v3 ile tam özdeştir.

### 3.2 Üç Ölçütlü Pareto Arama ve Mola-Duyarlı Seçim (`search.py`, `wear.py`, `carbon.py`, `robust.py`)
SoC durum grafiği üzerinde $\varepsilon$-baskınlık budamalı etiket araması; toplam süre, toplam maliyet (şarj ücreti + C-oranı batarya yıpranması) ve şebeke CO2 salımı üzerinde Pareto cephesi üretir. Dayanıklı modda (`backup=True`) her durağa, o durak arızalıysa başka bir uyumlu istasyona ulaşabilecek yedek SoC payıyla varılması zorunlu tutulur. Konfor modunda (`comfort`) ise Pareto cephesi içinden şu genelleştirilmiş maliyet en küçüklenir:

$$J(r) = \text{Maliyet}(r) + \frac{\text{Süre}(r)}{60} \cdot \text{VOT} + \text{CO}_2(r)\cdot p_{\text{CO}_2} - V_{\text{mola}} \cdot Q_{\text{mola}}(r)$$

### 3.3 Türkçe ABSA ve Hibrit Mola Öneri Motoru (`poi.py`, `nlp_absa.py`, `recommender.py`)
Mekân yorumları 5 boyutta (`temizlik`, `yemek_kahve`, `fiyat`, `servis`, `ortam_guvenlik`) incelenir. `BERTurkABSA` arka ucu önceden eğitilmiş `Sengil/ABSA-Turkish-bert-based-small` modelini çalıştırırken, hafif `LexiconABSA` arka ucu zıtlık bağlaçları (`ama`, `fakat`, `ancak`) ile tümcecik ayırma ve Türkçe olumsuzluk (`değil`, `hiç`, `yok`) tersleme uygular. Her aday mekân için hibrit öneri skoru:

$$S(p \mid \text{durak}) = 0{,}40\,S_{\text{ABSA}} + 0{,}25\,S_{\text{süre}} + 0{,}15\,S_{\text{saat}} + 0{,}12\,S_{\text{kategori}} + 0{,}08\,S_{\text{mesafe}}$$

### 3.4 YOLOv8 Yol Hasarı & Trafik İşareti Algılama (`road_vision.py`)
`YOLORoadDetector`, Hugging Face üzerinden `dronefreak/rdd2022-yolov8m` ve `nezahatkorkmaz/traffic-sign-detection` ağırlıklarını yükler. Tespit edilen her hasarın sınıf şiddeti ($D40=1{,}00 > D20=0{,}70 > D10=0{,}45 > D00=0{,}35$), güven skoru ve alan çarpanı doyum fonksiyonuyla ($RDI = 1 - e^{-s/1{,}6}$) normalize edilir. GPU/ağır bağımlılık olmayan ortamlarda `HeuristicRoadDetector` aynı veri sözleşmesiyle çalışır.

### 3.5 Makine Öğrenmesi ile Bekleme Süresi Kestirimi (`waiting_ml.py`)
Saatlik döngüsel Fourier öznitelikleri ($\sin/\cos(2\pi k h/24),\; k \in \{1,2,3\}$), hafta sonu göstergesi, DC/AC türü, istasyon gücü ve soket sayısı etkileşimleri çıkarılarak zaman sıralı %80/%20 eğitim-test ayrımında **Saatlik Ortalama**, **Fourier Ridge** ve saf NumPy **Gradient Boosted Decision Trees (GBDT)** modelleri kıyaslanmıştır.

---

## 4. Uygulama ve Çok Modlu Arayüz
Sistem modüler Python çekirdeği (`yolenerji/`), Flask REST API (`api.py`: `/api/config`, `/api/plan`, `/api/analyze-review`, `/api/detect-road`) ve Leaflet tabanlı tek sayfa web arayüzünden (`web/index.html`) oluşmaktadır. Arayüz; 6 canlı KPI kartı, haritada rota/istasyon/YOLO yol riski katmanı, Pareto dağılım grafiği, şarj durakları altında kişiselleştirilmiş ilk 3 mekân önerisi + 5 boyutlu ABSA çubukları, canlı Türkçe ABSA test laboratuvarı ve fotoğraf yüklemeli YOLO dashcam analiz paneli ("Rotaya & Enerjiye Uygula" köprüsüyle) sunar.

---

## 5. Deneysel Değerlendirme ve Bulgular

### 5.1 Rota Optimizasyonu, Fiziksel Enerji ve Dayanıklılık (AS1 – AS3)
4 Türkiye koridorunda 144 senaryo üzerinde yapılan deneylerde (`results/v3_summary.md`):
- Sabit tüketimli v2 planları fiziksel model altında **%69 (100/144) yolda kalmıştır** (AS1).
- Batarya yıpranması şarj ücretinin **%29'u** kadar ek gizli maliyet oluşturmuş; v3 dengeli plan açgözlü stratejiye göre ortalama **245 dk daha kısa** ve **47 TL daha az yıpranmalı** bulunmuştur (AS2).
- Yedek istasyon kısıtı (`backup=True`) %15 istasyon arızasında varış olasılığını **%94'ten %99'a**, %25 arızada **%90'dan %97'ye** çıkarmıştır; süre bedeli yalnızca **+7 dk**'dır (AS3).

### 5.2 Türkçe ABSA ve Mola Öneri Değerlendirmesi (AS4)
- **ABSA Kıyaslaması (`results/v4_absa_eval.md`):** Zıtlık ve olumsuzluk içeren 30 etiketli mola yorumunda cümle-geneli duygu analizi **%83,3 doğruluk (Macro-F1 0,781)** alırken, tümcecik ve olumsuzluk duyarlı `LexiconABSA` **%93,3 doğruluk (Macro-F1 0,906; F1-Negatif 1,000)** değerine 0,19 ms/yorum hızla ulaşmıştır.
- **Mola Sıralama Kıyaslaması (`results/v4_recommender_eval.md`):** 40 çok-profilli sorguda önerilen hibrit model **Precision@1 = 0,925**, **NDCG@3 = 0,965** ve **%100 açıklık uyumu** elde ederek Rastgele (`NDCG@3 = 0,386`), Yalnız Mesafe (`0,560`) ve Yalnız Yıldız Puanı (`0,089`) yöntemlerini belirgin biçimde geride bırakmıştır.
- **Mola-Duyarlı Pareto Takası (`results/v4_comfort_pareto_eval.md`):** 4 koridorda 16 senaryoda `comfort` modu, özellikle İstanbul–İzmir koridorunda rotayı daha kaliteli mola durağına kaydırarak **+3,95 puan mola kalitesi** ve **−33,3 TL maliyet tasarrufu** (+8,5 dk süre karşılığında) sağlamıştır.

### 5.3 Dashcam Yol Hasarı ve Fiziksel Enerji Duyarlılığı (AS5)
`results/v4_vision_energy.md` bulgularına göre koridorun %50'sinde hasar ve hız levhası uygulandığında:
- `RDI = 0,00` (temiz otoyol): `crr × 1,00`, 105,94 kWh, 460,7 dk.
- `RDI = 0,35` + 100 km/s: `crr × 1,08`, 104,04 kWh (−%1,8), 474,9 dk (+14,2 dk).
- `RDI = 0,55` + 80 km/s: `crr × 1,12`, 100,47 kWh (−%5,1), 488,2 dk (+27,5 dk).
- `RDI = 0,80` + 70 km/s: `crr × 1,18`, 97,10 kWh (−%8,3), 505,4 dk (+44,7 dk).

Sonuçlar ilginç bir fiziksel rekabeti ortaya koymaktadır: bozuk zemin yuvarlanma direncini +%18 artırırken, çukur ve hız levhası kaynaklı yavaşlama aerodinamik direnci ($v^2$) daha baskın biçimde düşürerek direkt enerjiyi azaltmakta, ancak toplam yolculuk süresini **+44,7 dk** uzatmaktadır.

### 5.4 ML Bekleme Kestirimi ve Veri Kalitesi Ablasyonu (AS6 — Issue #9 & #11)
- **ML Bekleme Kestirimi (`results/v4_waiting_ml.md`):** 2000 zaman sıralı oturum üzerinde (1600 eğitim / 400 test):
  - Saatlik Ortalama (Baz Çizgi): MAE = **6,32 dk**, RMSE = **9,05 dk**, $R^2 = 0,483$, P90 hata = 15,95 dk.
  - Fourier Ridge Regresyon: MAE = **4,96 dk**, RMSE = **6,77 dk**, $R^2 = 0,711$, P90 hata = 11,02 dk.
  - Gradient Boosting (GBDT): MAE = **3,42 dk (−%46)**, RMSE = **4,85 dk**, $R^2 = 0,852$, P90 hata = 8,10 dk.
  - **Zaman Serisi Sinir Ağı (Lag-MLP, 3-saat pencere + Adam):** MAE = **2,72 dk (−%57)**, RMSE = **3,70 dk**, **$R^2 = 0,914$**, P90 hata = **6,14 dk**.
- **Veri Kalitesi Ablasyonu (`results/v4_data_quality_ablation.md`):**
  - **Bayat envanter (%30 arıza/hayalet istasyon):** Dengeli planda varış olasılığı **%97,6 → %93,2**'ye düşerken, yedek istasyon kısıtlı dayanıklı plan **%97,1**'de (+3,9 puan) korumaktadır.
  - **Bekleme modeli kalitesi (pik saat 18:00):** Sabit 5 dk bekleme varsayımı, ML (GBDT) bekleme modeli altında ortalama **37,0 dk süre tahmini hatasına** yol açmaktadır.
  - **Tarife güncelliği (+%20 canlı artış):** Yolculuk başına ortalama **163,7 TL** doğrusal maliyet sapması oluşturmaktadır.
  - **Eksik güç etiketi (50 kW varsayımı → 120 kW gerçek):** Ana otoyol koridorlarında seçilen baskın DC istasyonların (120–250 kW) OSM güç etiketleri mevcut olduğundan, eksik etiketli istasyonlar (239/293) ana rota süresinde 0,0 dk sapma yaratmış; ancak tali/yedek durak seçiminde şeffaf uyarı önemini korumuştur.

---

## 6. Tartışma, Sınırlılıklar ve Gelecek Çalışmalar
1. **Gerçek zamanlı veri sınırları:** OSM istasyonlarının büyük bölümünde güç etiketi eksik olduğundan 50 kW DC / 22 kW AC varsayımı yapılmakta ve kullanıcıya açıkça bildirilmektedir; canlı EPDK/OCPP doluluk ve dinamik tarife entegrasyonu gelecek çalışma konusudur.
2. **Ön eğitimli ağır modeller:** CI taşınabilirliği için `BERTurkABSA` ve `YOLORoadDetector` opsiyonel (`requirements-ai.txt`) bırakılmıştır; GPU destekli ortamda geniş ölçekli Türkiye dashcam ve Smart Tourism ABSA korpusu üzerinde ince ayar (fine-tuning) ile doğruluk daha da artırılabilir.
3. **Eğim çözünürlüğü:** Mevcut ağda yükseklik düğüm bazlı net farktır; gelecekte yol geometrisi boyunca segment bazlı 3D eğim profili eklenebilir.

---

## 7. Sonuç
Bu çalışma, klasik EV şarj rotası optimizasyonunu fiziksel gerçekçilik, batarya/karbon sürdürülebilirliği, makine öğrenmesi tabanlı kuyruk tahmini, Türkçe duygu analizi destekli kişiselleştirilmiş mola önerisi ve YOLOv8 yol algılama katmanlarıyla birleştirerek özgün, modüler ve testlerle doğrulanmış bir Bilgisayar Mühendisliği bitirme projesi ortaya koymuştur.

---

## Kaynakça
Tüm akademik kaynakların BibTeX kayıtları [`docs/kaynakca.bib`](kaynakca.bib) dosyasında yer almaktadır.
