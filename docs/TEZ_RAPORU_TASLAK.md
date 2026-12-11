# BİLGİSAYAR MÜHENDİSLİĞİ BİTİRME ÇALIŞMASI RAPOR TASLAĞI

## Başlık
**YolEnerji v4: Elektrikli Araç Yolculukları İçin Çok Modlu, Kapalı-Döngü Akıllı Asistan Platformu — 3B Fizik Tabanlı Pareto Rota Optimizasyonu, Fine-Tuned BERTurk ABSA Destekli Mola Öneri Sistemi, PyTorch LSTM + Conformal Bekleme Kestirimi, YOLOv8s-RDD Yol Algılama ve Nöro-Sembolik Türkçe NLU**

---

## Özet
Elektrikli araçların (EV) şehirlerarası ulaşımda hızla yaygınlaşmasıyla birlikte yolculuk planlaması yalnızca en kısa yol veya en ucuz şarj istasyonu bulma probleminden çıkmış; 3B fiziksel enerji tüketimi, batarya ömrü, şebeke karbon yoğunluğu, stokastik istasyon kuyrukları, zorunlu şarj molalarının kalitesi, yol yüzeyi hasarı algılama ve doğal dil etkileşiminin birlikte ele alınmasını gerektiren çok disiplinli bir Bilgisayar Mühendisliği problemine dönüşmüştür. Bu bitirme çalışmasında, Türkiye'nin dört ana otoyol koridoru (İstanbul–Ankara, İstanbul–İzmir, Bursa–Ankara, Ankara–Antalya) ile 81 il arası dinamik yönlendirmeyi destekleyen çok modlu ve kapalı-döngü bir karar destek platformu (**YolEnerji v4**) tasarlanmış, gerçek açık veri kümeleri üzerinde bilimsel olarak değerlendirilmiş ve ürün düzeyinde uygulanmıştır.

Platform beş bütünleşik katmandan oluşmaktadır: (1) Hız, 3B segment kümülatif tırmanış/rejenerasyon, dış sıcaklık, batarya C-oranı yıpranması, EPİAŞ/IPCC yaşam döngüsü $\text{CO}_2$ salımı ve yedek istasyon kısıtını birleştiren **4-Amaçlı Pareto Rota Optimizasyon Motoru** (9 gerçek Türkiye EV modeli + 81 il dinamik ağı); (2) **City of Boulder (CC0) 6.000 gerçek EV şarj oturumu** üzerinde 5-katlı zaman-sıralı çapraz doğrulama ile eğitilen ve **Split-Conformal `[P10, P90]`** belirsizlik bandı üreten **PyTorch LSTM / GBDT Bekleme Kestirimi**; (3) Overpass API'den çekilmiş **4.876 gerçek OpenStreetMap POI** ve **Salur & Aydın (IEEE ASYU 2021) 1.500 gerçek Türkçe turizm yorumu** üzerinde 5 boyutta çalışan **Fine-Tuned 3-Sınıf BERTurk ABSA** ve Pareto `comfort` moduna geri beslenen hibrit mola öneri motoru; (4) **RDD2022** gerçek doğrulama görüntüleri (`JP+CZ+IN`, `n=60`, `123` GT kutu) üzerinde değerlendirilmiş **YOLOv8s-RDD** yol hasarı algılama modülü ve tespit edilen Yol Hasar İndeksini (`RDI`) GPS/km-segment bazında doğrudan fiziksel yuvarlanma direncine (`crr`) ile SQLite kitle kaynaklı hasar haritasına bağlayan kapalı-döngü köprü; (5) **105 çekişmeli Türkçe sorgu** üzerinde doğrulanan **Nöro-Sembolik Türkçe NLU Asistanı** ve 5-senaryolu **Karşı-Olgu (What-If) XAI** modülü.

Gerçek veri kümeleri üzerindeki istatistiksel olarak sınanmış deney sonuçları şunları göstermiştir: Sabit tüketimli v2 planları fiziksel model altında senaryoların **%69'unda (100/144)** yolda kalmakta; 3B kümülatif tırmanış/iniş fiziği `bursa-ankara` koridorunda klasik net-$\Delta h$ modelinin kaçırdığı **+3,18 kWh (+%3,32)** gizli enerjiyi yakalamaktadır. **Fine-Tuned 3-Sınıf BERTurk ABSA**, 1.500 yorumluk derlemin Fold-0 testinde (`n=300`) **%91,00 doğruluk** ve **0,9102 Macro-F1** (`%95 GA [0,877, 0,939]`, McNemar $p < 0,0001$) başarısına ulaşarak hem sözlük (`%53,67`) hem TF-IDF (`%61,00`) hem de 2-sınıflı Zero-Shot BERTurk'ü (`%42,00`) anlamlı biçimde geride bırakmıştır. Hibrit mola öneri motoru 40 çok-profilli sorguda **Precision@1 = 0,925** ve **NDCG@3 = 0,965** elde etmiştir. **PyTorch LSTM**, 6.000 Boulder EV oturumunun 5-katlı zaman-sıralı CV değerlendirmesinde en düşük MAE'yi (**5,538 ± 0,539 dk**, Wilcoxon $p < 0,0001$) ve `%77,9–%78,4` ampirik Split-Conformal kapsaması (hedef `%80`) sağlamıştır. **YOLOv8s-RDD (`oracl4`)**, 60 gerçek RDD2022 karesinde **mAP@0.5 = 0,5080**, **F1 = 0,6154** (`AP_D20 = 0,7629`, `AP_D40 = 0,5626`) ve fizik köprüsü açısından kritik **RDI Pearson $r = +0,7585$** başarısına 155,7 ms/kare (6,4 FPS) hızla ulaşmıştır. **Nöro-Sembolik Türkçe NLU**, 105 çekişmeli sorguda **%98,10 niyet doğruluğu**, **0,9781 Macro-F1** (`%95 GA [0,943, 1,000]`), **0,9474 OOD red F1** (McNemar $p < 0,0001$) ve **0,9578 Slot F1** skorlarını 0,981 ms/sorgu gecikmeyle yakalamıştır. Tüm platform; SQLite kalıcı veritabanı, OpenAPI/Swagger (`/docs`), modüler ön yüz, Docker dağıtımı, %100 başarılı API yük testi, **10/10 SHA-256 veri manifesti**, **9 adet 300 DPI akademik şekil** ve **109 otomatik birim/entegrasyon testi** (GitHub Actions CI yeşil) ile doğrulanmıştır.

**Anahtar Kelimeler:** Elektrikli Araç Rota Optimizasyonu, Çok Amaçlı Pareto Arama, Fine-Tuned BERTurk ABSA, Hibrit Mola Öneri Sistemi, YOLOv8s-RDD Yol Hasarı Tespiti, PyTorch LSTM, Split-Conformal Tahmin, Nöro-Sembolik Türkçe NLU, Karşı-Olgu XAI.

---

## Abstract
As electric vehicles (EVs) scale across intercity highways, journey planning has evolved far beyond shortest-path charging search into a multidisciplinary computer engineering challenge uniting 3D physical energy modeling, battery degradation, grid carbon intensity, stochastic charging queues, mandatory break quality, dashcam road-damage perception, and natural-language interaction. This thesis presents **YolEnerji v4**, a closed-loop multimodal EV trip planning and decision-support platform validated on four real Turkish highway corridors (Istanbul–Ankara, Istanbul–Izmir, Bursa–Ankara, Ankara–Antalya) and extended to 81-province dynamic routing across Turkey.

YolEnerji v4 couples five integrated layers: (1) a 4-objective Pareto label-setting planner (duration, cost + C-rate wear, lifecycle $\text{CO}_2$, break quality) with 3D cumulative ascent/descent physics and 9 real Turkish-market EV models; (2) a **PyTorch LSTM / GBDT** charging-queue predictor trained on **6,000 real public-domain (CC0) City of Boulder EV charging sessions** via 5-fold rolling-origin temporal CV with **Split-Conformal `[P10, P90]`** calibrated uncertainty intervals fed directly into Monte Carlo reliability simulation; (3) a **Fine-Tuned 3-Class BERTurk ABSA** engine evaluated on **1,500 real Turkish Smart Tourism reviews (Salur & Aydın, IEEE ASYU 2021)** and **4,876 real Overpass OpenStreetMap POIs**, coupled back into Pareto search (`comfort` mode); (4) a pretrained **YOLOv8s-RDD** dashcam detector evaluated on **60 real RDD2022 validation frames (`123` GT boxes)** feeding GPS/km-segment Road Damage Index (`RDI`) directly into physical rolling resistance (`crr`) and a persistent SQLite crowdsourced hazard map; and (5) a **Neuro-Symbolic Turkish NLU** assistant (`105` adversarial queries) plus 5-scenario **Counterfactual What-If XAI**.

Empirical evaluations with paired statistical significance testing (`McNemar`, `Wilcoxon`, `95% Bootstrap CI`) show: **Fine-Tuned 3-Class BERTurk ABSA** achieves **91.00% accuracy / 0.9102 Macro-F1** (`p < 0.0001` vs Lexicon & TF-IDF); hybrid break recommendation reaches **NDCG@3 = 0.965** and **P@1 = 0.925**; **PyTorch LSTM** achieves the lowest waiting MAE (**5.538 ± 0.539 min**, Wilcoxon `p < 0.0001`, empirical conformal coverage `77.9–78.4%`); **YOLOv8s-RDD** reaches **mAP@0.5 = 0.5080**, **F1 = 0.6154**, and **RDI Pearson r = +0.7585** (`6.4 FPS` on CPU); 3D cumulative grade captures **+3.32% (+3.18 kWh)** hidden energy on `bursa-ankara`; 8/8 unseen Turkish intercity routes plan feasibly; and **Neuro-Symbolic NLU** attains **98.10% intent accuracy** and **0.9474 OOD F1** (`p < 0.0001`, `0.981 ms/query`). The full platform ships with SQLite persistence, OpenAPI/Swagger (`/docs`), modular frontend, Docker packaging, 100%-success API load tests, **10/10 SHA-256 data manifests**, **9 publication-grade 300 DPI figures**, and **109 automated tests** passing in GitHub Actions CI.

**Keywords:** Electric Vehicle Routing, Multi-Objective Pareto Search, BERTurk Turkish ABSA, Hybrid Recommender Systems, YOLOv8 Road Damage Detection, PyTorch LSTM, Split-Conformal Prediction, Neuro-Symbolic NLU, Counterfactual XAI.

---

## 1. Giriş

### 1.1 Problem Tanımı ve Motivasyon
Geleneksel elektrikli araç (EV) rota planlama çalışmaları çoğunlukla tekil bir optimizasyon problemine — sabit tüketim (kWh/100 km) varsayımıyla A noktasından B noktasına en kısa veya en ucuz şarj duraklarını bulmaya — odaklanmaktadır. Ancak gerçek şehirlerarası sürüş koşullarında bu yaklaşım beş temel açıdan yetersiz kalmaktadır:

1. **Fiziksel 3B enerji ve operasyonel gerçeklik açığı:** Otoyol hızlarında aerodinamik direnç ($v^2$), dağ geçitlerindeki kümülatif tırmanış/iniş rejenerasyon kayıpları (net $\Delta h$ ile görünmeyen gizli enerji), kış aylarında ısıtma yükü, yüksek C-oranlı DC şarjın batarya yıpranmasına etkisi, şebekenin karbon yoğunluğu ve istasyon arızaları rota güvenliğini doğrudan belirler.
2. **Stokastik istasyon kuyruk belirsizliği:** Gerçek halka açık şarj oturumlarında bekleme süreleri soket kapasitesi, günün saati ve hafta sonu örüntülerine göre doğrusal olmayan ve gürültülü biçimde değişir; sabit 5 dk bekleme varsayımı yoğun saatlerde ciddi varış süresi sapmalarına yol açar.
3. **Zorunlu mola deneyimi:** İçten yanmalı bir araçta 3 dakika süren yakıt ikmali, EV yolculuklarında 25–45 dakikalık zorunlu bir şarj molasına dönüşür. Klasik rota planlayıcılar istasyon çevresindeki gerçek mekânların kalitesini ve yorum duygusunu rota kararına dâhil etmemektedir.
4. **Yol yüzeyi algılama ve kitle paylaşımı kopukluğu:** Çukurlu veya çatlaklı yol kesimleri ile hız sınırı levhaları hem sürüş güvenliğini hem yuvarlanma direnci (`crr`) üzerinden enerji tüketimini hem de yolculuk süresini etkiler; bir sürücünün dashcam kamerasının gördüğü hasar sonraki sürücülerin rotasına aktarılmamaktadır.
5. **Doğal dil etkileşimi ve açıklanabilirlik eksikliği:** Sürücüler karmaşık 15 parametreli formlar yerine Türkçe doğal dille niyet belirtmek (*"Togg ile İstanbul'dan Samsun'a konforlu git"*) ve önerilen rotanın neden seçildiğini karşı-olgusal (What-If) yanıtlarla anlamak ister.

### 1.2 Çalışmanın Özgün Katkısı ve Kapalı-Döngü Köprüler
YolEnerji v4, klasik EV rota optimizasyonunu dört ayrı Bilgisayar Mühendisliği disipliniyle (**Bilgisayarlı Görü**, **Türkçe NLP & Öneri Sistemleri**, **Derin Zaman Serisi & Conformal Belirsizlik** ve **Nöro-Sembolik NLU & XAI**) yüzeysel eklentiler yerine birbirini besleyen **kapalı-döngü (closed-loop)** mimari köprülerle birleştirir:

- **Köprü 1 (YOLOv8s-RDD → 3B Fizik + SQLite Kitle Haritası):** Dashcam görüntülerinden tespit edilen hasarlar (`D00`–`D40`) ve hız levhaları, GPS/km-segment bazında doğrudan `energy.py` içindeki $c_{rr,\text{eff}}$ ve $v_{\text{eff}}$ terimlerini günceller; `POST /api/hazards` ile SQLite veritabanına işlenen hasarlar sonraki sürücülerin `/api/plan` çağrısına otomatik yansıtılır.
- **Köprü 2 (Fine-Tuned BERTurk ABSA + 4.876 OSM POI → 4-Amaçlı Pareto):** 5 boyutlu Türkçe duygu analizinden türetilen *Mola Kalitesi Skoru*, 4. amaç olarak `search.py` içindeki Pareto baskınlık budamasına (`comfort` modu) geri beslenir.
- **Köprü 3 (PyTorch LSTM + Split-Conformal `[P10, P90]` → Monte Carlo Gürbüzlük):** 6.000 gerçek City of Boulder oturumundan öğrenilen kalibre artık dağılımı, `robust.py` içindeki Monte Carlo simülasyonuna doğrudan örneklem sağlar.
- **Köprü 4 (Nöro-Sembolik Türkçe NLU → 81-İl Dinamik Planlayıcı & XAI):** Char+Word MLP + 81-il bulanık eşleyici ve alan-dışı (OOD) koruyucu, doğal dil isteklerini 0,98 ms'de yapılandırılmış planlama parametrelerine çevirir ve 5 karşı-olgu senaryosuyla Türkçe açıklar.

### 1.3 Araştırma Soruları (AS1 – AS7)
- **AS1 (Fiziksel Enerji & 3B Eğim):** Sabit tüketimle yapılan planlar fiziksel model altında güvenli midir; 3B kümülatif tırmanış/iniş modeli klasik net-$\Delta h$ modeline göre ne kadar gizli enerji yakalar?
- **AS2 (Karbon & Batarya Yıpranması):** Batarya C-oranı yıpranması ve şebeke karbonu maliyete katıldığında rota ve şarj kararları nasıl değişir?
- **AS3 (Dayanıklılık):** Yedek istasyon kısıtı, istasyon arızası altında varış olasılığını ne kadar artırır?
- **AS4 (Fine-Tuned BERTurk ABSA & Mola Öneri):** 1.500 gerçek Smart Tourism yorumunda Fine-Tuned 3-Sınıf BERTurk ABSA, sözlük/TF-IDF ve Zero-Shot baz çizgilere göre istatistiksel olarak anlamlı kazanım sağlar mı; 4.876 gerçek OSM POI ile mola kalitesi Pareto aramasına nasıl yansır?
- **AS5 (Gerçek RDD2022 YOLOv8s-RDD & Fizik Köprüsü):** Gerçek RDD2022 doğrulama karelerinde ön-eğitimli YOLOv8 modelleri sezgisel baz çizgiye göre `mAP@0.5` ve `RDI` korelasyonunda ne kadar üstündür; yol hasarı ve hız levhaları enerji/süreyi nasıl etkiler?
- **AS6 (Gerçek EV Oturumlarında LSTM + Split-Conformal & Veri Kalitesi):** 6.000 gerçek City of Boulder oturumunda 5-katlı zaman-sıralı CV ile PyTorch LSTM/GBDT hatayı ne kadar düşürür ve Split-Conformal `[P10, P90]` hedef %80 kapsamayı sağlar mı?
- **AS7 (Nöro-Sembolik NLU, 81-İl Ölçekleme & Ürün Performansı):** Char+Word MLP + 81-il hibrit NLU çekişmeli ve alan-dışı (OOD) sorgularda Regex baz çizgiyi ne kadar aşar; SQLite/OpenAPI/Docker platformu eşzamanlı yük altında nasıl performans gösterir?

---

## 2. Literatür Taraması ve Benzer Çalışmalarla Karşılaştırma

### 2.1 İlgili Alanlar
- **EV Rota Optimizasyonu, Fizik ve Batarya:** Çok ölçütlü en kısa yol problemi Martins (1984) ve enerji-eniyilemeli EV yönlendirmesi Baum ve ark. (2019) tarafından formüle edilmiştir. AAA (2019) soğuk havanın menzili %41'e kadar düşürdüğünü, Wang ve ark. (2011) ile Pelletier ve ark. (2017) yüksek C-oranlı şarjın batarya ömrünü üstel azalttığını, BloombergNEF (2025) paket maliyetlerini (~99 $/kWh), IPCC AR5 (2014) şebeke karbon faktörlerini ve Rempel ve ark. (2022) DC hızlı şarj istasyonlarının ~%23 arıza oranını raporlamıştır.
- **Şarj Kuyruğu Zaman Serisi ve Belirsizlik:** Lee ve ark. (2019) ACN-Data ve City of Boulder (2024) açık EV oturum verileriyle zamansal yoğunluğu göstermiştir. Friedman (2001) GBDT, Hochreiter & Schmidhuber (1997) LSTM ve Romano ve ark. (2019) Split-Conformal kalibrasyonu, stokastik kuyruk tahmininde nokta doğruluğu ile kalibre güven aralığını birleştirmektedir.
- **Türkçe ABSA ve Hibrit Öneri:** Schweter (2020) BERTurk ön-eğitimli Türkçe dil modelini, Salur & Aydın (IEEE ASYU 2021, TÜBİTAK 119E655) Smart Tourism Türkçe ABSA derlemini, Burke (2002) ise bağlamsal hibrit öneri mimarilerini tanımlamıştır.
- **Yol Hasarı Algılama ve Açıklanabilirlik:** Arya ve ark. (2022) RDD2022 çok uluslu yol hasarı veri setini (`D00`–`D40`), Jocher ve ark. (2023) YOLOv8'i, İTÜ Racing Driverless (2024) TTVS Türkiye trafik işaretleri veri setini, Wachter ve ark. (2017) ise Karşı-Olgu (Counterfactual) XAI yaklaşımını geliştirmiştir.

### 2.2 10 Boyutlu İlgili Çalışmalar ve Özgünlük Karşılaştırma Matrisi

| Özellik / Boyut | Klasik EVRP Akademik Tezler | ABRP / Google Maps | PlugShare | **YolEnerji v4 (Bu Çalışma)** |
|---|:---:|:---:|:---:|:---:|
| 1. 3B Kümülatif Tırmanış/Rejenerasyon + Sıcaklık Fiziği | Kısmi (çoğu sabit) | Evet | Hayır | **Evet (`+3,32%` gizli enerji)** |
| 2. Batarya C-Oranı Yıpranması + EPİAŞ Yaşam Döngüsü $\text{CO}_2$ | Nadiren birlikte | Hayır | Hayır | **Evet (4-Amaçlı Pareto)** |
| 3. Gerçek EV Oturumu ile LSTM + Split-Conformal `[P10, P90]` | Hayır | Kapalı kaynak | Hayır | **Evet (6.000 Boulder, `%78,4` kapsama)** |
| 4. Türkçe Fine-Tuned BERTurk 3-Sınıf ABSA (`%91,00`) | Hayır | Hayır | Yalnız yıldız | **Evet (1.500 ASYU + 4.876 OSM POI)** |
| 5. Mola Kalitesinin Pareto Arama Motoruna Geri Beslenmesi | Hayır | Hayır | Hayır | **Evet (`comfort` 4. amaç)** |
| 6. Gerçek RDD2022 YOLOv8s-RDD Yol Hasarı Algılama | Hayır | Hayır | Hayır | **Evet (`mAP@0.5=0,508`, `r=+0,759`)** |
| 7. Yol Hasarının `crr` Fiziğine & SQLite Kitle Haritasına Bağlanması | Hayır | Hayır | Hayır | **Evet (GPS/km-segment kapalı döngü)** |
| 8. Nöro-Sembolik Türkçe NLU + OOD Reddi (`%98,10`) | Hayır | Sınırlı ses | Hayır | **Evet (105 sorgu, `0,98 ms`, OOD `0,947`)** |
| 9. 5-Senaryolu Karşı-Olgu XAI (What-If) Türkçe Açıklama | Hayır | Hayır | Hayır | **Evet (`explain.py`)** |
| 10. Açık Tekrarlanabilirlik (SHA-256 + 109 CI Test + OpenAPI/Docker) | Nadiren | Kapalı | Kapalı | **Evet (10/10 manifest, Swagger, Docker)** |

---

## 3. Sistem Mimarisi ve Yöntem

![Şekil 1: YolEnerji v4 4 Katmanlı Çok Modlu Kapalı-Döngü Sistem Mimarisi](../figures/fig1_system_architecture.png)
*Şekil 1: YolEnerji v4'ün 4 katmanlı modüler mimarisi ve kapalı-döngü veri/algoritma geri besleme köprüleri.*

### 3.1 3B Segment Fiziksel Enerji ve GPS/km-Segment Yol Hasarı Köprüsü (`energy.py`, `road_risk.py`)
Her yol kenarı $(u \to v)$ için yuvarlanma direnci ve etkin seyir hızı, tespit edilen yol hasarı indeksi ($RDI \in [0, 1]$) ve hız sınırı levhasına ($v_{\text{levha}}$) göre kesim bazında güncellenir:

$$c_{rr,\text{eff}} = c_{rr} \cdot (1 + 0{,}22 \cdot RDI \cdot s), \qquad v_{\text{aff}} = \min\!\big(v_{\text{OSRM}} \cdot (1 - 0{,}35 \cdot RDI),\; v_{\text{levha}}\big)$$

Klasik net yükseklik farkı ($\Delta h = h_v - h_u$) yerine, OSRM/DEM profilinden çıkarılan **kümülatif tırmanış** ($H_+ \ge 0$) ve **kümülatif iniş** ($H_- \ge 0$) terimleri rejeneratif frenleme verimi ($\eta_{\text{regen}} = 0{,}60$) ve aktarma verimi ($\eta_s$) ile ayrı ayrı modellenir:

$$E_{\text{3B}}(u,v) = k \cdot \frac{(m g c_{rr,\text{eff}} + \tfrac{1}{2}\rho C_d A v_{\text{eff}}^2) d}{\eta_s} f_T(T) + \frac{m g H_+}{\eta_s} - \eta_{\text{regen}}\, m g H_- + P_{\text{HVAC}}(T)\cdot t_{\text{eff}}$$

Türkiye pazarındaki **9 gerçek EV modeli** (`Togg T10X V1/V2`, `Tesla Model Y RWD/LR`, `BYD Atto 3`, `Renault Megane E-Tech`, `Hyundai Ioniq 5 800V LR`, `Volvo EX30 ER`, `MG4 Comfort`) gerçek batarya kapasitesi, ağırlık, $C_d A$ ve doğrusal olmayan CC-CV şarj eğrileriyle `vehicle.py` ve `energy.py` içinde tanımlanmıştır. 4 ana otoyol koridoruna ek olarak `dynamic_route.py` 81 ilin tamamı arasında dinamik rota ağı üretir.

### 3.2 4-Amaçlı Pareto Arama ve Mola-Duyarlı Seçim (`search.py`, `wear.py`, `carbon.py`, `robust.py`)
SoC durum grafiği üzerinde $\varepsilon$-baskınlık budamalı etiket araması; toplam süre, toplam maliyet (şarj ücreti + C-oranı batarya yıpranması), yaşam döngüsü şebeke $\text{CO}_2$ salımı ve `comfort` modunda **4. amaç olarak mola kalitesi ($Q_{\text{mola}}$)** üzerinde Pareto cephesi üretir:

$$J(r) = \text{Maliyet}(r) + \frac{\text{Süre}(r)}{60} \cdot \text{VOT} + \text{CO}_2(r)\cdot p_{\text{CO}_2} - V_{\text{mola}} \cdot Q_{\text{mola}}(r)$$

### 3.3 Fine-Tuned 3-Sınıf BERTurk ABSA ve Bağlamsal Mola Öneri Motoru (`poi.py`, `nlp_absa.py`, `recommender.py`)
4 ana koridorda Overpass API'den çekilmiş **4.876 gerçek OSM POI** (gerçek `wheelchair`, `wifi`, `outdoor_seating`, `cuisine`, `brand` etiketleriyle) ile **Salur & Aydın (IEEE ASYU 2021)** derleminden dengeli **1.500 benzersiz Türkçe yorum** (500 Pozitif / 500 Nötr / 500 Negatif) kullanılmıştır. 5 model kıyaslanmıştır: Cümle-geneli sözlük, `LexiconABSA`, `TfidfLinearSVM`, `TfidfSoftmaxABSA`, 2-sınıflı Zero-Shot BERTurk ve **Fine-Tuned 3-Sınıf BERTurk ABSA** (üst 2 Transformer katmanı, 3 epoch). Hibrit öneri skoru:

$$S(p \mid \text{durak}) = 0{,}40\,S_{\text{ABSA}} + 0{,}25\,S_{\text{süre}} + 0{,}15\,S_{\text{saat}} + 0{,}12\,S_{\text{kategori}} + 0{,}08\,S_{\text{mesafe}}$$

### 3.4 Gerçek RDD2022 YOLOv8s-RDD Algılama (`road_vision.py`)
`YOLORoadDetector`, öncelikli olarak `oracl4/RoadDamageDetection` (`YOLOv8_Small_RDD.pt`) ağırlıklarını kullanarak `D00` (boyuna çatlak), `D10` (enine çatlak), `D20` (timsah çatlağı) ve `D40` (çukur) sınıflarını tespit eder; sınıf ağırlıkları ($D40=1{,}00 > D20=0{,}70 > D10=0{,}45 > D00=0{,}35$), güven skoru ve alan çarpanı ile $RDI = 1 - e^{-s/1{,}6} \in [0, 1]$ hesaplanır. Çok kareli `inspect_frames_for_segment()` hattı dashcam akışını doğrudan GPS/km-segment `RoadSegmentRisk` nesnesine dönüştürür.

### 3.5 PyTorch LSTM + Split-Conformal Bekleme Kestirimi (`waiting_ml.py`)
**City of Boulder (CC0) 6.000 gerçek EV şarj oturumu** (`38` istasyon) üzerinde 5-katlı zaman-sıralı çapraz doğrulama (Rolling-Origin CV, toplam `3.600` test örneği) ile 5 model kıyaslanmıştır: `Saatlik Ortalama`, `Fourier Ridge`, `GBDT`, `Lag-MLP` ve 4-saatlik kayan pencereli `PyTorch LSTM`. Her model için ayrılmış zaman-sıralı kalibrasyon diliminde **Split-Conformal `[P10, P90]`** artık kuantilleri hesaplanıp Monte Carlo güvenilirlik motoruna (`robust.py`) bağlanmıştır.

### 3.6 Nöro-Sembolik Türkçe NLU, Karşı-Olgu XAI ve Kalıcı Platform (`nlu_assistant.py`, `explain.py`, `db.py`, `api.py`)
- **NLU:** Karakter (3–4 gram) + kelime TF-IDF → 64 ReLU → 5-sınıf Softmax (`plan_trip`, `what_if`, `analyze_review`, `detect_road`, `out_of_domain`) sinir ağı, 81-il bulanık yazım onarımı, 12 EV modeli çıkarımı, çok turlu bağlam belleği ve kural koruyucularıyla birleştirilmiştir.
- **Kalıcı Platform:** `yolenerji/db.py` (`trips`, `road_hazards`, `poi_reviews` tabloları), 14+ uç noktalı Flask REST API + OpenAPI 3.0 / Swagger UI (`/docs`, `/openapi.json`, `/health`), modüler ön yüz (`web/index.html`, `web/assets/styles.css`, `web/assets/app.js`) ve `Dockerfile` / `docker-compose.yml`.

---

## 4. Deneysel Değerlendirme ve Bulgular

### 4.1 Çok Amaçlı Pareto Optimizasyonu, 3B Eğim ve 81-İl Ölçekleme (AS1 – AS3)
4 ana Türkiye koridorundaki 144 senaryoda (`results/v3_summary.md`): sabit tüketimli v2 planları **%69 (100/144) yolda kalmış**, batarya yıpranması şarj ücretinin **%29'u** kadar ek maliyet yaratmış ve yedek istasyon kısıtı (`backup=True`) %15 arızada varış olasılığını **%94 → %99**'a (+5 puan), %25 arızada **%90 → %97**'ye çıkarmıştır.

![Şekil 2: Çok Amaçlı Pareto Cephesi Ödünleşimleri](../figures/fig2_pareto_front_tradeoffs.png)
*Şekil 2: Ankara–Antalya ve İstanbul–Ankara kış senaryolarında Süre, Maliyet, CO₂ ve Mola Kalitesi Pareto cephesi.*

**3B Segment Tırmanış/Rejenerasyon Bulguları (`results/v4_3d_elevation_eval.md`):**

| Koridor | Mesafe (km) | Net $\Delta h$ (m) | Kümülatif Tırmanış (m) | Kümülatif İniş (m) | Net-$\Delta h$ (kWh) | 3B Segment (kWh) | Gizli Enerji Farkı |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bursa-ankara` | 481,1 | +669 | 1646,9 | 977,9 | 95,78 | 98,96 | **+3,18 kWh (+%3,32)** |
| `istanbul-ankara` | 444,2 | +829 | 1620,5 | 791,5 | 88,89 | 91,46 | **+2,57 kWh (+%2,90)** |
| `istanbul-izmir` | 477,3 | −28 | 452,0 | 480,0 | 99,19 | 100,66 | **+1,47 kWh (+%1,48)** |
| `ankara-antalya` | 536,3 | −812 | 372,0 | 1184,0 | 83,71 | 84,92 | **+1,21 kWh (+%1,45)** |

**81-İl Dinamik Yönlendirme (`results/v4_ev_catalog_dynamic.md`):** Daha önce hiç görülmemiş **8/8 Türkiye koridorunda** (`İstanbul→Samsun 764 km`, `Ankara→Gaziantep 627 km`, `İstanbul→Adana 876 km`, `İzmir→Antalya`, `Bursa→Antalya`, `Eskişehir→İzmir`, `Ankara→Konya`, `İstanbul→Edirne`) 8 farklı gerçek EV modeliyle **%100 uygulanabilir** planlama doğrulanmıştır.

### 4.2 Gerçek RDD2022 YOLOv8s-RDD Algılama ve Fiziksel Enerji Köprüsü (AS5)
60 gerçek RDD2022 `val` karesi (`20 Japonya + 20 Çekya + 20 Hindistan`, `123` GT kutu) üzerindeki kıyaslama (`results/v4_vision_real_yolov8.md`):

| Model | `mAP@0.5` | `AP (D20)` | `AP (D40)` | Kesinlik | Duyarlılık | Kutu F1 | RDI MAE | RDI Pearson $r$ | CPU ms/kare (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HeuristicRoadDetector` (Baz) | 0,0099 | 0,0099 | 0,0099 | 0,0000 | 0,0000 | 0,0000 | 0,3820 | −0,2432 | 71,0 (14,1) |
| `YOLOv8s (dronefreak)` | 0,2563 | 0,5612 | 0,0099 | 0,5152 | 0,2764 | 0,3598 | 0,2668 | +0,2781 | 163,0 (6,1) |
| `YOLOv8m (dronefreak)` | 0,2496 | 0,4866 | 0,0099 | 0,5161 | 0,2602 | 0,3459 | 0,2720 | +0,3084 | 380,3 (2,6) |
| **`YOLOv8s-RDD (oracl4)`** | **0,5080** | **0,7629** | **0,5626** | **0,7529** | **0,5203** | **0,6154** | **0,2077** | **+0,7585** | **155,7 (6,4)** |

![Şekil 3: Gerçek RDD2022 Dashcam Kareleri Üzerinde YOLOv8s-RDD Tespit Kolajı](../figures/fig3_yolo_real_detections.png)
*Şekil 3: Japonya, Çekya ve Hindistan RDD2022 doğrulama karelerinden 6 gerçek YOLOv8s-RDD yol hasarı tespiti ve RDI çıktıları.*

![Şekil 3b: RDD2022 4-Model Kıyaslaması ve 5×5 Karışıklık Matrisi](../figures/fig3b_yolo_benchmark_and_cm.png)
*Şekil 3b: 4 algılayıcının mAP@0.5 / F1 / RDI Pearson $r$ kıyaslaması ve YOLOv8s-RDD sınıf bazlı karışıklık matrisi.*

![Şekil 7: Dashcam RDI + Hız Levhası ve 3B Segment Eğim Enerji Analizi](../figures/fig7_vision_energy_and_3d_grade.png)
*Şekil 7: (a) RDI artışı ile hız sınırı düşüşünün fiziksel rekabet etkisi (ağır çukur + 70 km/s'de süre +44,7 dk, enerji −%8,25); (b) 3B kümülatif tırmanış/iniş gizli enerji farkı.*

### 4.3 Fine-Tuned BERTurk ABSA ve Bağlamsal Mola Öneri Motoru (AS4)
**Salur & Aydın (IEEE ASYU 2021) 1.500 gerçek Türkçe turizm yorumu** üzerinde 5-katlı CV (`results/v4_absa_eval.md`) ve Fold-0 derin öğrenme kıyaslaması (`results/v4_absa_berturk_eval.md`):

| Model | Test Kümesi | Doğruluk (%) | Macro-F1 | %95 Bootstrap GA | F1-Poz | F1-Nötr | F1-Neg | McNemar $p$ | ms/yorum |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Cümle-Geneli Sözlük | 5-CV (`n=1500`) | 44,27 | 0,4162 | `[0,392, 0,445]` | 0,5318 | 0,3369 | 0,3800 | 0,0003 | 0,76 |
| `LexiconABSA` | 5-CV (`n=1500`) | 48,07 | 0,4745 | `[0,449, 0,501]` | 0,5284 | 0,4420 | 0,4529 | — | 0,83 |
| `TfidfLinearSVM` | 5-CV (`n=1500`) | 59,07 | 0,5915 | `[0,570, 0,615]` | 0,5558 | 0,5726 | 0,6462 | `<0,0001` | 0,39 |
| `TfidfSoftmaxABSA` | 5-CV (`n=1500`) | 60,73 | 0,6069 | `[0,584, 0,632]` | 0,5657 | 0,5898 | 0,6654 | `<0,0001` | 0,45 |
| `BERTurk Zero-Shot (2-Sınıf)` | Fold-0 (`n=300`) | 42,00 | 0,3179 | `[0,275, 0,361]` | 0,5351 | 0,0000 | 0,4186 | `<0,0001` | 76,37 |
| **`BERTurk Fine-Tuned 3-Sınıf (3 ep)`** | **Fold-0 (`n=300`)** | **91,00** | **0,9102** | **`[0,877, 0,939]`** | **0,9400** | **0,8835** | **0,9072** | **`<0,0001`** | **46,05** |

![Şekil 4: Türkçe ABSA Kıyaslaması, %95 Bootstrap GA ve Sınıf Bazlı F1](../figures/fig4_absa_comparison_and_ci.png)
*Şekil 4: Smart Tourism derleminde Fine-Tuned 3-Sınıf BERTurk'ün +30 puanlık anlamlı sıçraması ve Zero-Shot'un Nötr sınıf çöküşü.*

Hibrit mola öneri motoru 40 sorguda **Precision@1 = 0,925**, **NDCG@3 = 0,965** ve **%100 açıklık uyumu** sağlamıştır. 4-amaçlı `comfort` Pareto araması 4.876 gerçek OSM POI ile `ankara-antalya` koridorunda 4 senaryonun 2'sinde rotayı değiştirerek yalnızca `+0,64 dk` ve `+4,36 TL` karşılığında **+2,90 puan** mola kalitesi kazandırmıştır (16 senaryo geneli `+0,72 puan`, Wilcoxon $p = 0,3711$ — bilimsel şeffaflıkla raporlanmıştır).

### 4.4 Gerçek Boulder EV Oturumlarında ML Bekleme Kestirimi ve Split-Conformal (AS6)
**City of Boulder (CC0) 6.000 gerçek EV şarj oturumunda** 5-katlı Rolling-Origin Zaman Serisi CV (`test_n = 3.600`, `results/v4_waiting_ml.md`):

| Model | MAE Ort. ± Std (dk) | RMSE (dk) | P90 Hata (dk) | Split-Conformal `[P10, P90]` Kapsama (%) | Wilcoxon $p$ (vs Baz) |
|---|---:|---:|---:|---:|---:|
| Saatlik Ortalama (Baz) | 6,049 ± 0,507 | 8,859 | 12,135 | 78,1 | — |
| Fourier Ridge Regresyon | 5,717 ± 0,516 | 8,366 | 10,770 | 77,9 | `<0,0001` |
| Lag-MLP Sinir Ağı | 5,713 ± 0,496 | 8,543 | 12,650 | 78,0 | `<0,0001` |
| Gradient Boosting (GBDT) | 5,620 ± 0,492 | **8,360** | 11,883 | **78,4** | `<0,0001` |
| **PyTorch LSTM (4-Saat Pencere)** | **5,538 ± 0,539** | 8,419 | 12,547 | 77,9 | **`<0,0001`** |

![Şekil 6: Boulder 6.000-Oturum ML Bekleme CV, Özellik Önemi ve Split-Conformal Bandı](../figures/fig6_waiting_ml_boulder_conformal.png)
*Şekil 6: 5-katlı zaman-sıralı CV MAE kıyaslaması, PyTorch LSTM permütasyon özellik önemi (Soket Kapasitesi +0,969 dk, Saat +0,364 dk) ve 24 saatlik Split-Conformal `[P10, P90]` belirsizlik bandı.*

### 4.5 Nöro-Sembolik Türkçe NLU, Karşı-Olgu XAI ve API Yük Testi (AS7)
105 çekişmeli Türkçe sorgu (yazım hataları, konuşma dili ve alan-dışı OOD istekler dahil, `results/v4_nlu_eval.md`):

| NLU Sistemi | Niyet Doğruluk (%) | Niyet Macro-F1 (%95 GA) | OOD Red F1 | Slot F1 | McNemar $p$ | Ort. Gecikme (ms) |
|---|---:|---|---:|---:|---:|---:|
| `Regex-Only` (Eski Baz) | 68,57 | 0,6484 `[0,578, 0,698]` | 0,0000 | 0,9512 | — | 0,142 |
| `Neural-Only (Char+Word MLP)` | 98,10 | 0,9781 `[0,943, 1,000]` | 0,9474 | 0,9512 | `<0,0001` | 2,604 |
| **`Neuro-Symbolic Hybrid (+81-İl)`** | **98,10** | **0,9781 `[0,943, 1,000]`** | **0,9474** | **0,9578** | **`<0,0001`** | **0,981** |

![Şekil 5: Mola Öneri Stratejileri ve Nöro-Sembolik NLU 3-Yönlü Ablasyonu](../figures/fig5_recommender_and_nlu_ablation.png)
*Şekil 5: (a) Bağlamsal hibrit mola öneri motorunun baz çizgilere üstünlüğü; (b) 105-sorguluk Türkçe NLU ablasyonunda OOD F1'in 0,00'dan 0,947'ye sıçraması.*

![Şekil 8: Karşı-Olgu XAI What-If Tornado Analizi](../figures/fig8_xai_whatif_tornado.png)
*Şekil 8: 4 Türkiye koridorunda 5 karşı-olgu müdahalesinin ortalama süre (dk) ve maliyet (TL) üzerindeki etkileri.*

**API Yük Testi (`results/v4_load_test.md`):** 8 uç noktanın tamamında **%100 başarı**: `GET /health` P50 `2,64 ms` (`872 RPS`), `GET /api/cities` P50 `0,28 ms` (`2.479 RPS`), `POST /api/analyze-review` P50 `0,35 ms` (`1.969 RPS`), `POST /api/assistant` P50 `0,80 ms` (`988 RPS`), `POST /api/plan-custom` P50 `245,5 ms` (`8 RPS`), `POST /api/plan` (tam Pareto+MC+XAI+POI) P50 `9,92 s`.

### 4.6 Birleşik İstatistiksel Anlamlılık Özeti
Tüm 6 deney kulvarının eşleştirilmiş hipotez testleri `results/v4_statistical_summary.md` tablosunda birleştirilmiştir: Fine-Tuned BERTurk ABSA (`McNemar p < 0,0001`), PyTorch LSTM & GBDT (`Wilcoxon p < 0,0001`), Nöro-Sembolik NLU (`McNemar p < 0,0001`) ve YOLOv8s-RDD (`r = +0,7585`, $p < 10^{-11}$) yüksek düzeyde istatistiksel anlamlılık göstermiş; 16-senaryoluk `comfort` Pareto kıyaslaması (`p = 0,3711`) ise şeffaf biçimde raporlanmıştır.

---

## 5. Etik, Veri Lisansları, Köken Denetimi ve Yazılım Kalitesi
- **Açık Lisans Uyumluluğu:** OpenStreetMap & Overpass POI (`ODbL 1.0`), City of Boulder EV oturumları (`CC0 1.0 Public Domain`), RDD2022 (`CC BY 4.0`), Salur & Aydın Smart Tourism ABSA (IEEE ASYU 2021 akademik derlem, TÜBİTAK 119E655). Hiçbir kişisel veri (PII) veya kapalı ticari veri seti kullanılmamıştır.
- **Kriptografik Veri Kökeni:** `yolenerji/provenance.py` depodaki **10/10 veri manifestinin SHA-256 özetini** doğrular (`integrity_ok = True`).
- **Sürekli Entegrasyon ve Otomatik Tutarlılık:** Depo **109 otomatik birim ve API entegrasyon testi** ile GitHub Actions üzerinde her PR'da doğrulanır; `scripts/check_thesis_consistency.py` tez raporundaki sayıların deney CSV'leri ve test sayısıyla **0 çelişkiyle** eşleştiğini otomatik denetler.

---

## 6. Sınırlılıklar ve Gelecek Çalışmalar
1. **Gerçek Zamanlı Türkiye CPO Akışı:** Şarj kuyruğu modelleri 6.000 gerçek City of Boulder oturumuyla doğrulanmıştır; gelecek çalışmada Türkiye'deki CPO'lardan (Trugo, ZES, Eşarj) OCPI protokolüyle canlı doluluk akışı entegre edilerek yerel mevsimsellik yakalanabilir.
2. **Türkiye Otoyol Dashcam Alan Uyarlaması:** YOLOv8s-RDD Japonya, Çekya ve Hindistan karelerinde `mAP@0.5 = 0,5080` elde etmiştir; Türkiye otoyollarından etiketli bir dashcam alt kümesiyle ince ayar ve TensorRT/ONNX araç içi uç çıkarım bir sonraki adımdır.
3. **81-İl Gerçek OSRM Geometri & Önbellekleme:** 4 ana koridor dışındaki dinamik 81-il rotaları için canlı OSRM geometri önbelleği ve `/api/plan` için paralel Pareto/XAI iş havuzuyla yanıt süresi `<1 s` altına çekilebilir.

---

## 7. Sonuç
YolEnerji v4, klasik EV şarj rotası bulma kapsamını aşarak **3B fizik tabanlı 4-amaçlı Pareto optimizasyonu**, **Fine-Tuned 3-Sınıf BERTurk ABSA (`%91,00`)**, **6.000 gerçek EV oturumunda PyTorch LSTM + Split-Conformal (`5,538 dk`)**, **gerçek RDD2022 YOLOv8s-RDD yol algılama (`mAP@0.5 = 0,5080`, `r = +0,7585`)**, **Nöro-Sembolik Türkçe NLU (`%98,10`, OOD `0,9474`)**, **Karşı-Olgu XAI** ve **SQLite kitle kaynaklı hasar döngüsünü** tek bir tekrarlanabilir, Dockerize ve 109 testle doğrulanmış Bilgisayar Mühendisliği platformunda birleştirmiştir.
