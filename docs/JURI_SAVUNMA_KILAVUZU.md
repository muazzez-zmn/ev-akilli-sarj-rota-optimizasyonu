# YolEnerji v4 — Jüri Savunma ve 5 Dakikalık Canlı Demo Kılavuzu

Bu kılavuz, Bilgisayar Mühendisliği bitirme jürisinde projenin **5 dakika içinde kesintisiz ve etkileyici biçimde** sunulması ile jüriden gelebilecek en zorlu 15 teknik sorunun kanıtlı yanıtlarını içerir.

---

## A. 5 Dakikalık Canlı Jüri Demo Senaryosu

### Hazırlık (Sunumdan 2 dk önce)
```bash
# Tek komutla Docker veya yerel Python ile başlatma:
docker compose up --build      # veya: python api.py
# Tarayıcıda iki sekme hazır tutun:
#   Sekme 1: http://127.0.0.1:5000       (Modüler Web Arayüzü)
#   Sekme 2: http://127.0.0.1:5000/docs  (Etkileşimli OpenAPI / Swagger UI)
```

### Dakika 0:00 – 1:00 | Mimari ve Özgünlük Çerçevesi
- `figures/fig1_system_architecture.png` şeklini ekrana yansıtın.
- **Vurgu cümlesi:** *"YolEnerji v4 yalnızca bir EV şarj rotası uygulaması değildir; Bilgisayarlı Görü (YOLOv8), Türkçe NLP (Fine-Tuned BERTurk ABSA), Derin Zaman Serisi (PyTorch LSTM + Split-Conformal) ve Nöro-Sembolik NLU katmanlarını birbirine kapalı-döngü fiziksel/algoritmik köprülerle bağlayan çok modlu bir karar destek platformudur."*

### Dakika 1:00 – 2:00 | Doğal Dil Asistanı + 81-İl Dinamik Rota & 9 Gerçek EV
- Web arayüzündeki **Türkçe Asistan** kutusuna yazın:  
  `"Yarın sabah Togg T10X V2 ile İstanbul'dan Samsun'a %65 şarjla ailemle konforlu gitmek istiyorum"`
- Nöro-Sembolik NLU'nun (`0,98 ms`) niyet, araç (`togg_t10x_v2`), 81-il koridoru (`İstanbul → Samsun`, 764 km), başlangıç SoC ve profili otomatik ayrıştırıp **gerçek Pareto rotası + harita + 3B enerji** çizdiğini gösterin.
- Alan-dışı (OOD) test cümlesi yazın: `"Bana mercimek çorbası tarifi ver"` → sistemin halüsinasyon üretmeden `out_of_domain` olarak reddettiğini gösterin (`OOD F1 = 0,9474`).

### Dakika 2:00 – 3:00 | Gerçek OSM POI + Fine-Tuned BERTurk ABSA + Mola Konforu
- Rota duraklarının altındaki **Şarj Molası Öneri Kartlarını** (4.876 gerçek OSM POI'den filtrelenmiş Wi-Fi/engelli erişimi/açıklık saati etiketleriyle) gösterin.
- **Canlı ABSA Laboratuvarında** zıtlık içeren Türkçe yorum test edin:  
  `"Kahvesi ve yemekleri şahane ama tuvaletler hiç temiz değildi, fiyatlar da biraz pahalı."`
- Yemek/kahvenin **Pozitif**, temizlik ve fiyatın **Negatif** ayrıştığını; 1.500 gerçek Smart Tourism yorumunda Fine-Tuned 3-Sınıf BERTurk'ün **%91,00 doğruluk / 0,9102 Macro-F1** (McNemar $p < 0,0001$) aldığını (`fig4_absa_comparison_and_ci.png`) vurgulayın.

### Dakika 3:00 – 4:00 | Gerçek RDD2022 YOLOv8s-RDD + Kitle Kaynaklı Harita Kapalı Döngüsü
- **Dashcam Yol Hasarı Panelinde** gerçek RDD2022 örneğini (`figures/fig3_yolo_real_detections.png`) ve `YOLOv8s-RDD` benchmarkını (`fig3b_yolo_benchmark_and_cm.png`: `mAP@0.5=0,5080`, `RDI r=+0,7585`) gösterin.
- Ardından `/docs` (Swagger) üzerinden `POST /api/hazards` ile bir sürücünün Bolu Geçidi'ne (km 190–240, `RDI=0,78`, `70 km/s`) yol hasarı bildirdiğini gösterin; hemen ardından ikinci bir sürücü `POST /api/plan` çağırdığında **SQLite kitle kaynaklı hasar katmanının** bu hasarı otomatik olarak enerji ve süre hesabına yansıttığını canlı kanıtlayın!

### Dakika 4:00 – 5:00 | PyTorch LSTM + Split-Conformal Belirsizlik, XAI What-If ve CI/Test Güvencesi
- `fig6_waiting_ml_boulder_conformal.png` (6.000 gerçek Boulder EV oturumu, LSTM `5,538 dk`, Split-Conformal `[P10, P90]`) ve `fig8_xai_whatif_tornado.png` (Karşı-Olgu XAI) grafiklerini gösterin.
- `GET /health` yanıtını ve GitHub Actions'daki **109/109 yeşil birim/API testini** + **10/10 SHA-256 veri manifestini** göstererek sunumu bitirin.

---

## B. Jüriden Gelebilecek En Zorlu 15 Teknik Soru ve Kanıtlı Yanıtlar

1. **Soru:** *"Önceki çalışmalarla %67 benzerlik çıkmıştı; bu projeyi klasik EV rota tezlerinden ayıran temel fark nedir?"*  
   **Yanıt:** Klasik çalışmalar sabit tüketimli grafik aramasıyla sınırlıdır. YolEnerji v4, (1) gerçek RDD2022 YOLOv8s-RDD algılamasını fiziksel yuvarlanma direncine (`crr`) ve SQLite kitle hasar haritasına, (2) 1.500 gerçek Türkçe turizm yorumuyla ince ayarlı BERTurk 3-sınıf ABSA'yı (`%91,00`) 4-amaçlı Pareto aramasına, (3) 6.000 gerçek Boulder oturumunda eğitilmiş PyTorch LSTM + Split-Conformal aralığını Monte Carlo dayanıklılığına, (4) Nöro-Sembolik Türkçe NLU'yu (`%98,10`, OOD `0,9474`) doğrudan optimizasyon aracına bağlar.

2. **Soru:** *"BERTurk Zero-Shot neden %42,00'de kaldı da Fine-Tuned %91,00'e çıktı? Veri sızıntısı (data leakage) var mı?"*  
   **Yanıt:** Hugging Face'deki `Sengil/ABSA-Turkish-bert-based-small` modeli yalnızca 2 sınıflı (Pozitif/Negatif) eğitilmiş olduğu için Smart Tourism derlemindeki 3. sınıf olan **Nötr** örneklerde `F1-Nötr = 0,00` aldı. Fold-0 ayrımında (`1.200` eğitim / `300` tamamen görülmemiş test, benzersiz metinlerle katı ayrım) yalnızca üst 2 Transformer katmanı 3 epoch ince ayarlandığında `F1-Nötr = 0,8835`, genel doğruluk `%91,00` (`Macro-F1 = 0,9102`, `%95 GA [0,877, 0,939]`, McNemar $p < 0,0001$) elde edildi. Veri sızıntısı sıfırdır.

3. **Soru:** *"YOLOv8 deneyinde neden 3 farklı model denediniz ve `dronefreak` modelleri neden `oracl4` modelinin gerisinde kaldı?"*  
   **Yanıt:** 60 gerçek RDD2022 doğrulama karesinde (20 Japonya + 20 Çekya + 20 Hindistan, 123 GT kutu) `dronefreak/rdd2022-yolov8s/m` ağırlıklarının yaya geçidi ve şerit çizgilerini yanlış etiketlediği ve `D40` çukur sınıfında `AP=0,01` kaldığı gözlendi (`mAP@0.5 ≈ 0,25`). `oracl4/RoadDamageDetection` (`YOLOv8s-RDD`) ise `AP_D20 = 0,7629`, `AP_D40 = 0,5626`, toplam `mAP@0.5 = 0,5080`, `F1 = 0,6154` ve fizik köprüsü için kritik olan **RDI Pearson $r = +0,7585$** başarısına 155,7 ms/kare (CPU 6,4 FPS) hızla ulaştı.

4. **Soru:** *"Yol hasarı artınca neden direkt sürüş enerjisi azalmış görünüyor (`v4_vision_energy.csv`)? Bu fizikle çelişmiyor mu?"*  
   **Yanıt:** Hayır, bu tam olarak iki fiziksel terimin rekabetidir (**Fiziksel Rekabet Etkisi**): Bozuk yol yuvarlanma direncini `crr × (1 + 0,22·RDI)` kadar artırırken, aynı kesimdeki 70–80 km/s hız levhası aerodinamik sürüklemeyi ($F_{\text{aero}} \propto v^2$) karesel olarak düşürür. Sabit hızda gidildiğinde bozuk yol tüketimi kesinlikle artırır (bu `test_road_damage_increases_crr_energy_and_drive_time` testinde ayrıca doğrulanmıştır); hız sınırı eşlik ettiğinde ise enerji %8,25 düşerken yolculuk süresi **+44,7 dk** uzar.

5. **Soru:** *"3B eğim modeli klasik net $\Delta h$ modelinden neden farklı sonuç veriyor?"*  
   **Yanıt:** İki şehir aynı rakımda olsa bile ($\Delta h = 0$) aradaki dağ geçitlerinde tırmanışta harcanan potansiyel enerjinin yalnızca $\eta_{\text{regen}} \approx \%60$'ı inişte geri kazanılır. `energy.py` içinde kümülatif tırmanış (`ascent_m`) ve iniş (`descent_m`) ayrı ayrı işlendiğinde, örneğin `bursa-ankara` koridorunda klasik net-$\Delta h$ modelinin kaçırdığı **+3,18 kWh (+%3,32)** gizli enerji yakalanır.

6. **Soru:** *"Bekleme süresi modelinizde neden sentetik veri yerine City of Boulder kullandınız ve neden $R^2$ düşük görünüyor?"*  
   **Yanıt:** Sentetik veriler yapay biçimde $R^2 > 0,90$ verir ancak gerçek dünya gürültüsünü yansıtmaz. 6.000 gerçek kamu (CC0) City of Boulder şarj oturumunda sürücü gelişleri doğası gereği stokastik Poisson gürültüsü taşır; bu yüzden gerçek veride nokta $R^2 \approx 0,13$ civarındadır. Önemli olan hem 5-katlı zaman-sıralı CV'de **PyTorch LSTM'in MAE'yi istatistiksel anlamlı biçimde (`6,049 → 5,538 dk`, Wilcoxon $p < 0,0001$) düşürmesi** hem de stokastik kuyruğu **Split-Conformal `[P10, P90]`** bandıyla (`%78,4` ampirik kapsama) belirsizlik olarak modelleyebilmesidir.

7. **Soru:** *"Neden `comfort` modu 16 senaryonun 14'ünde dengeli rotayla aynı sonucu verdi ($p = 0,3711$)?"*  
   **Yanıt:** Türkiye ana otoyollarındaki yüksek güçlü DC istasyonları (Oksijen/Bolu Highway vb.) zaten yüksek OSM/ABSA mola puanına sahip olduğu için dengeli rotalar çoğunlukla konforlu durakları seçmektedir. Ancak `ankara-antalya` gibi alternatif istasyonların bulunduğu koridorda `comfort` modu 4 senaryonun 2'sinde rotayı değiştirerek yalnızca `+0,64 dk` ve `+4,36 TL` karşılığında **`+2,90` puan mola kalitesi** kazandırmıştır. Bilimsel dürüstlük gereği genel $p = 0,3711$ değeri gizlenmeden raporlanmıştır.

8. **Soru:** *"NLU asistanınız bir LLM çağırıyor mu? Neden kendi Nöro-Sembolik modelinizi geliştirdiniz?"*  
   **Yanıt:** Dış ücretli LLM API'sine bağımlılık hem gecikmeyi (>1.500 ms) hem maliyeti hem de halüsinasyon riskini artırır. Geliştirdiğimiz 2 katmanlı Char(3–4)+Word TF-IDF MLP + 81-İl bulanık yazım düzeltme ve kural koruyucu (guardrail) sistemi yerel CPU'da **0,981 ms/sorgu** hızla çalışır, 105 çekişmeli sorguda **%98,10 doğruluk** ve **0,9474 OOD reddi** sağlar; ayrıca harici LLM ajanları için OpenAI uyumlu `tool_schema()` JSON sözleşmesi sunar.

9. **Soru:** *"81 il dinamik yönlendirmede yol ağı nasıl üretiliyor? Gerçek yol ağı mı?"*  
   **Yanıt:** 4 ana tez koridorunda (İstanbul–Ankara, İstanbul–İzmir, Bursa–Ankara, Ankara–Antalya) tam OSRM yol ağı + Copernicus DEM GLO-90 yükseklik + gerçek OpenChargeMap istasyonları kullanılır. Bu 4 koridor dışındaki herhangi iki Türkiye ili için (`POST /api/plan-custom`) 81 ilin gerçek koordinat/rakım tablosundan Türkiye otoyol dolambaçlılık katsayısı (`1,22×`) ile dinamik istasyon ağı örülür ve depodaki gerçek Türkiye şarj istasyonları koridora haritalanır (`8/8` görünmemiş rota uygulanabilir).

10. **Soru:** *"SQLite veritabanı kitle kaynaklı hasarları eşzamanlı isteklerde güvenli yönetebilir mi?"*  
    **Yanıt:** `yolenerji/db.py` her işlemde `@contextmanager` ile 10 saniye zaman aşımı (`timeout=10.0`) kullanarak atomik commit/rollback yapar ve bağlantıyı `finally` bloğunda kapatır. API yük testinde (`results/v4_load_test.md`) tüm 8 uç noktada 4 eşzamanlı iş parçacığı altında **%100 başarı** elde edilmiştir. Yüksek ölçekli üretimde aynı repository arayüzü PostgreSQL/PostGIS'e tek dosya değişikliğiyle taşınabilir.

11. **Soru:** *"Neden `requirements.txt` içinde PyTorch, Transformers veya Ultralytics yok?"*  
    **Yanıt:** Yazılım mühendisliği açısından hafif çekirdek ile ağır ML çıkarım katmanı ayrılmıştır (`requirements.txt` yalnız `numpy` + `pandas`, `requirements-app.txt` web API, `requirements-ai.txt` PyTorch/Transformers/Ultralytics). Böylece GitHub Actions CI her PR'da **109 testi ~30 saniyede** çalıştırırken, ağır modeller kurulu olduğunda `backend="auto"` ile sıfır kod değişikliğiyle devreye girer.

12. **Soru:** *"Veri kaynaklarının telif/lisans uygunluğu ve tekrarlanabilirliği nasıl garanti ediliyor?"*  
    **Yanıt:** Tüm veri setleri açık lisanslıdır: OpenStreetMap & Overpass POI (`ODbL 1.0`), City of Boulder EV (`CC0 1.0`), RDD2022 (`CC BY 4.0`), Smart Tourism ABSA (Salur & Aydın, IEEE ASYU 2021 akademik derlem). `yolenerji/provenance.py` depodaki **10/10 veri manifestinin SHA-256 özetlerini** otomatik doğrular.

13. **Soru:** *"Raporunuzdaki sayıların kod ve deney çıktılarıyla birebir tutarlı olduğundan nasıl emin oluyorsunuz?"*  
    **Yanıt:** `scripts/check_thesis_consistency.py` betiği `results/v4_*.csv` dosyalarındaki gerçek sayıları, `tests/` içindeki birim test sayısını (`109`), 9 adet 300 DPI tez şeklini ve 10/10 SHA-256 veri manifestini okuyarak `docs/TEZ_RAPORU_TASLAK.md` ve `README.md` ile otomatik karşılaştırır; bu kontrol CI birim testlerinin (`tests/test_v4_stats_and_figures.py`) bir parçasıdır.

14. **Soru:** *"API yük testinde `/api/plan` neden 9,9 saniye sürüyor? Gerçek zamanda hızlandırılabilir mi?"*  
    **Yanıt:** `/api/plan` tek çağrıda 4-amaçlı Pareto araması + 200 tekrarlı Monte Carlo gürbüzlük + 5 senaryolu Karşı-Olgu XAI + 4.876 POI'lik durak önerisi çalıştırır; dolayısıyla bu bir "tam analiz" uç noktasıdır. Dinamik rota `/api/plan-custom` `245 ms`, NLU `/api/assistant` `0,80 ms`, ABSA `/api/analyze-review` `0,35 ms` sürede yanıt verir. İleride Pareto ve XAI kolları ön-hesaplama / Redis önbelleği veya paralel süreç havuzuyla `<1 s` altına çekilebilir.

15. **Soru:** *"Gelecekte bu projeyi bir TÜBİTAK 2209-A / IEEE makalesine dönüştürmek isteseniz hangi 2 adımı eklersiniz?"*  
    **Yanıt:** (1) City of Boulder yerine Türkiye'deki gerçek CPO'lardan (Trugo/ZES/Eşarj) OCPI protokolüyle canlı istasyon meşguliyet akışı toplamak, (2) RDD2022 + TTVS üzerinde Türkiye otoyollarından toplanan yerli dashcam görüntüleriyle alan uyarlaması (domain adaptation) yapıp araç içi TensorRT/ONNX uç (edge) çıkarımına geçmek.
