# Danışman Bilgilendirme ve Özgünlük Özeti (1 Sayfa)

**Proje:** YolEnerji v4 — Elektrikli Araç Yolculukları İçin Çok Modlu, Kapalı-Döngü Akıllı Seyahat ve Karar Destek Platformu  
**Depo:** `https://github.com/muazzez-zmn/ev-akilli-sarj-rota-optimizasyonu`

---

## 1. Önceki %67 Konu Benzerliği Uyarısı Nasıl Tamamen Ortadan Kaldırıldı?

İlk değerlendirmede projenin yalnızca "EV şarj istasyonu bulma ve rota optimizasyonu" kapsamıyla önceki bitirme çalışmalarıyla %67 benzerlik gösterdiği belirtilmiştir. Bu kapsamı kökten genişletmek ve projeyi klasik bir rota uygulamasından özgün, çok disiplinli bir **Bilgisayar Mühendisliği** sistemine dönüştürmek için **dört bağımsız yapay zekâ ve yazılım mühendisliği katmanı** yüzeysel eklentiler olarak değil, birbirini fiziksel ve algoritmik olarak besleyen **kapalı-döngü (closed-loop) köprülerle** birleştirilmiştir:

1. **Bilgisayarlı Görü (YOLOv8s-RDD) → Fiziksel Enerji & Kitle Kaynaklı Harita Köprüsü:**  
   Ön kamera (dashcam) görüntülerinden gerçek **RDD2022** veri seti üzerinde doğrulanmış **YOLOv8s-RDD** (`mAP@0.5 = 0,5080`, `F1 = 0,6154`, `RDI Pearson r = +0,7585`) ile yol hasarları (`D00`, `D10`, `D20`, `D40`) ve hız levhaları algılanır. Tespit edilen hasarlar yalnızca görsel bir uyarı olarak bırakılmaz; **GPS/km-segment bazında** doğrudan `energy.py` içindeki yuvarlanma direncine ($c_{rr,\text{eff}}$) ve etkin seyir hızına ($v_{\text{eff}}$) etki eder ve **SQLite kitle kaynaklı hasar haritasına** kaydedilerek sonraki sürücülerin rotalarını otomatik günceller.
2. **Türkçe Doğal Dil İşleme (Fine-Tuned BERTurk ABSA) + Bağlamsal Mola Öneri → 4-Amaçlı Pareto Köprüsü:**  
   4 Türkiye koridorunda Overpass API'den çekilmiş **4.876 gerçek OpenStreetMap POI** (kafe, restoran, AVM, turistik nokta) ve **Salur & Aydın (IEEE ASYU 2021, TÜBİTAK 119E655)** derleminden **1.500 gerçek Türkçe turizm yorumu** üzerinde **Fine-Tuned 3-Sınıf BERTurk ABSA** (`%91,00` doğruluk, `Macro-F1 = 0,9102`, McNemar $p < 0,0001$) çalıştırılır. Üretilen *Mola Kalitesi Skoru*, 4. amaç olarak Pareto aramasına (`comfort` modu) geri beslenir (`ankara-antalya`: +2,90 mola puanı için yalnızca +0,64 dk).
3. **Derin Zaman Serisi (PyTorch LSTM) + Split-Conformal Belirsizlik → Monte Carlo Gürbüzlük Köprüsü:**  
   Sentetik bekleme varsayımları yerine **City of Boulder (CC0) 6.000 gerçek EV şarj oturumu** üzerinde 5-katlı zaman serisi çapraz doğrulama (Rolling-Origin CV) yapılmıştır. **PyTorch LSTM** en düşük MAE'yi (`5,538 dk`, Wilcoxon $p < 0,0001$) elde etmiş; **Split-Conformal `[P10, P90]`** kalibrasyonu (`%78,4` ampirik kapsama) doğrudan Monte Carlo rota güvenilirlik simülasyonuna bağlanmıştır.
4. **Nöro-Sembolik Türkçe NLU Asistanı + 81-İl 3B Dinamik Yönlendirme + Kalıcı Ürün Mimarisi:**  
   105 çekişmeli sorguluk 3-yönlü ablasyonda **%98,10 niyet doğruluğu** ve **0,9474 OOD (alan-dışı) red F1** (McNemar $p < 0,0001$) sağlayan Char+Word MLP + 81-İl NLU katmanı, 9 gerçek Türkiye EV modeli (Togg T10X V1/V2, Tesla Model Y, BYD Atto 3 vb.), 3B segment kümülatif tırmanış/iniş fiziği (`Bursa–Ankara +%3,32` gizli enerji), **Karşı-Olgu XAI (What-If)**, **SQLite kalıcılık**, **OpenAPI/Swagger (`/docs`)** ve **Docker** kurulumu ile eksiksiz bir yazılım ürünü haline getirilmiştir.

---

## 2. Doğrulanabilir Bilimsel Kanıt Özeti

| Boyut | Klasik EV Rota Tezi | **YolEnerji v4 (Bu Çalışma)** |
|---|---|---|
| Veri Kaynakları | Sabit sentetik tablo | **4.876 OSM POI**, **6.000 Boulder EV (CC0)**, **1.500 ASYU ABSA**, **60 RDD2022 val** (10/10 SHA-256 manifest) |
| Görsel Algılama | Yok | **YOLOv8s-RDD** (`mAP@0.5=0,508`, `r=+0,759`) + fizik/kitle-haritası geri beslemesi |
| Türkçe NLP & Öneri | Yok | **Fine-Tuned BERTurk 3-Sınıf (`%91,00`)** + Hibrit Öneri (`NDCG@3=0,965`) + Pareto `comfort` |
| Kuyruk Belirsizliği | Sabit 5 dk | **PyTorch LSTM (`5,538 dk`)** + **Split-Conformal `[P10, P90]`** → Monte Carlo |
| Türkçe Asistan & XAI | Yok | **Nöro-Sembolik NLU (`%98,10`, OOD `0,947`)** + 5-senaryo Karşı-Olgu XAI |
| Kapsam & Fizik | 1–4 sabit koridor, net $\Delta h$ | **81-İl Dinamik Türkiye Ağı (8/8 rota)** + 9 TR EV + **3B Segment Tırmanış/Rejenerasyon** |
| Yazılım & Doğrulama | Tek betik, grafik yok | **109 otomatik test (CI yeşil)**, **9 adet 300 DPI tez şekli**, SQLite, `/docs` Swagger, Docker, yük testi (%100) |
