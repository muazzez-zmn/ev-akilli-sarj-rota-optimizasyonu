# YolEnerji / Yörünge v5 — Jüri Savunma Demo Senaryosu & Sık Sorulan Sorular

## 1. 8 Dakikalık Canlı Jüri Demo Akışı (`http://127.0.0.1:5000`)

1. **Dakika 0–1 (Genel Bakış & 81 İl Dinamik Rota):**
   - Ana sayfada `İstanbul → Ankara` (veya `Edirne → Van`) rotasını göster; 6 KPI kartını, Pareto grafiğini (`Dengeli`, `En Ucuz`, `En Yeşil`, `Mola (ABSA)`) ve Leaflet haritasındaki şarj duraklarını vurgula.
2. **Dakika 1–2 (Türkçe Nöro-Sembolik NLU & OOD Güvenliği):**
   - Üst asistan çubuğunda *"Togg T10X V2 ile İstanbul'dan Samsun'a %70 şarjla ailece konforlu gidelim"* sorgusunu çalıştır.
   - Ardından *"Bana mercimek çorbası tarifi ver"* OOD testine tıklayarak sistemin uydurma rota üretmeden güvenli reddettiğini göster.
3. **Dakika 2–4 (Canlı Gerçek RDD2022 Dashcam Videosu + ONNX YOLOv8s-RDD + HUD):**
   - **📷 YOLO & Hasarlar** sekmesine geç; varsayılan **`🎥 Gerçek RDD2022 Dashcam Videosu (ONNX YOLOv8s · Canlı DL)`** seçiliyken **▶ Canlı İzlemeyi Başlat** ve **🖥 Tam Ekran Sürüş HUD** butonuna bas.
   - Ekranda şunları işaret et:
     - Arka uç: **`onnx:yolov8s_rdd.onnx`** (`oracl4/RoadDamageDetection`, 18.9 FPS CPU)
     - Yeşil yamuk şerit ROI filtresi ve `N-of-M (3/5)` çoklu kare takip kutuları (`#10 D40 · ~5m (3/3)`)
     - Kırmızı kritik sürücü uyarı bandı + Türkçe sesli uyarı (TTS)
     - `OTO. BİLDİRİM` sayacının artması (30 m GPS kümelemeli SQLite kitle haritası)
4. **Dakika 4–6 (Türkçe BERTurk ABSA & Mola Önerileri):**
   - **💬 ABSA & Yorumlar** sekmesinde karmaşık zıtlıklı yorumu analiz et (`BERTurk ABSA` etiketi, 5 boyutlu puanlama, geçmeyen boyutların `(yok)` olarak ayrılması).
5. **Dakika 6–7 (XAI What-If, Conformal ML & Veri Bütünlüğü):**
   - **📊 XAI & Geçmiş** sekmesinde 5 karşı-olgu senaryosunu, 24 saatlik `[P10, P90]` Split-Conformal bekleme grafiğini ve `10/10 SHA-256 OK` köken denetimini göster.
6. **Dakika 7–8 (Mühendislik Kalitesi & Kapanış):**
   - `/docs` Swagger UI (19 uç nokta), PWA (`manifest.json`), `123/123` yeşil GitHub Actions CI ve `check_thesis_consistency.py` (`0 tutarsızlık`).

---

## 2. Jürinin Sorabileceği Zor Sorular & Kısa, Dürüst Yanıtlar

- **Soru 1: "Canlıda gerçekten derin öğrenme mi çalışıyor yoksa sahte/kural tabanlı mı?"**
  - *Yanıt:* Canlı uygulamada 4 ayrı gerçek ML/DL modeli çalışıyor: Yol hasarında **ONNX `YOLOv8s-RDD`** (11.1M parametre), Türkçe yorum analizinde Fine-Tuned **`BERTurk`**, bekleme kestiriminde 6.000 gerçek Boulder oturumunda eğitilen **Lag-MLP / GBDT + Split-Conformal**, NLU'da ise **Char+Word MLP**. Yalnızca mola sıralaması (`recommender.py`) şeffaf biçimde ağırlıklı çok-kriterli karar modeli (MCDM) olarak tasarlandı.
- **Soru 2: "Bekleme verisi ABD Boulder'dan geliyor, Türkiye'de geçerli mi?"**
  - *Yanıt:* Haklısınız, bu tezde açıkça raporlanan bir alan kayması (domain shift) kısıtıdır. Türkiye operatörlerinden açık oturum verisi bulunmadığı için Boulder açık verisiyle zaman-serisi metodolojisi ve Split-Conformal belirsizlik çerçevesi kanıtlandı; canlı operatör entegrasyonu için standart **OCPI 2.2.1** (`/api/stations/live-status`) adaptörü sisteme hazır eklendi.
- **Soru 3: "Canlı kamerada tek karelik yanlış tespitler sürücüyü rahatsız etmez mi?"**
  - *Yanıt:* Bunu önlemek için yamuk şerit ROI filtresi (yan şerit/kaldırım eleme) ve **N-of-M (3/5) çoklu kare takipçisi** ekledik. 200 karelik gürültü ablasyonunda yanlış alarmlar **83'ten 1'e (%98,8 azalma)** düştü (`fig10_realtime_latency_vs_map.png`).
