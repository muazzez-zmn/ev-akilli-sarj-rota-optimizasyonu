# YolEnerji v2: Elektrikli Araçlar için Akıllı Şarj İstasyonu Rota Optimizasyonu

Bitirme çalışması. Araç profili ve yolculuk tercihine göre şarj duraklı, uygulanabilir rotalar üretir. Yol süresini, beklemeyi ve şarj ücretini ayrı ayrı gösterir. Öneriyi sabit stratejilerle karşılaştırır. Ana SKA: 13; ilişkili SKA: 7, 9, 11.

İş planı ve ilerleme: **issue #15 (Yol haritası)**.

## Durum

| Bileşen | Durum | Issue |
|---|---|---|
| Araç profili, SoC'ye bağlı şarj eğrisi, konektör uyumu | ✅ yazıldı, test edildi | #7 |
| SoC durum grafiğinde çok duraklı Pareto araması (süre–ücret) | ✅ yazıldı; küçük grafiklerde kaba kuvvetle birebir doğrulandı | #8 |
| Baz çizgiler (a–d) ve ortak değerlendirme simülatörü | ✅ sentetik ağlarla çalışıyor | #10 |
| Open Charge Map dönüştürücü + kalite raporu | ✅ çevrimdışı test edildi; çekim GitHub Actions'ta | #2, #6 |
| OSRM koridor ağı | ✅ betik hazır; çekim GitHub Actions'ta | #3 |
| Operatör tarifeleri | ⚠️ ikincil kaynaklardan derlenmiş, operatörce doğrulanmamış | #4 |
| Bekleme modeli | ⚠️ SENTETİK saatlik profil | #5, #9 |
| Web arayüzü | ✅ duyarlı harita ve rota planlama | #12 |

**Sentetik ağlarla üretilen sayılar yalnız yöntem doğrulamasıdır, bulgu olarak raporlanmaz.** Gerçek senaryolarda da istasyon, fiyat ve bekleme verilerinin kaynak ve güncellik uyarıları sonuç ekranında gösterilir. Bu araç canlı navigasyon veya fiyat garantisi değildir.

## Yapı

```
api.py              Flask API ve web uygulaması sunucusu
web/index.html      duyarlı, etkileşimli rota planlama arayüzü
yolenerji/
  vehicle.py        araç profili ve SoC'ye bağlı şarj modeli
  network.py        istasyon/ağ yapısı; test için sentetik koridor
  search.py         çok duraklı, çok ölçütlü etiket araması (Pareto)
  evaluate.py       ortak simülatör ve baz çizgiler
  waiting.py        sabit / sentetik saatlik bekleme profili
  stations.py       OCM ve OSM ortak şema, kalite denetimi
  scenarios.py      senaryolar, tarifeler ve gerçek ağın yüklenmesi
scripts/
  fetch_ocm.py      Open Charge Map çekimi (OCM_API_KEY)
  fetch_osm.py      OpenStreetMap Overpass çekimi
  build_network.py  OSRM rota ve koridor istasyonları
run_experiments.py  senaryo ızgarası × stratejiler → results/
tests/              birim testleri
```

## Kurulum ve çalıştırma

Python 3.10 veya üstünü kurduktan sonra:

```bash
pip install -r requirements.txt
pip install -r requirements-app.txt
python api.py
```

Ardından tarayıcıda **http://127.0.0.1:5000** adresini aç. Harita altlığı ve yazı tipleri internet bağlantısı gerektirir. Sunucuyu durdurmak için terminalde `Ctrl+C`.

Yöntem testleri ve sentetik deney:

```bash
python -m unittest discover -s tests
python run_experiments.py --synthetic
```

## Veri kaynakları ve sınırlar

- İstasyon ve rota görüntüsü, depodaki tarihli OSM/OCM anlık görüntüsünden ve OSRM yol ağından üretilir. Bu nedenle ekran canlı istasyon durumu göstermez.
- EPDK, lisanslı şarj istasyonları için makinece okunabilir web servisleri ve aylık piyasa istatistikleri yayımlar. İstasyon envanterinin kapsamı OSM/OCM ile karşılaştırılmalı; fiyatlar operatörün resmî tarifesiyle doğrulanmalıdır.
- Tarife tablosundaki fiyatlar anlık API fiyatı değildir. Bazı operatör ve istasyonlarda konuma, güce veya üyelik koşuluna göre değişebilir; eşleşmeyen operatörler varsayılan tahmin alır.
- Bekleme süreleri sentetik saatlik profilden gelir; gerçek Türkiye istasyonlarının canlı kuyruk ölçümü değildir.
- Tüketim sabittir (kWh/100 km). Araç profilleri jeneriktir, belirli bir üretici modelini temsil etmez.
- Şarj gücü araç eğrisi ve istasyon gücünün küçüğüdür. Durak başına 3 dakika bağlantı süresi eklenir.
- Rota ve ücret çıktıları planlama simülasyonudur. Yola çıkmadan istasyonun erişimini, çalışırlığını ve güncel fiyatını operatör uygulamasından doğrula.

## Veri güncelleme

Open Charge Map çekimi için `OCM_API_KEY` ortam değişkeni gerekir. OSM verisi `python scripts/fetch_osm.py` ile çekilebilir. Ardından `scripts/build_network.py` ile senaryo ağları yeniden oluşturulur. Her veri anlık görüntüsü tarih, kaynak, kalite sayımları ve dosya özetiyle saklanır.

## Atıf

Yol verisi © OpenStreetMap katkıcıları (ODbL), OSRM. İstasyon kaynağı her kayıtta gösterilir. Open Charge Map verisinin kullanım ve atıf koşulları dağıtım öncesinde doğrulanmalıdır.
