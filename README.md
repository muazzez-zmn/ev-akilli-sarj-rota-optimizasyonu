# YolEnerji v2: Elektrikli Araçlar için Akıllı Şarj İstasyonu Rota Optimizasyonu

Bitirme çalışması. Araç profili ve yolculuk tercihine göre şarj duraklı, uygulanabilir rotalar üretir. Yol süresini, beklemeyi ve şarj ücretini ayrı ayrı gösterir. Öneriyi sabit stratejilerle karşılaştırır. Ana SKA: 13; ilişkili SKA: 7, 9, 11.

İş planı ve ilerleme: **issue #15 (Yol haritası)**.

## Durum

| Bileşen | Durum | Issue |
|---|---|---|
| Araç profili, SoC'ye bağlı şarj eğrisi, konektör uyumu | ✅ yazıldı, test edildi | #7 |
| SoC durum grafiğinde çok duraklı Pareto araması (süre–ücret) | ✅ yazıldı; küçük grafiklerde kaba kuvvetle birebir doğrulandı | #8 |
| Baz çizgiler (a–d) ve ortak değerlendirme simülatörü | ✅ sentetik ağlarla çalışıyor | #10 |
| Open Charge Map dönüştürücü + kalite raporu | ✅ çevrimdışı test edildi; çekim GitHub Actions'ta (Secret gerekli) | #2, #6 |
| OSRM koridor ağı | ✅ betik hazır; çekim GitHub Actions'ta | #3 |
| Operatör tarifeleri | ⏳ yalnız DOĞRULANMAMIŞ yer tutucu fiyatlar | #4 |
| ACN-Data ve doluluk modeli | ⏳ şimdilik açıkça SENTETİK saatlik bekleme profili | #5, #9 |
| Arayüz | ⏳ | #12 |

**Sentetik ağlarla üretilen sayılar yalnız yöntem doğrulamasıdır, bulgu olarak raporlanmaz.**

## Yapı

```
yolenerji/
  vehicle.py     araç profili, SoC'ye bağlı şarj gücü ve süresi
  network.py     istasyon/ağ yapısı; test için sentetik koridor
  search.py      çok duraklı, çok ölçütlü etiket araması (Pareto)
  evaluate.py    ortak simülatör ve baz çizgiler (a) en kısa+açgözlü, (b) en ucuz
  waiting.py     bekleme modeli arayüzü (sabit / saatlik)
  stations.py    OCM → ortak şema, kalite denetimi
  scenarios.py   senaryolar, tarife tablosu, gerçek ağın yüklenmesi
scripts/
  fetch_ocm.py       Open Charge Map çekimi (OCM_API_KEY)
  build_network.py   OSRM rota + koridor istasyonları + mesafe/süre tablosu
run_experiments.py   senaryo ızgarası × 4 strateji → results/
tests/               birim testleri
```

## Çalıştırma

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python run_experiments.py --synthetic      # yöntem doğrulaması
```

Gerçek veri için GitHub'da **Settings → Secrets and variables → Actions** altına `OCM_API_KEY` eklenir. Ardından **Actions → Veri çekimi → Run workflow** çalıştırılır. Sonra **Actions → Deneyler** çalıştırılır.

## Önemli varsayımlar

- Tüketim sabittir (kWh/100 km). Araç profilleri jeneriktir, belirli bir modeli temsil etmez.
- Şarj gücü, istasyon gücü ile aracın SoC'ye bağlı eğrisinin küçüğüdür. Durak başına 3 dk bağlanma süresi eklenir.
- Bir durakta şarj hedefi, sonraki kenar için gereken asgari düzey ya da onun üstündeki 10'luk adımlardır. Her durakta %80 zorunluluğu yoktur.
- Arama, hedefe yaklaşmayan geçişleri eler (`progress_only`) ve 1 dk / 5 TL altındaki farkları ayrı seçenek saymaz (ε-baskınlık). İkisi de `Params` ile kapatılabilir; kapalıyken arama kaba kuvvetle aynı sonucu verir (test).
- Kalan enerjiye göre düzeltilmiş ücret: varışta tabanın üstünde kalan enerji, medyan DC fiyatıyla ücretten düşülür. Böylece fazla şarj eden stratejiler yapay olarak pahalı görünmez (#1).

## Atıf

Yol verisi © OpenStreetMap katkıcıları (ODbL), OSRM. İstasyon verisi Open Charge Map; kullanım koşulları kullanım öncesi doğrulanacaktır (#2).
