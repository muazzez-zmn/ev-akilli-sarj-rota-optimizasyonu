# YolEnerji v3: Türkiye Karayollarında Elektrikli Araçlar için Karbon ve Batarya Yıpranmasını Dikkate Alan, Belirsizliğe Dayanıklı Çok Ölçütlü Şarj Rotası Planlama

Bitirme çalışması. Bir elektrikli araç yolculuğu için hangi istasyonlarda, ne kadar şarj edileceğini planlar. Yalnız süre ve ücrete değil, dört ek etkene de bakar:

1. **Fiziksel enerji modeli:** tüketim sabit değildir. Yolun hızı (aerodinamik direnç), yükseklik farkı (tırmanış ve rejeneratif fren) ve dış sıcaklık (batarya verimi, ısıtma/klima) kenar kenar hesaplanır.
2. **Şebeke karbonu:** şarj edilen elektriğin yaşam döngüsü CO2 salımı; EPİAŞ saatlik üretim karışımı ve IPCC AR5 faktörleriyle ay × saat çözünürlüğünde.
3. **Batarya yıpranması:** her şarjın paket kapasitesinden yediği payın TL karşılığı; yüksek C-oranlı (hızlı) şarj daha pahalıdır.
4. **Belirsizliğe dayanıklılık:** istasyon arızası ve rastgele bekleme altında Monte Carlo varış olasılığı; her durakta yedek istasyona ulaşabilmeyi şart koşan dayanıklı plan.

Arama; süre, maliyet (ücret + yıpranma) ve CO2 üzerinde üç ölçütlü Pareto cephesi üretir. Ana SKA: 13 (iklim eylemi); ilişkili: 7, 9, 11.

## Araştırma soruları

- **AS1:** Sabit tüketimle yapılan planlar (önceki sürüm v2), hız, eğim ve sıcaklığı içeren bir tüketim modeli altında güvenli midir?
- **AS2:** Batarya yıpranması ve şebeke karbonu maliyete katıldığında rota ve şarj kararları nasıl değişir?
- **AS3:** Yedek istasyon kısıtı, istasyon arızası altında varış olasılığını ne kadar artırır ve bunun süre/maliyet bedeli nedir?

## Ana bulgular (gerçek ağlar)

4 koridor (İstanbul–Ankara, İstanbul–İzmir, Bursa–Ankara, Ankara–Antalya; OSM istasyonları 08.12.2026, OSRM yol ağı, Copernicus yükseklik, ERA5 2025 aylık sıcaklık) × 3 araç × başlangıç SoC {%50, %80} × kalkış {08, 13, 18} × {Ocak, Temmuz} = **144 senaryo**. Tüm planlar aynı "gerçek dünya" modeliyle değerlendirilir. Tablolar: [`results/v3_summary.md`](results/v3_summary.md), [`results/v3_sensitivity_vref.md`](results/v3_sensitivity_vref.md).

| Strateji | Plan / güvenli | Süre (dk) | Ücret (TL) | Yıpranma (TL) | CO2 (kg) | Varış olasılığı p=0,15 / 0,25 |
|---|---|---|---|---|---|---|
| (a) En kısa rota + açgözlü şarj | 144 / 144 | 720 | 1093 | 313 | 40,7* | %97 / %93 |
| (b) En ucuz istasyon | 144 / 144 | 806 | 1007 | 295 | 40,0* | %97 / %94 |
| (c) v2: sabit tüketim | 144 / **10** | — | — | — | — | — |
| (d) v3 dengeli | 144 / 144 | 475 | 920 | 266 | 30,2 | %94 / %90 |
| (e) v3 yeşil | 144 / 144 | 490 | 899 | 256 | 29,6 | %96 / %92 |
| (f) v3 dayanıklı | 138 / 138 | 467 | 923 | 264 | 30,1 | **%99 / %97** |

\* (a) ve (b) varışa ortalama %47 şarjla ulaşır (diğerleri %15,5). Kalan enerji düşülünce CO2 farkı d'ye göre +10 kg'dan yaklaşık +0,6 kg'a iner.

- **AS1:** v2 planları fiziksel model altında **144 senaryonun 100'ünde (%69) yolda kalıyor** (batarya %0'ın altına iniyor), yalnız 10'unda güvenlik payı korunuyor. En kötüsü İstanbul–İzmir (33/36) ve Bursa–Ankara (32/36); en az Ankara–Antalya (8/36; yol 800 m alçalıyor). Neden: otoyol hızlarında aerodinamik tüketim ve kış sıcaklığı. **Bu sonuç kalibrasyon varsayımına çok duyarlıdır:** nominal tüketimin geçerli olduğu hız 90 km/s yerine 100 / 110 / 120 km/s kabul edilirse yolda kalma oranı %69 → %33 → %13 → %0 olur. Yani sabit tüketimle planlama, ancak araç profilinin tüketim değeri gerçek otoyol hızını zaten yansıtıyorsa güvenlidir.
- **AS2:** Yıpranma, şarj ücretinin **%29'u** kadar ek maliyettir; görünmez ama küçük değildir. Önerilen plan (d), açgözlü stratejiye (a) göre eşleştirilmiş olarak ortalama **245 dk daha kısa**, yıpranması 47 TL daha düşük. Kalan enerji düzeltmesiyle ise 93 TL daha pahalıdır (zaman değeri 300 TL/saat ile bilinçli bir takas). Karbon şu an **saatten bağımsız sabit** değerle (TR 2023, 411 g/kWh) hesaplanıyor. Bu yüzden "yeşil" seçim yalnız daha az enerji çekerek kazanır: d'ye göre −0,64 kg CO2 (−%2), +15 dk. Saatlik EPİAŞ verisiyle bu kaldıraç değişebilir (aşağıda).
- **AS3:** Yedek istasyon kısıtı, %15 istasyon arızasında varış olasılığını **%94'ten %99'a** (eşleştirilmiş +5 puan), %25 arızada %90'dan %97'ye çıkarıyor. Bedeli ortalama +7 dk. Ocak'ta Ankara–Antalya'da kompakt araç için 6 senaryoda bu kısıtla plan bulunamıyor: koridorda yedek DC istasyon yok.
- Arama süresi (gerçek ağ, 3 ölçüt): medyan 3,5 sn, en çok 19 sn.

## Kapsam ve sınırlar

- **Karbon:** EPİAŞ saatlik verisi için GitHub Secrets'a `EPIAS_USERNAME` ve `EPIAS_PASSWORD` eklenip "Veri zenginleştirme" iş akışı çalıştırılmalıdır. Bu yapılmadıkça sabit 411 g/kWh kullanılır ve kalkış saatinin karbon üzerinde etkisi yoktur. EPİAŞ gerçek zamanlı üretimi lisanssız güneşi içermez.
- **Enerji modeli:** Yükseklik yalnız düğümler (başlangıç, istasyonlar, varış) arasındaki net farktır; aradaki geçitler görülmez. Gövde parametreleri (kütle, CdA) jeneriktir. Sıcaklık etkisi AAA (2019) testinden kalibre edilmiştir.
- **Yıpranma:** paket fiyatı (BNEF 2025, 99 $/kWh), 1500 tam döngü ömrü ve Arrhenius tipi C-oranı stresi (Wang ve ark. 2011) varsayımlarına dayanır. Varsayımlar `yolenerji/wear.py` içinde parametredir.
- **Belirsizlik:** istasyon arıza oranı Türkiye için ölçülmemiştir; p ∈ {0,05; 0,15; 0,25} senaryodur (Rempel ve ark. 2022, ABD'de ~%23).
- **İstasyon verisi:** OSM kayıtlarının çoğunda güç bilgisi yok (293 kaydın 239'u); eksik güç DC/AC türüne göre varsayılır ve arayüzde belirtilir. Tarifeler ikincil kaynaklardan derlenmiştir, canlı değildir. Bekleme profili sentetiktir.
- Bu araç bir planlama simülasyonudur; canlı navigasyon, istasyon müsaitliği ya da fiyat garantisi değildir.

## Yapı

```
api.py                  Flask API ve web uygulaması (http://127.0.0.1:5000)
app.py                  Streamlit arayüzü (alternatif)
web/index.html          rota planlama arayüzü: harita, 6 gösterge, Pareto grafiği, yöntem karşılaştırması
yolenerji/
  vehicle.py            araç profili, SoC'ye bağlı şarj eğrisi, konektör uyumu
  energy.py             fiziksel enerji modeli (hız, eğim, sıcaklık, iklimlendirme)
  carbon.py             şebeke karbon yoğunluğu (EPİAŞ + IPCC AR5; yedek: TR ortalaması)
  wear.py               batarya yıpranma maliyeti (C-oranı stresi)
  robust.py             Monte Carlo güvenilirlik, sapma kuralı, yedek istasyon ihtiyacı
  search.py             SoC durum grafiğinde üç ölçütlü etiket araması (Pareto)
  evaluate.py           ortak simülatör ve baz çizgiler
  planner.py            arayüzlerin kullandığı tek giriş noktası
  waiting.py, network.py, stations.py, scenarios.py
scripts/
  fetch_osm.py, fetch_ocm.py, build_network.py    istasyon ve OSRM ağı
  fetch_terrain_climate.py                         Open-Meteo yükseklik + ERA5 aylık sıcaklık
  fetch_epias.py                                   EPİAŞ saatlik üretim → karbon tablosu
  sensitivity_vref.py                              kalibrasyon hızı duyarlılığı
run_experiments.py      144 senaryo × 6 strateji + Monte Carlo → results/
tests/                  46 birim testi
```

## Doğrulama

- Üç ölçütlü arama, küçük ağlarda budamasız kaba kuvvetle **birebir aynı** Pareto cephesini bulur.
- Simülatör, arama sonucunu tüm modellerle (enerji, karbon, yıpranma) aynen yeniden üretir.
- Monte Carlo, arıza olasılığı 0'da deterministik simülatörle aynı sonucu verir.
- Fizik modeli düz yolda, 90 km/s ve 23,9 °C'de profilin nominal tüketimini verir; sıcaklık etkisi AAA sayılarını yeniden üretir.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt -r requirements-app.txt
python api.py                          # http://127.0.0.1:5000
python -m unittest discover -s tests   # testler
python run_experiments.py --synthetic  # hızlı yöntem doğrulaması (sentetik ağ)
```

Gerçek ağ deneyleri ve veri güncellemesi GitHub Actions'ta çalışır: **Veri çekimi** (OSM + OSRM + yükseklik + iklim + EPİAŞ), **Veri zenginleştirme** (yalnız yükseklik/iklim/karbon), **Deneyler** (4 koridor paralel, yaklaşık 4 dk).

## Kaynaklar

AAA (2019) *Electric Vehicle Range Testing*; BloombergNEF (2025) *Lithium-ion Battery Price Survey*; IPCC AR5 WG3 Annex III (2014) yaşam döngüsü salım faktörleri; Climate Analytics (2023) Türkiye şebeke yoğunluğu; Wang J. ve ark. (2011) *J. Power Sources* 196:3942–3948; Rempel D. ve ark. (2022) DC hızlı şarj çalışırlık çalışması; EPİAŞ Şeffaflık Platformu; Open-Meteo (Copernicus DEM GLO-90, ERA5).

Yol verisi © OpenStreetMap katkıcıları (ODbL), OSRM. İstasyon kaynağı her kayıtta gösterilir.
