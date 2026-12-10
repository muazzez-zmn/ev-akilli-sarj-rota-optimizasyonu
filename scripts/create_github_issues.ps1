<#
.SYNOPSIS
    YolEnerji v4 GitHub Issue'larını (#22 - #29) otomatik olarak açar.
.DESCRIPTION
    İki yöntemden birini kullanır:
      1) Kurulu ve oturum açılmışsa GitHub CLI (`gh issue create`)
      2) `$env:GITHUB_TOKEN` (repo/issues yazma yetkili Personal Access Token) ile GitHub REST API
.EXAMPLE
    $env:GITHUB_TOKEN = "ghp_..."
    .\scripts\create_github_issues.ps1
#>
param(
    [string]$Repo = "muazzez-zmn/ev-akilli-sarj-rota-optimizasyonu",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$issues = @(
    @{
        Title  = "[v4 #22] İstasyon Çevresi Mekân (POI) Toplama ve Türkçe Yorum Veri Şeması"
        Labels = @("enhancement", "v4", "data")
        Body   = @"
## Amaç
4 Türkiye koridorundaki şarj istasyonlarının 1,5 km çevresindeki kafe, restoran, dinlenme tesisi ve turistik noktaları (POI) OpenStreetMap (Overpass API) üzerinden toplayan ve Türkçe ABSA yorum veri şemasını kuran altyapıyı geliştirmek.

## Yapılacaklar
- [ ] `scripts/fetch_poi.py`: Overpass API'den koridor istasyonları çevresindeki POI kayıtlarını çekme ve `data/poi/` altına manifest ile kaydetme
- [ ] `yolenerji/poi.py`: `POI` / `Review` veri sınıfları, Haversine mesafe eşleme, kategori normalizasyonu ve çevrimdışı Türkiye koridoru POI kataloğu
- [ ] Açık kaynak `Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism` veri seti yükleyici desteği

## Kabul Kriterleri
- Tüm 4 koridor için istasyon bazlı POI eşlemesi çalışır
- Birim testleri geçer ve CI bağımlılıklarını bozmaz
"@
    },
    @{
        Title  = "[v4 #23] Türkçe Özellik Bazlı Duygu Analizi (ABSA) Motoru (BERTurk + Baz Çizgisi)"
        Labels = @("enhancement", "v4", "nlp")
        Body   = @"
## Amaç
Şarj molası mekânlarına ait Türkçe yorumları 5 boyutta (**temizlik**, **yemek/kahve**, **fiyat**, **servis**, **ortam/güvenlik**) analiz eden çift motorlu ABSA modülü (`yolenerji/nlp_absa.py`).

## Yapılacaklar
- [ ] BERTurk ABSA arka ucu (`Sengil/ABSA-Turkish-bert-based-small` / `incidelen/bert-base-turkish-sentiment-analysis-cased`)
- [ ] Hafif Türkçe kural/sözlük baz çizgisi (olumsuzluk, pekiştirici, zıtlık bağlacı destekli; CI ve ablasyon kıyaslaması için)
- [ ] Mekân ve istasyon bazlı `[0, 1]` Mola Kalitesi Skoru hesaplama

## Kabul Kriterleri
- Karışık duygulu cümleler boyut bazında doğru ayrıştırılır
- `backend="auto"` ile `transformers` varsa BERTurk, yoksa hafif model sorunsuz çalışır
"@
    },
    @{
        Title  = "[v4 #24] Şarj Molası Mekân & Turizm Öneri Motoru ve Mola-Duyarlı Pareto Rota Seçimi"
        Labels = @("enhancement", "v4", "recommender")
        Body   = @"
## Amaç
Şarj durağının bekleme+şarj süresine, varış saatine ve kullanıcı profiline göre kişiselleştirilmiş mekân önerisi üretmek (`yolenerji/recommender.py`) ve Mola Kalitesi Skorunu mevcut Pareto rota seçimine (`search.py`, `planner.py`) bağlamak.

## Yapılacaklar
- [ ] Hibrit öneri skoru: ABSA puanı + mola süresi uyumu + varış saati uyumu + mesafe + kullanıcı profili (`hizli_mola`, `yemek_kahve`, `aile`, `turistik`)
- [ ] Her öneri için Türkçe açıklanabilir gerekçe metni
- [ ] `search.choose(..., mode="comfort")` ile Pareto cephesinde mola kalitesi odaklı rota seçimi
- [ ] `planner.plan_trip()` çıktısına durak bazlı top-K mekân önerisi ekleme

## Kabul Kriterleri
- Farklı kullanıcı profilleri ve mola süreleri anlamlı biçimde farklı öneriler üretir
- Mevcut 46 v3 testi geriye dönük uyumlu kalır
"@
    },
    @{
        Title  = "[v4 #25] YOLOv8 Yol Hasarı (RDD2022) ve Trafik İşareti Tespit Motoru"
        Labels = @("enhancement", "v4", "computer-vision")
        Body   = @"
## Amaç
Dashcam görüntü/videolarından YOLOv8 ile yol hasarı (çukur, boyuna/enine/timsah çatlağı) ve trafik işareti (hız sınırı, uyarı) tespiti yapan modüler algılama hattı (`yolenerji/road_vision.py`).

## Yapılacaklar
- [ ] `ultralytics` + `dronefreak/rdd2022-yolov8m` yol hasarı çıkarımı (D00, D10, D20, D40)
- [ ] `nezahatkorkmaz/traffic-sign-detection` / TTVS uyumlu trafik işareti çıkarımı
- [ ] Şiddet ağırlıklı Yol Hasar İndeksi (`RDI ∈ [0, 1]`), hız sınırı çıkarımı ve kutulu görsel çıktısı
- [ ] GPU/ağsız test ortamı için aynı arayüzlü deterministik demo/test arka ucu

## Kabul Kriterleri
- Görüntü bazlı tespit ve RDI hesaplaması tutarlı çalışır
- `requirements-ai.txt` kurulu değilken güvenli geri düşüş sağlanır
"@
    },
    @{
        Title  = "[v4 #26] Yol Hasarı ve Hız Sınırının Fiziksel Enerji Modeline (energy.py) Entegrasyonu"
        Labels = @("enhancement", "v4", "physics")
        Body   = @"
## Amaç
YOLO algılamasından gelen Yol Hasar İndeksi (`RDI`) ve trafik işareti hız sınırını `yolenerji/energy.py` fiziksel enerji modeline bağlamak (`yolenerji/road_risk.py`).

## Yapılacaklar
- [ ] `yolenerji/road_risk.py`: koridor kenarlarına RDI ve hız sınırı profili atama
- [ ] Yuvarlanma direnci güncellemesi: `crr_eff = crr * (1 + alpha * RDI)`
- [ ] Güvenli hız ve tabela sınırı güncellemesi: `v_eff = min(v_osrm, v_sign, v_safe(RDI))`
- [ ] `EnergyModel` için geriye dönük uyumlu `road_conditions` parametresi

## Kabul Kriterleri
- `RDI=0` iken v3 tüketimiyle birebir aynı sonuç
- `RDI>0` iken enerji ve süre değişimi fiziksel olarak doğrulanır
"@
    },
    @{
        Title  = "[v4 #27] Çok Modlu Flask API ve Etkileşimli Web Arayüzü (NLP Öneri + YOLO Yol Algılama)"
        Labels = @("enhancement", "v4", "ui")
        Body   = @"
## Amaç
`api.py` ve `web/index.html` arayüzüne Mola Öneri + Canlı Türkçe ABSA Analizi + YOLO Yol Hasarı/Trafik İşareti Tespiti ve Harita Risk Katmanı eklemek.

## Yapılacaklar
- [ ] `POST /api/plan`: `break_profile` ve `road_rdi` desteği, durak başına önerilen mekânlar ve ABSA puanları
- [ ] `POST /api/analyze-review`: canlı Türkçe yorum ABSA analiz uç noktası
- [ ] `POST /api/detect-road`: fotoğraf/test karesi yükleme, YOLO tespiti, RDI ve koridor enerji etkisi
- [ ] `web/index.html`: durak altı mekân öneri kartları, ABSA boyut çubukları, canlı yorum test kutusu ve YOLO dashcam analiz paneli
"@
    },
    @{
        Title  = "[v4 #28] Tez İçin Nicel Değerlendirme ve Ablasyon Deneyleri (AS4 & AS5)"
        Labels = @("v4", "experiments", "documentation")
        Body   = @"
## Amaç
Bitirme tezi raporu için AS4 (NLP & Öneri) ve AS5 (YOLO & Fiziksel Enerji) araştırma sorularını nicel olarak yanıtlayan tekrarlanabilir deney betikleri üretmek.

## Yapılacaklar
- [ ] `scripts/eval_nlp_recommender.py`: Sözlük vs. BERTurk ABSA (Accuracy, Macro-F1); Rastgele/Mesafe vs. Hibrit ABSA (Precision@3, NDCG@5); `comfort` vs `balanced` Pareto takası
- [ ] `scripts/eval_vision_energy.py`: RDI ∈ {0.0, 0.25, 0.50, 0.75} duyarlılık analizi (tüketim, süre, durak değişimi) ve YOLO çıkarım hızı
- [ ] `results/v4_*.md` ve `results/v4_*.csv` çıktı tabloları
"@
    },
    @{
        Title  = "[v4 #29] v4 Birim Testleri, requirements-ai.txt ve README v4 Güncellemesi"
        Labels = @("v4", "testing", "documentation")
        Body   = @"
## Amaç
Tüm v4 modülleri için kapsamlı birim/API testlerini tamamlamak, CI uyumluluğunu doğrulamak ve `README.md` dokümantasyonunu yeni çok modlu tez yapısına göre güncellemek.

## Yapılacaklar
- [ ] `requirements-ai.txt` (PyTorch, Transformers, Ultralytics, HuggingFace Hub, Pillow)
- [ ] `tests/test_v4_nlp.py` ve `tests/test_v4_vision.py` (tüm testler CI'da yeşil)
- [ ] `README.md` v4: yeni başlık, mimari, AS1–AS5 bulguları, RDD2022/TTVS/BERTurk/OSM akademik atıfları
"@
    }
)

$hasGh = $null -ne (Get-Command gh -ErrorAction SilentlyContinue)
$token = $env:GITHUB_TOKEN

if ($DryRun) {
    Write-Host "[DRY RUN] $($issues.Count) issue hazırlanmış durumda ($Repo):"
    foreach ($it in $issues) { Write-Host " - $($it.Title)" }
    exit 0
}

if (-not $hasGh -and -not $token) {
    Write-Error "GitHub'a issue açmak için 'gh auth login' yapın veya `$env:GITHUB_TOKEN ortam değişkenini ayarlayın."
    exit 1
}

foreach ($it in $issues) {
    Write-Host "Oluşturuluyor: $($it.Title)"
    if ($hasGh) {
        $args = @("issue", "create", "--repo", $Repo, "--title", $it.Title, "--body", $it.Body)
        & gh @args
    } else {
        $headers = @{
            Authorization = "Bearer $token"
            Accept        = "application/vnd.github+json"
            "User-Agent"  = "yolenerji-v4-roadmap"
        }
        $payload = @{ title = $it.Title; body = $it.Body } | ConvertTo-Json -Depth 4
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
        $res = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$Repo/issues" -Headers $headers -Body $bytes -ContentType "application/json; charset=utf-8"
        Write-Host "  -> #$($res.number): $($res.html_url)"
    }
}
Write-Host "Tamamlandı: $($issues.Count) issue oluşturuldu."
