# ASTFD V5 — Bağlamsal zamansal durağanlık

## Amaç
V4'ün ELA tabanlı kanıtlarını koruyarak sıkıştırma anomalisi düşük olan ekran koordinatlarında sabit kaplamaları da tespit etmek. İstiklal ve Ortiz örneklerinde manipüle edilen alanın zamansal renk değişiminin yakın çevresinden çok daha düşük olduğu geliştirme verisi incelenirken gözlendi. Bu özellik tek başına sahtecilik kanıtı değildir.

## Yeni bileşen
Ardışık örneklenmiş BGR kareleri I_t ve I_(t-1) için R_t = ortalama_kanal |I_t-I_(t-1)|. R_t 8-bit yoğunluk birimindedir. Kamera hizalaması bu dalda bilinçli olarak yapılmaz: görüntü koordinatında kalan bir kaplama, çevredeki değişime rağmen aynı kalabilir. Önceki STC ve SSIM dallarında hizalama kullanılmaya devam eder.

Zamansal üstel ortalama: M_t=(1-alpha)M_(t-1)+alpha R_t, alpha=1-exp(-dt/1.4). İlk fark haritası M için başlangıçtır. İlk karede veya 0.5 saniyelik başlangıç süresinde yeni dal sıfır skor döndürür.

Durağanlık Q=exp(-M_t/0.45). Düşük fark yüksek Q anlamına gelir. 15x15 iç komşuluk ortalaması q ve 61x61 dış kutudan iç kutunun çıkarılmasıyla halka ortalaması r hesaplanır. C=max(q-r,0). Bütün sahne eşit derecede durağansa C sıfırdır.

Doku desteği B: Sobel gradyan büyüklüğü 50 üstü olan piksellerin 31x31 komşuluk yoğunluğu / 0.025, [0,1] aralığına kırpılır. Bu yazı tanıma değildir; normal nesne kenarları da yanıt verebilir.

Yeni anomali haritası A=q*C*B. V4 skoru F4 korunur: F5=clip(max(F4, (0.24/0.22)*A),0,1). Varsayılan ASTFD eşiği 0.24, bu dal için A=0.22'ye karşılık gelir. Mevcut binary mask refinement değişmedi. Yeni `--ablation quiet` seçeneği yeni dalı kapatarak V4 kararını geri getirir; `ablate` aksiyonu da quiet seçeneğini içerir. ELA, STC, SSIM, Noise ve Simple Fusion baseline hesaplamaları değiştirilmedi.

## Kullanım
```powershell
py -m unittest discover -s tests -v
py -m detection.run_detection evaluate --stride 5 --methods ela astfd --save-masks --out detection_results/v5_all
py -m detection.run_detection evaluate --stride 5 --methods astfd --ablation quiet --out detection_results/v5_without_quiet
```

## Bilimsel sınırlamalar
- Ekran koordinatında durağan olan gerçek tabelalar, altyazılar, filigranlar, sabit kamera bölgeleri de yüksek skor alabilir. Durağanlık sahtecilik kanıtı değildir.
- İyi takip edilen, hareketli veya doğal gürültüsü korunmuş manipülasyonlar bu dal tarafından kaçırılabilir. Özellikle bu dataset'in sabit yapay kaplamalarına duyarlı olabilir. Genel forgery detection başarısı henüz doğrulanmadı.
- İlk karelerde yeni dal etkin değildir; kısa manipülasyonlar kaçabilir. Stride, ölçek ve kodlama sıkıştırması parametreleri etkiler; farklı ayarlarda yeniden kalibrasyon gerekir.
- Parametreler beş geliştirme videosu ve ilk deneyler üzerinden seçildi; bağımsız test sonucu değildir. Yeni videoları validation/test olarak ayır ve özellikle gerçek sabit tabelalarla ve hareket izlemeli manipülasyonlarla test et. Üç literatür baseline'ının birebir reprodüksiyon doğrulaması ayrı bir açık görevdir.
- Algoritma orijinal video, maske veya manuel ROI almaz. Orijinal ve ground truth yalnızca değerlendirmede kullanılır.

## Gerçek geliştirme sonuçları (Linux, OpenCV 4.13.0)
Beş videonun tüm süresi boyunca stride=5, max-side=720, varsayılan eşikler; 484 orijinal + 484 manipüle örnek kare. Çıktı CSV'leri `detection_results/v5_reference/` içinde. Bu deney maske videoları kaydedilmeden çalıştırıldı; metrikler piksel maskelerinden hesaplandı. ELA confusion sayıları kullanıcının Windows V4 çalıştırması ile birebir aynı.

| Yöntem | F1 (all) | F1 (manipulated) | Recall | Original FPR |
|---|---:|---:|---:|---:|
| ELA | 9.81% | 14.29% | 15.19% | 2.16% |
| V4 (kullanıcının Windows deneyi) | 10.81% | 16.45% | 21.39% | 3.02% |
| V5 | 22.58% | 34.09% | 51.60% | 3.43% |

Manipulated F1: Baklava 63.38%, İstiklal 15.52%, Ortiz 37.14%, Plaka 70.21%, Starbucks 41.64%. Plaka performansı V4'ten düştü; yeni dal yanlış pozitif ekledi. Bu başarısızlık saklanmamalıdır. 14 unit test başarılı; ayrıca sentetik sekans üzerinde `quiet` ablation skorlarının V4 ile tam eşitliği doğrulandı. Windows üzerinde V5 henüz doğrulanmadı. V4 ile V5 karşılaştırması aynı örnekleme ve eşik ayarlarıyla yapılmıştır; bağımsız test değildir.
