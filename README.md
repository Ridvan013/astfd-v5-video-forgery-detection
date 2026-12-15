# ASTFD V5 — Video Forgery Detection

Dijital Görüntü İşleme · Proje 2

**Adaptive Spatio-Temporal Text Forgery Detection (ASTFD)**, video içerisindeki tabela, reklam panosu ve yazı manipülasyonlarını piksel düzeyinde lokalize etmeyi amaçlayan, CPU üzerinde çalışan deneysel bir görüntü adli analizi yöntemidir. Hazır bir eğitilmiş model kullanmaz. Tek video üzerinden anomali haritası ve ikili tahmin maskesi üretir; orijinal video ve ground-truth maskesi yalnızca deneysel değerlendirmede kullanılır.

## Veri seti

25 video seti, toplam 75 video dosyası: 25 orijinal MP4, 25 manipüle MP4, 25 ground-truth MKV. `inspect` kontrolünde tüm setler çözünürlük (en az 512×512), süre (en az 15 saniye) ve aktif manipülasyon süresi (en az 5 saniye) koşullarını sağlamıştır.

| Grup | Sayı | Video kimlikleri |
|---|---:|---|
| Development | 5 | bklva2000, istkll-kryms, ortiz-sign, plaka, starbucks-sign |
| Validation | 5 | 2, 6, 16, 21, 23 |
| Test | 15 | 1, 3, 4, 5, 7, 8, 9, 10, 17, 18, 19, 20, 22, 24, 25 |

Gruplar `docs/splits.json` dosyasında tanımlıdır. Kimlikler ayrıdır; kaynak görüntülerin bağımsızlığı ve önceki geliştirme sırasında kullanılıp kullanılmadığı ayrıca doğrulanmalıdır. Kaynak video kullanım ve yeniden dağıtım izinleri kontrol edilmelidir.

## Yöntem

ASTFD V5; JPEG yeniden sıkıştırma hatası (ELA), Haar wavelet, hareket dengeleme, temporal residual, lokal SSIM ve noise inconsistency bulgularını kullanır. ELA tabanlı ana skoru bağlamsal karşılaştırma, güvenilirlik ağırlıkları, text prior, region completion, adaptive peak ve temporal persistence ile destekler.

Önerilen Contextual Temporal Quietness bileşeni, görüntü koordinatlarında düşük renk değişiminin çevreye göre anormal derecede kalıcı olduğu bölgeleri araştırır. 15×15 lokal pencere, 61×61 çevre halkası ve Sobel kenar desteği kullanılır. Bu kanıt ana skorla maksimum operatörüyle birleştirilir. Eşikleme ve morfolojik iyileştirme sonunda ikili maske elde edilir. Düşük zamansal değişim kavramı tek başına yeni değildir; katkı, tabela manipülasyonlarına yönelik bu bağlamsal tasarım ve birleşimidir.

| CLI yöntemi | Açıklama | Validation eşiği |
|---|---|---:|
| ela | JPEG residual + Haar soft threshold | 0.50 |
| stc | Motion-compensated yüksek temporal residual | 0.18 |
| noise | Haar HH, blok MAD ve lokal noise inconsistency | 0.60 |
| ssim | İki ölçekli motion-aligned local SSIM | 0.06 |
| fusion | ELA, STC ve SSIM basit birleşimi | 0.18 |
| stc_bidir | İki yönlü bağlamsal temporal residual | 0.14 |
| astfd | Önerilen ASTFD V5 | 0.50 |

Baseline yöntemleri literatürden uyarlanmıştır; makalelerin birebir reprodüksiyonu değildir.

## Kurulum (Windows / PowerShell)

Python 3.10 ve Git kurulu olmalıdır.

```powershell
git clone https://github.com/Ridvan013/astfd-v5-video-forgery-detection.git
cd astfd-v5-video-forgery-detection
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Videoları indirme (zorunlu)

Videolar boyutları nedeniyle (~1.7 GB) GitHub'da değil, Google Drive'dadır:

**https://drive.google.com/drive/folders/1hlYgXLMXBIKQTYzM2O1kt2MEpM8Gmt4N**

`ASTFD_V5_Videos.zip` dosyasını indirip **proje köküne** açın. Açınca yapı şöyle olmalıdır:

```
astfd-v5-video-forgery-detection/
  originals/     1.mp4, 2.mp4, ... starbucks-sign.mp4          (25 dosya)
  manipulated/   1_manip.mp4, ... starbucks-sign_manip.mp4     (25 dosya)
  masks/         1_mask.mkv, ... starbucks-sign_mask.mkv       (25 dosya)
```

PowerShell ile: `Expand-Archive ASTFD_V5_Videos.zip -DestinationPath . -Force`

Videolar olmadan da `detection_results/` altındaki hazır sonuçlar, grafikler, rapor (`docs/rapor/`) ve sunum (`docs/sunum/`) incelenebilir.

Tüm komutları proje kökünde çalıştırın. Sanal ortam aktivasyonu gerekmez. Aşağıdaki kısa değişken, aynı terminalde kullanılacak Python yorumlayıcısını seçer:

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m unittest discover -s tests -v
& $python -m detection.run_detection --help
```

Mevcut ortamda 19/19 unit test başarılıdır. Kurulum farklı bir işletim sisteminde veya paket sürümünde ayrıca doğrulanmalıdır.

## Hızlı çalıştırma

Önce yalnızca bir development videosunda 10 örnek kare ile kontrol edin:

```powershell
& $python -m detection.run_detection evaluate --video starbucks-sign --methods astfd --stride 5 --max-side 720 --max-samples 10 --out detection_results/demo_smoke
```

Tek video üzerinde blind detection (ground truth gerekmez):

```powershell
& $python -m detection.run_detection detect --input manipulated/starbucks-sign_manip.mp4 --methods astfd --stride 5 --max-side 720 --thresholds detection_results/final_calibration/thresholds_final.json --out detection_results/demo_blind
```

Kendi videonuzu denemek için `--input` yolunu değiştirin. İsteğe bağlı `--save-masks` örneklenen karelerin FFV1 maskesini kaydeder. `detect` komutu ground truth olmadan F1 hesaplamaz. Örnek heatmap, overlay ve predicted mask görüntüleri sonuç dizininde bulunur.

## Deneyleri yeniden üretme (isteğe bağlı)

Mevcut sonuçları ezmemek için yeni çıktı dizinleri kullanın. Aşağıdaki uzun deneyleri yalnızca gerekli ise çalıştırın.

```powershell
& $python -m detection.run_detection inspect --out detection_results/repro_audit
& $python -m detection.run_detection calibrate --split validation --splits docs/splits.json --stride 5 --max-side 720 --methods ela stc noise ssim fusion stc_bidir astfd --out detection_results/repro_calibration
& $python -m detection.run_detection evaluate --split test --splits docs/splits.json --thresholds detection_results/final_calibration/thresholds_final.json --stride 5 --max-side 720 --methods ela stc noise ssim fusion stc_bidir astfd --out detection_results/repro_test
& $python -m detection.run_detection ablate --split test --splits docs/splits.json --thresholds detection_results/final_calibration/thresholds_final.json --stride 5 --max-side 720 --methods astfd --out detection_results/repro_ablation
```

Yukarıdaki test ve ablation komutları kayıtlı final eşikleri kullanır; yeni kalibrasyonu değerlendirmek isterseniz eşik yolunu `detection_results/repro_calibration/thresholds.json` olarak değiştirin. Kalibrasyon 13 eşik adayı arasından pooled F1 en yüksek olanı seçer; eşitlikte düşük FPR, ardından yüksek eşik tercih edilir. Test verisi eşik seçiminde kullanılmaz. Ablation sekiz konfigürasyonda toplam 240 video işlemi yapar; çok uzun sürebilir. Inference uzun kenarı en fazla 720 piksele indirir, skorlar native boyuta geri ölçeklenerek değerlendirilir. Stride 5 her beşinci kareyi işler; farklı FPS değerlerinde zaman aralığı değişir.

## Final sonuçları

15 test seti, original ve manipulated girişler birlikte. Micro metrikler tüm piksel confusion count'larını birleştirir; macro metrikler her video setine eşit ağırlık verir (orijinal ve manipüle confusion count'ları önce set bazında birleştirilir; tanımsız oranlar sıfır kabul edilir).

| Yöntem | Precision (micro) % | Recall (micro) % | F1 (micro) % | IoU (micro) % | FPR (micro) % | F1 (macro) % |
|---|---:|---:|---:|---:|---:|---:|
| astfd | 11.82 | 12.58 | 12.19 | 6.49 | 0.80 | 18.89 |
| ela | 13.12 | 10.55 | 11.69 | 6.21 | 0.59 | 11.39 |
| fusion | 1.73 | 18.49 | 3.17 | 1.61 | 8.92 | 3.61 |
| stc_bidir | 1.62 | 19.50 | 2.98 | 1.51 | 10.09 | 3.16 |
| stc | 0.91 | 9.75 | 1.67 | 0.84 | 9.01 | 2.28 |
| ssim | 0.48 | 4.47 | 0.87 | 0.44 | 7.85 | 1.07 |
| noise | 0.07 | 0.11 | 0.09 | 0.04 | 1.27 | 0.11 |

ASTFD, micro ve macro F1 bakımından en yüksek sonucu almıştır. ELA'ya göre micro F1 farkı yaklaşık 0.50 yüzde puanı, macro F1 farkı 7.50 yüzde puanıdır. 15 test setinde ASTFD 9, ELA 3 kez daha yüksek F1 vermiş; 3 sonuç eşit çıkmıştır. Mutlak tespit performansı sınırlıdır; sonuçlar genel amaçlı güvenilir bir adli tespit sistemi iddiası taşımaz.

### Ablation (sabit ASTFD eşiği: 0.50)

| Kapatılan bileşen | Micro F1 % | Macro F1 % |
|---|---:|---:|
| none | 12.19 | 18.89 |
| context | 12.76 | 18.58 |
| peak | 12.17 | 18.90 |
| weights | 12.27 | 18.75 |
| text | 10.09 | 11.72 |
| persistence | 12.34 | 18.83 |
| refine | 12.18 | 18.88 |
| quiet | 11.00 | 17.81 |

Text-aware scoring ve region completion birlikte en büyük macro katkıyı verir. Quietness bileşeni hem micro hem macro F1'i artırmıştır. Diğer bileşenlerin katkıları küçük veya karışıktır. Test sonuçları kullanılarak model veya eşikler değiştirilmemiştir.

## Hazır sonuçları inceleme ve grafik üretme

```powershell
& $python scripts/analyze_final_results.py
& $python scripts/generate_qualitative.py
```

İlk script kayıtlı CSV/JSON verilerini doğrular ve 8 grafik üretir. İkinci script 25 dataset ve 15 test karşılaştırma panosu üretir; detection çalıştırmaz. GitHub'a dahil edilen ASTFD önizlemelerini ve dataset videolarını kullanır. Gerekli dosyalar mevcut değilse hata verebilir.

- `detection_results/final_calibration/thresholds_final.json`: kayıtlı 7 eşik
- `detection_results/final_test/summary_metrics.csv`: final micro sonuçları
- `detection_results/final_ablation/summary_metrics.csv`: ablation sonuçları
- `detection_results/figures/`: CSV tablolar, PNG/SVG grafikler ve nitel örnekler
- `comparisons/dataset_boards/`: dataset örnekleri

![Final F1 comparison](detection_results/figures/01_test_f1_comparison.png)

![Micro and macro F1](detection_results/figures/02_micro_vs_macro.png)

## Proje yapısı

```text
digital-img-phase2/
  originals/           Orijinal videolar (Drive'dan indirilir)
  manipulated/         Manipüle videolar (Drive'dan indirilir)
  masks/               Ground-truth maskeler (Drive'dan indirilir)
  comparisons/         Dataset karşılaştırmaları
  detection/           Features, ASTFD, engine, CLI, metrics
  scripts/             Dataset üretimi ve analiz araçları
  tests/               19 otomatik test
  docs/                Teknik belgeler ve splits.json
  detection_results/   Seçili deney çıktıları ve grafikler
  requirements.txt
  README.md
```

`detection/proposed.py` final V5 implementasyonudur; önceki sürümler geliştirme geçmişidir. `scripts/pipeline.py` eski dataset üretim iş akışına aittir; mevcut videoları yeniden üretmek için çalıştırılması gerekmez. Tüm eski deneylerin büyük görsel çıktıları repository'de bulunmayabilir.

## Sınırlamalar

- Güçlü doğal kenarlar, yazılar ve aydınlatmalar false positive üretebilir.
- Region completion fazla geniş maske oluşturabilir; düz iç bölgeler kaçırılabilir.
- 4K görüntüyü küçültme ve farklı FPS değerleri ince bulguları etkileyebilir.
- Ekran koordinatlarındaki quietness iyi hareket takibi yapılan forgery'lerde zayıf kalabilir.
- Maskelerin panel veya karakter bazında anotasyonu ve kaynak çeşitliliği sonuçları etkiler.
- Validation F1 %46.89 iken test micro F1 %12.19'dur; genelleme sınırlıdır.

## Literatür

- Jeronymo, Borges & Coelho (2017), [Image forgery detection by semi-automatic wavelet soft-thresholding with error level analysis](https://www.sciencedirect.com/science/article/pii/S0957417417303664).
- Lin & Tsay (2014), [A passive approach for effective detection and localization of region-level video forgery with spatio-temporal coherence analysis](https://www.sciencedirect.com/science/article/abs/pii/S1742287614000310).
- Mahdian & Saic (2009), [Using noise inconsistencies for blind image forensics](https://www.sciencedirect.com/science/article/pii/S0262885609000146).
- Wang et al. (2004), [Image quality assessment: From error visibility to structural similarity](https://eceweb.uwaterloo.ca/~z70wang/publications/ssim.html).
