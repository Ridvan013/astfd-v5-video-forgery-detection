# Test ve geliştirme kaydı — 7 Aralık 2026

## Doğrulananlar
- Dataset audit: 5/5 mevcut video seti metadata, çözünürlük, süre, binary mask ve aktif süre şartlarını geçti. Manipulated/mask karelerinin tamamı tarandı. Original metadata doğrulandı; original'ın tüm kareleri decode edilmedi. 25 kaynak şartı henüz karşılanmıyor. Plaka örneğinin tabela kapsamına uygunluğu hocayla doğrulanmalı.
- 7/7 unit test başarılı (Haar, hizalama, SSIM, temporal difference, contextual contrast, engine, confusion counts, mask refinement).
- Development V2: 5 original + 5 manipulated video, tüm süre boyunca stride 15 (yaklaşık 2 FPS), uzun kenar 720, native ölçüm. 328 örnek kare, 60 FFV1 mask çıktısı. Her çıktı mask videosunun kare sayısı, boyutu ve ilk karesinin 0/255 olması kontrol edildi.
- Blind detect: Starbucks manipüle video üzerinde ground truth olmadan 3 örnek kare, başarılı.
- Calibration ve ablation komutları küçük bir mekanik smoke test ile çalıştırıldı (stride 200, long-side 320). Bu smoke test aynı development setinden video kullandığı için bağımsız validation/test sonucu değildir; eşikler ve sonuçlar paketin final metriklerine dahil edilmedi.
- Linux sandbox, OpenCV 4.13.0. Windows/VS Code ortamında doğrudan test edilmedi.

## Gerçek development sonuçları (original + manipulated, micro pixel-level)

| Method | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| ela | 0.0726 | 0.1529 | 0.0985 | 0.0518 |
| stc | 0.0007 | 0.0022 | 0.0011 | 0.0005 |
| noise | 0.0283 | 0.2269 | 0.0503 | 0.0258 |
| ssim | 0.0010 | 0.0064 | 0.0017 | 0.0009 |
| fusion | 0.0054 | 0.0169 | 0.0082 | 0.0041 |
| astfd | 0.0293 | 0.3290 | 0.0537 | 0.0276 |

V1 ASTFD F1=0.0091; V2 F1=0.0537, recall=0.3290. V2 daha fazla gerçek pozitif bulsa da false positive oranı yükseldi. ELA F1=0.0985 ile halen daha iyi. V2 final model olarak kabul edilmemeli. Sabit başlangıç eşikleri kullanıldı; optimize edilmiş bir performans iddiası yok. V1 sonuçları `detection_results/initial_v1`, V2 sonuçları `detection_results/development` altında. İlk prototipin kod kopyası docs içinde. 5 videonun tamamı development olarak ele alındı.

## Kalan işler
- Tam literatür yöntemlerinin kabulü/reprodüksiyonu, 25 set, bağımsız validation/test, threshold seçimi, hatalı bölgelerin incelenmesi. ASTFD text prior ve reliability katsayıları sezgiseldir; yüksek false positive ve sabit manipülasyonlar önemli araştırma problemi.
- Dataset generation kodları değiştirilmedi; deep video paint ve otomatik sign detection şartı bu geliştirme ile çözülmedi.
- Final raporunda bu veriler development olarak adlandırılmalı.
