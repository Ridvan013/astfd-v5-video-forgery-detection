# ASTFD V3 — Geliştirme sürümü

Arşivin içeriğini mevcut new-dimg-vids klasörüne çıkarın. detection/proposed.py değişir; V2'nin kopyası detection/proposed_v2.py olarak korunur. Baseline kodları ve veri seti değişmez. Eski sonuçları silmeyin. V2'ye dönmek için proposed_v2.py dosyasını proposed.py üzerine kopyalayın.

## Yöntem
- ELA ana uzamsal kanıt; lokal bağlam ile desteklenir. Noise ve hareket telafili STC/SSIM sadece mevcut ELA kanıtını güçlendirir. Noise tek başına pozitif oluşturamaz.
- Noise desteği yüksek kenar/doku yoğunluğunda azaltılır; temporal destek hizalama güvenine bağlıdır.
- Canny, morphological closing, kontur ve konveks poligon yaklaşımı ile kompakt aday bölgeler bulunur. Alan, şekil, iç bölgedeki yüksek ELA skorlarının yoğunluğu ve çevredeki yüksek ELA yoğunluğu karşılaştırılır. Yeterli koşul varsa aday bölgenin skoruna alt sınır uygulanır. Bu, kanıtlanmış forgery olasılığı değildir.
- V2'deki geçmişe dayalı peak ve motion-aligned persistence korunur. Text ablation V3'te hem text prior hem region completion kapatır; bu iki etkinin ayrı ölçümü daha sonra yapılmalıdır.
- Parametreler ilk geliştirme denemesi için seçilmiştir, kalibrasyon yapılmamıştır. Ground truth yalnızca değerlendirmede kullanılır. Her sahte bölge ELA belirtisi vermeyebilir; doğal tabelalar da yüksek ELA üretebilir. Geometrik tamamlama düzensiz veya sınırları belirsiz bölgeleri kaçırabilir. V3 örnek Starbucks maskesinde tüm tabela tamamlanmamıştır.

## Komutlar (PowerShell, ana proje klasörü)
```
py -m unittest discover -s tests -v
py -m detection.run_detection evaluate --video starbucks-sign --stride 5 --methods ela astfd --save-masks --out detection_results/v3_starbucks
py -m detection.run_detection evaluate --stride 15 --methods ela astfd --out detection_results/v3_all
```
İlk çıktı yolundaki isim olarak sade `detection_results/v3_starbucks` kullanılabilir. 9 unit test Linux ortamında başarılı; Windows V3 testi bekleniyor.

## Deneyler
CSV dosyaları gerçek geliştirme deneyleridir. Starbucks: stride 5, 94 örnek / kaynak, max-side 720. Beş set: stride 15, 164 örnek / kaynak, max-side 720. Varsayılan eşikler ELA .30, ASTFD .24. Starbucks'ta V3 manipulated F1 .23798, ELA .16902, V2 .07078. Beş sette V3 all F1 .07840, ELA .09848, V2 .05375. V3 henüz tüm geliştirme setinde ELA'yı geçmemektedir. Bu sonuçlar bağımsız test değildir; 25 video gereksinimi, baseline makale reprodüksiyonları ve doğrulama/test ayrımı henüz tamamlanmamıştır. Eski V2 kalibrasyon JSON'u V3 için geçerli kabul edilmemelidir.
