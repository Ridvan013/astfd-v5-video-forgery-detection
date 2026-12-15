# ASTFD — Adaptive Spatio-Temporal Text Forgery Detection

## Amaç ve deney protokolü
ASTFD, yalnızca incelenecek videodan forgery score ve binary mask üreten CPU tabanlı bir araştırma prototipidir. `Detector.step(frame, dt)` yalnızca kare ve zaman adımını alır. Original/mask dosyaları değerlendirme katmanında kullanılır; eski pipeline koordinatları, video ID'leri, tasarım metinleri, manipülasyon zaman aralıkları hiçbir detection kararında kullanılmaz. Her video için durum sıfırlanır. Original videolar negatif örnek, mask videoları pixel-level ground truth olarak kullanılır. Masklar kesin adli gerçek değil, üretim pipeline'ının yaklaşık etiketleridir.

## Bağımsız karşılaştırmalar
1. `ela` — JPEG yeniden sıkıştırma Q=90; kanal ortalama mutlak fark /255; bir seviyeli Haar soft threshold; 9x9 ortalama; .06 ile ölçekleme. Jeronymo vd. (2017) yaklaşımından uyarlanmış; makalenin bütün parametreleri veya yarı otomatik iş akışı birebir üretilmedi. MP4/H.264 karelerine uygulanması özellikle sınırlıdır.
2. `stc` — Shi–Tomasi noktaları, forward/backward Lucas–Kanade takibi, RANSAC partial affine hizalama; |I_t - warp(I_(t-1))| /255 / dt; 9x9 ortalama ve .9 ile ölçekleme. Lin & Tsay (2014) çalışmasının hareket telafili bölgesel tutarlılık fikrinden uyarlanmış sade baseline; makaledeki tam çift yönlü tutarlılık ve karar aşamalarının reprodüksiyonu değildir.
3. `noise` — Haar HH katsayıları, 16x16 katsayı bloğunda median(abs(HH))/.6745 gürültü tahmini; komşu 5x5 blok median referansı; |log((sigma+.003)/(ref+.003))|/2. Mahdian & Saic (2009) yerel gürültü uyumsuzluğu yaklaşımından uyarlanmış; tam segmentasyon prosedürü uygulanmadı. Video karelerine uzatılmıştır.
4. `ssim` — hizalanmış kareler arasında Gaussian 11 ve 21 piksellik pencerelerde SSIM; iki ölçeğin (1−SSIM)/2 ortalaması. SSIM temel metriğine dayanan ek kontrol, bağımsız üçüncü literatür forgery algoritması olarak sunulmamalı.
5. `fusion` — üç haritanın eşit ağırlıklı ortalaması; geçerli temporal destek yoksa ELA. Özgün modelin kontrolü.
6. `astfd` — aşağıdaki özgün tasarım.

Bu üç literatür baseline'ı **uyarlanmış implementasyonlardır**, doğrulanmış birebir reprodüksiyon değildir. Kaynakların tam yöntemlerini danışman/hoca ile karşılaştırarak kabulünü kesinleştirin. Başka bir çalışmadan esinlenmek, bilimsel yeniliğin kanıtı değildir.

## Özgün katkı: ASTFD karar zinciri

### 1. Yerel bağlamsal kontrast
Her piksel merkezli 15x15 iç pencere R ve 61x61 dış pencerenin R dışında kalan halkası N. Kutu filtreleriyle N'nin ortalaması ve varyansı dış toplamdan iç toplamı çıkararak hesaplanır. z = |mean_R−mean_N|/(std_N+.025) (ELA ve STC) veya max(mean_R−mean_N,0)/(std_N+.025) (SSIM). C=z/(z+2). İki yönlü yaklaşım, yapay bölgenin aşırı düzgün / stabil olmasını da aday sayar. Doku eşleştirmesi yapılmıyor; çevre halka içindeki karmaşık bölgeler yanlış alarm üretebilir.

### 2. Yumuşak text prior
Sobel x/y gradyanları ile 21x21 pencerede kenar yoğunluğu ve yön dengesi. T=clip(density/.25,0,1)*sqrt(2*min(gx,gy)/(gx+gy+eps)); gx,gy burada yerel ortalama mutlak gradyan. Bu OCR veya gerçek tabela detektörü değildir. Sadece metin benzeri karmaşık dokuları destekler; logo, düşük kontrastlı yazı ve diğer dokular için hatalı olabilir. Çarpan .85+.15*T olduğundan diğer alanları tamamen silmez.

### 3. Güvenilirlik ve fusion
İlk V1 denemesinde üç haritanın ortalaması stabil manipülasyonları bastırdı (ilk deney CSV'leri `detection_results/initial_v1`). V2'de gürültü haritası da özgün yönteme dahil edilmiştir. ELA ve noise için mutlak kanıtı korumak üzere C'_E=.7*E+.3*C_E, C'_N=.7*N+.3*C_N. Noise context tek yönlüdür. r_E=1/(1+local_mean_61(E)); r_T=RANSAC inlier oranı * min(1,geçerli eşleşme sayısı/60) * geçerli warp alanı. r_E yüksek yerel recompression hatasını bastıran sezgisel katsayıdır; gerçek video sıkıştırma kalitesi tahmini değildir. r_T global affine uyumuna dayalı yaklaşık güvendir. a=r_E*C'_E, b=C'_N. U=.8*max(a,b)+.2*min(a,b). M=r_T*max(C_D,C_S). B=(U+.3*(1−U)*U*M)*text_factor. Böylece temporal tutarsızlıklar uzamsal kanıtı destekler ancak zamansal tutarlılık mevcut uzamsal kanıtı veto etmez. Korelasyonlu STC ve SSIM aynı destek ailesinde tutulur. İlk karede temporal destek 0, ELA ve noise kullanılabilir. Text_factor=.85+.15*T. Skorlar olasılık değildir. Bu revizyon development gözlemlerine dayalıdır; bağımsız test performansı değildir.

### 4. Adaptif temporal peak ve persistence
Her karede geçmiş skor haritaları aynı affine ile mevcut koordinatlara taşınır. Önceki konum L ve üstel mutlak sapma V ile z=max(B−L,0)/(1.4826*V+.03), P=z/(z+3). Bu **MAD'ın birebir hesaplanması değil**, akışa uygun robust üstel sapma yaklaşımıdır; geçmişten yalnızca pozitif çıkıntıları destekler. L ve V yaklaşık 2 saniyelik zaman sabiti ile güncellenir; sapma 3*(V+.03) ile sınırlanır. H=exp(−dt/.6)*warp(H_prev)+(1−exp(−dt/.6))*B. Güven <.35 ise geçmiş resetlenir. Sürekli yüksek lokal anomali peak olmadan da skor alır. Final S=.55*B+.35*H+.10*P. Peak burada yerel pozitif zaman anomalisi anlamında kullanılır; scipy.find_peaks ile ayrık maksimum araması yapılmaz.

### 5. Mask üretimi
Score haritası orijinal boyuta bilinear resize, eşik, 5x5 closing, 24 pikselden küçük connected component'lerin kaldırılması. Dışarıya [0,255] binary mask verilir. Mask refinements yalnız ASTFD'de; `refine` ablation ile çıkarılır. Eşikler tüm yöntemler için aynı validation prosedürüyle seçilebilir.

## Deneyler ve ölçümler
- Varsayılan stride=5, uzun kenar en fazla 720 piksel; değerlendirme native boyutta, yalnız örneklenen karelerde. `--stride 1 --max-side 0` tam çözünürlük/tüm kareler. Her yöntemde aynı koşul. Temporal derivative dt ile bölünür fakat stride değişirse yeniden kalibrasyon gerekir. Downscale ELA'yı etkileyebilir; nihai protokolde karar verilmeli.
- TP/FP/FN/TN üzerinden precision, recall, F1, IoU, FPR. `summary_metrics.csv` bütün piksel sayıları üzerinden micro aggregate, makro ortalama değil. Original videolarda recall tanımsız; boş hücre 0 değildir. `run.json` ortak feature extraction + inference süresini içerir; her algoritmanın ayrı runtime'ı olarak kullanmayın.
- 5 mevcut video sadece DEVELOPMENT. Final deney için en az 20 ilave özgün kaynak; aynı kaynak varyantlarını aynı split'te tutun (kod stem çakışmasını kontrol eder, görsel kaynak kimliğini tespit etmez). Validation ile eşikleri seç, testten önce dondur. Testte değişiklik yapma.
- Calibration her yöntem için önceden tanımlı 13 eşikten validation micro F1 en yüksek olanı seçer, eşitlikte düşük FPR ve yüksek threshold. Default parametreler başlangıç hipotezleri, optimize edilmiş sonuç değil. Ablation sabit eşikle katkı analizidir; alternatif olarak her varyant için bağımsız validation gerekir.
- Çok düşük / sıfır F1 mümkündür; hareket, occlusion, doğal yazı kenarları, tüm kare yeniden kodlama, kusursuz yerleşim ve stabil manipülasyon ciddi zorluk. Sonuçların kötü olması mask/etiket değiştirerek gizlenmemelidir. Önce hata örnekleri incelenir, geliştirme verisi ile revizyon yapılır.

## Kaynaklar
- D. C. Jeronymo, Y. C. C. Borges, L. S. Coelho, *Image forgery detection by semi-automatic wavelet soft-thresholding with error level analysis*, Expert Systems with Applications (2017). https://www.sciencedirect.com/science/article/pii/S0957417417303664
- C.-S. Lin, J.-J. Tsay, *A passive approach for effective detection and localization of region-level video forgery with spatio-temporal coherence analysis*, Digital Investigation (2014). https://www.sciencedirect.com/science/article/abs/pii/S1742287614000310
- B. Mahdian, S. Saic, *Using noise inconsistencies for blind image forensics*, Image and Vision Computing 27 (2009), 1497–1503. https://www.sciencedirect.com/science/article/pii/S0262885609000146
- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, *Image quality assessment: from error visibility to structural similarity*, IEEE TIP (2004). https://doi.org/10.1109/TIP.2003.819861

## Sunumda dürüst ifade
"We propose a text-aware, local-context and temporal evidence fusion approach using hand-designed features. We compare against simplified literature-inspired baselines and report pixel-level localization metrics. The prototype is not a proven state-of-the-art forensic system." Tam makale reprodüksiyonu, akademik yenilik iddiası ve gerçek test sonuçları ayrıca doğrulanmalı.
