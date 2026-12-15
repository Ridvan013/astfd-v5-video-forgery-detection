# ASTFD V4 — Kanıtı koruyan kontrollü bölge genişletme

## Gerekçe
V3, ELA'nın güçlü olduğu plaka ve baklava videolarında precision kaybetti. V4'te ELA taban skoru korunur, ek kanıtlar yalnızca lokal destek varsa katkı sağlar. V3 yedeği `detection/proposed_v3.py` dosyasındadır. Baseline kodları değişmedi.

## Algoritma
1. ELA haritası E için A=0.8 E. Varsayılan ELA eşiği 0.30, ASTFD eşiği 0.24; bu dönüşüm, maske iyileştirmesi öncesindeki skor seviyesinde güçlü ELA kanıtını korur. Kalibrasyon farklı eşikler seçerse bu eşik eşdeğerliği geçerli olmayabilir. Son morfolojik filtre küçük bileşenleri kaldırabilir.
2. E>=0.30 olan pikseller seed. 31x31 kutu filtresiyle seed yoğunluğu rho; Q=clip(rho/0.12,0,1). Zayıf doğrudan kanıt E için L=clip((E-0.12)/0.18,0,1).
3. Destek U=0.10 C_E + 0.04 r_N N + 0.05 r_T max(C_D,C_S). C değerleri 15x15 iç ve 61x61 dış komşuluk karşıtlığı, r_T hizalama güveni ve valid maskesi; r_N=1-0.85 box(text_prior,31). Doku önceliği etkinse U, (0.5+0.5 text_prior) ile çarpılır. Text prior OCR değildir.
4. W=min(A+Q L U,1). V3 kontur tabanlı complete_regions fonksiyonuyla seed destekli panel skoru P hesaplanır; G=max(max(W,0.85 P)-A,0). G yalnızca ilave kanıttır.
5. Hareket telafili geçmişte G için üstel ortalama H ve adaptif pozitif peak skoru K hesaplanır. F=A+G clip(0.65+0.35 clip(H/0.08,0,1)+0.10 K,0,1). Geçmiş tek başına yeni pozitif yaratamaz. İlk karede veya hizalama güveni 0.35 altındaysa geçmiş sıfırlanıp mevcut kanıtla başlatılır.
6. F eşiklenir, mevcut binary mask refinement uygulanır. Ablation seçenekleri context, peak, weights, text, persistence, refine korunur. Text ablation panel completion'ı da devre dışı bırakır.

## Geliştirme deneyi
5 video çifti, stride=15, max-side=720, varsayılan eşikler. 164 orijinal + 164 manipüle örnek kare. Linux ortamında çalıştırıldı. ELA F1 (all) 9.8479%, V3 7.8396%, V4 9.8776%. Manipulated F1: ELA 14.3510%, V3 12.7163%, V4 15.0895%. Original FPR: ELA 2.1597%, V3 4.2741%, V4 3.0051%. V3 değerleri aynı stride ve boyutta önceki v3_reference deneyi; ELA sayımları birebir eşleşti. Bu sonuçlar bağımsız test değildir. V4'ün ELA'ya göre genel farkı sadece 0.0297 yüzde puan. İstatistiksel üstünlük iddiası yoktur.

## Sınırlamalar ve sonraki adım
V4 compression-anchored olduğu için ELA belirtisi olmayan manipülasyonları kaçırabilir. İstiklal ve Ortiz üzerinde bu problem devam eder; ayrı doku-koşullu residual veya düşük zamansal değişim analizi incelenmelidir. Sabit parametreler geliştirme varsayımlarıdır, validation ile seçilmedi. Önce 11 unit testi ve stride=15 tekrar deneyini Windows'ta doğrula. Daha sonra stride=5 sonuçlarını aynı ayarlardaki önceki V3 ile karşılaştır. Yeni ve görülmemiş videoları validation/test için ayır; literatür uyarlamalarının reprodüksiyon durumunu finalden önce doğrula.
