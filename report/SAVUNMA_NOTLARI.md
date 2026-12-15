# ASTFD-Net savunma notları

Sunumdan önce bunu bir kez baştan sona oku, sonra slaytların konuşmacı notlarıyla bir kez prova yap. Hoca "her detayı açıklayabilmelisiniz" dediği için buradaki her maddeyi kendi cümlelerinle anlatabilmen yeterli.

## 1. Bir dakikalık özet

Görev: bir videoda değiştirilmiş yazı veya tabelayı, orijinal video elimizde olmadan, piksel piksel bulmak.

Eski yöntem ASTFD V5, kareden beş çeşit "adli kanıt haritası" çıkarıp bunları elle yazılmış ağırlıklarla birleştiriyordu. 15 test videosunda F1 %12,2 idi.

Yeni yöntem ASTFD-Net aynı kanıt haritalarını kullanıyor ama nasıl birleştirileceğini bir sinir ağı öğreniyor. Ağın iki girişi var: videonun RGB karesi ve beş kanıt haritası. Aynı 15 test videosunda F1 %55,9, yanlış alarm oranı %0,80'den %0,32'ye düştü.

## 2. Ezberlemen gereken sayılar

| Ne | ASTFD V5 | ASTFD-Net |
|---|---|---|
| Micro F1 (15 test videosu) | %12,2 | %55,9 |
| Macro F1 (15 test videosu) | %18,9 | %44,9 |
| Precision | %11,8 | %58,8 |
| Recall | %12,6 | %53,3 |
| IoU | %6,5 | %38,8 |
| Yanlış pozitif oranı (FPR) | %0,80 | %0,32 |
| Video düzeyinde AUC | %59,4 | %84,6 |

- 25 videonun tamamında: micro F1 %66,4, macro F1 %52,6.
- 15 test videosunun 9'unda ASTFD-Net, 5'inde V5 daha iyi (3, 5, 9, 22, 24), video 4'te ikisi de sıfır.
- 25 videonun 8'inde F1 %90'ın üzerinde; 7'sinde %7'nin altında.
- Ağ 26,7 milyon parametre. Bir kat yaklaşık 22 dakikada eğitiliyor (RTX 4070 dizüstü GPU).
- Veri: 25 video üçlüsü, her 5. kare, toplam 6 356 kare; 2 825'inde sahte piksel var.

## 3. Terimler, sade anlatımla

**Kör (blind) tespit.** Dedektöre yalnızca şüpheli video verilir. Orijinal video ve maske yalnızca sonucu puanlamak için kullanılır. Sonuç videolarındaki "Original" paneli izleyici içindir; model onu görmez.

**Precision.** İşaretlediğim piksellerin yüzde kaçı gerçekten sahte. **Recall.** Sahte piksellerin yüzde kaçını buldum. **F1.** İkisinin harmonik ortalaması. **IoU.** Tahmin ile gerçek maskenin kesişimi bölü birleşimi. **FPR.** Temiz piksellerin yüzde kaçını yanlışlıkla işaretledim.

**Micro ve macro.** Micro: bütün videoların pikselleri tek havuzda toplanır, büyük (4K) videolar daha çok ağırlık alır. Macro: her video için ayrı F1 hesaplanır, sonra ortalaması alınır; her video eşit ağırlıktadır. Video 10 tek başına test piksellerinin yaklaşık %30'unu oluşturuyor, bu yüzden iki sayı farklı çıkıyor.

**Neden accuracy değil?** Sahte pikseller tüm piksellerin %1'inden az. Hiçbir şey işaretlemeyen bir yöntem bile %99 accuracy alır. O yüzden accuracy bu problemde anlamsız; F1 ve IoU kullanılır.

**Beş kanıt haritası (V5'ten aynen alındı).**
- ELA: kareyi JPEG ile yeniden sıkıştır, hata farkına bak. Sonradan yapıştırılan bölge farklı hata verir.
- STC: bir önceki kareyi kamera hareketine göre hizala, farkını al. Yapıştırılan bölge zaman içinde farklı davranır.
- SSIM: hizalanmış iki kare arasındaki yapısal benzerlik.
- Noise: yerel gürültü seviyesinin çevresinden farkı.
- Quietness: çevresine göre olağandışı az değişen bölgeler (V5'in özgün katkısıydı).

**ResNet-34.** 34 katmanlı evrişimli ağ. "Artık bağlantı" (shortcut) sayesinde derin ağ rahat eğitilir. ImageNet'te (1,2 milyon fotoğraf) önceden eğitilmiş ağırlıklarla başlıyoruz, çünkü 25 videodan kenar, doku gibi genel özellikler öğrenilemez. Buna transfer öğrenme denir.

**U-Net.** Kodlayıcı görüntüyü küçültüp anlamını çıkarır, kod çözücü tekrar büyütür. Atlama bağlantıları (skip connection) kodlayıcıdaki ince detayı kod çözücüye taşır, böylece maskenin kenarları keskin kalır.

**Geçitli füzyon.** `R̃ = R + g ⊙ P(F)`, `g = sigmoid(W · [R ; F])`. R RGB özelliği, F adli özellik. g, 0 ile 1 arasında bir sayı; her piksel ve kanal için ayrı hesaplanır. g 1'e yakınsa adli kanıt geçer, 0'a yakınsa geçmez. Yani ağ kanıta nerede güveneceğini kendisi öğrenir. V5'te bu iş sabit sayılarla yapılıyordu. Beş farklı çözünürlükte (1/2, 1/4, 1/8, 1/16, 1/32) uygulanır.

**Kayıp fonksiyonu.** İkili çapraz entropi (BCE) + Dice. BCE her pikseli ayrı ayrı cezalandırır; sahte piksel çok az olduğu için tek başına arka plana kayar. Dice doğrudan örtüşmeyi ölçer, sınıf dengesizliğinden etkilenmez.

**AdamW, one-cycle, AMP.** AdamW optimizasyon algoritması (ağırlık çürümesi 1e-4). One-cycle: öğrenme oranı önce yükselir, sonra düşer. Yeni katmanlarda 5e-4, önceden eğitilmiş omurgada 1e-4 (bozulmasın diye daha düşük). AMP: yarı hassasiyetle hesap, GPU belleği ve hız için.

**Veri artırma.** 352×352 rastgele kırpma (%60 olasılıkla sahte bölgenin çevresinden), 0,7–1,3 ölçekleme, yatay çevirme, renk oynatma.

**Sentetik veri.** Orijinal videoların üzerine rastgele yazılı panel yerleştiren, paneli kamerayla birlikte hareket ettiren ve videoyu H.264 ile yeniden sıkıştıran bir üretici. 50 klip, 5 158 kare. Maske otomatik çıkar.

**5 katlı çapraz doğrulama.** 25 video 5 gruba bölünür. Ağ 4 grupla (20 video) eğitilir, hiç görmediği 5 videoyu tahmin eder. Bu 5 kez tekrarlanır; her video tam bir kez, onu hiç görmemiş bir modelle test edilir. Bir videonun sahte ve orijinal hali aynı grupta kalır.

**Topluluk (ensemble).** Nihai model dört ağın olasılık haritalarının ortalaması: yalnız RGB, yalnız adli, geçitli füzyon, geçitli füzyon + sentetik veri.

**TTA.** Test sırasında kare bir de yatay çevrilmiş haliyle verilir, iki tahminin ortalaması alınır.

## 4. Beklenen sorular ve cevaplar

**"Neden video oluşturamadınız?"**
V5'te maske videosu yazdırmak için komuta `--save-masks` eklemek gerekiyor:
`python -m detection.run_detection detect --input manipulated/19_manip.mp4 --methods astfd --save-masks`
Yeni hatta 25 videonun tamamı için altı panelli sonuç videosu üretiliyor: `python -m deep.make_video --name cv_ens4`. Videolar `runs/cv_ens4/videos/` klasöründe.

**"Derin öğrenme kullandınız mı? Hazır model mi aldınız?"**
Evet, derin öğrenme kullandım. Hazır olan tek şey ResNet-34 omurgasının ImageNet ağırlıkları. İkinci (adli) kodlayıcı, geçitli füzyon, kod çözücü, sentetik veri üretici, eğitim ve değerlendirme bu proje için yazıldı ve bu veriyle eğitildi. Hazır bir sahtecilik tespit modeli kullanılmadı.

**"Özgün katkınız ne?"**
(1) Klasik adli kanıt haritalarını ikinci akış olarak alan ve her ölçekte öğrenilen bir geçitle birleştiren ağ. (2) Kamera hareketini takip eden sentetik tabela sahteciliği üretici. (3) Sahne sızıntısı olmayan 5 katlı değerlendirme ve ablasyon.

**"Üç temel yöntem hangileri?"**
Literatürden: ELA + Wavelet (Jeronymo 2017), STC (Lin ve Tsay 2014), Noise (Mahdian ve Saic 2009), SSIM (Wang 2004). Ayrıca STC-Bidir, Fusion ve V5 ile de karşılaştırdım. Toplam yedi karşılaştırma yöntemi.

**"Test verisini eğitimde kullandınız mı? Ezber olmasın?"**
Hayır. Her video, o videoyu ve ondan üretilen sentetik klipleri hiç görmemiş bir modelle puanlandı. Eşik 0,5 sabit; test verisinde hiçbir ayar yapılmadı. Ek kontrol olarak ağı eski bölünmeyle de eğittim (10 video eğitim, 15 video test): micro F1 %57,4. Yani sonuç çapraz doğrulamaya bağlı değil.

**"Temel yöntemleri de aynı şekilde mi değerlendirdiniz?"**
Aynı 15 video, aynı kareler, aynı metrik kodu. Tek fark: temel yöntemlerin eşikleri 5 doğrulama videosunda ayarlanmış, yeniden eğitilmediler (zaten öğrenen parametreleri yok). Bunu raporda açıkça yazdım.

**"%56 hâlâ düşük değil mi?"**
Piksel düzeyinde, kör ve çok küçük bölgeler için bu zor bir görev; yine de V5'in 4,6 katı. Ortalamayı düşüren 7 video var: değişiklik ya çok küçük (klip piksellerinin %0,05–0,15'i) ya da çok doğal. 8 videoda F1 %90'ın üzerinde. En doğrudan iyileştirme yüksek çözünürlükte işlemek; bellek ve süre yüzünden denemedim.

**"Neden dört modelin ortalaması? En iyisini seçseydiniz?"**
Test verisinde en iyi görüneni seçmek test verisine göre ayar yapmak olurdu. O yüzden "eğitilen dört modelin hepsinin ortalaması" kuralını skorlara bakmadan önce koydum. Ortalama, modellerin farklı videolarda başarılı olmasından yararlanıyor.

**"Füzyon tek akıştan daha mı iyi?"**
Dürüst cevap: macro F1'de evet (43,3'e karşı 42,2 ve 31,0), micro F1'de hayır. Micro birkaç büyük videoya bağlı. 25 video ve tek eğitimle derin modeller arasında kesin sıralama iddia etmiyorum. Kesin olan: dört derin modelin hepsi klasik yöntemlerin en az 3 katı.

**"Yalnızca adli haritalarla eğitilen ağ neden bu kadar iyi?"**
Bu, V5'in çıkardığı kanıtın bilgi taşıdığını, zayıf olanın elle yazılmış birleştirme kuralı olduğunu gösteriyor. Ama o model macro'da en düşük: birkaç büyük videoda çok iyi, çoğunda kötü.

**"Sentetik veri işe yaradı mı?"**
Recall %44'ten %70'e çıktı, daha önce kaçan sahtecilikler bulundu (video 9: %7 → %63). Bedeli: yanlış alarm iki katına çıktı (%0,42 → %0,88), çünkü gerçek temiz tabelalar sentetik panellere benziyor.

**"V5 bazı videolarda neden daha iyi?"**
Beş videoda V5 önde (3, 5, 9, 22, 24). Nedenini kesin olarak ölçmedim; 22'de değişiklik çok küçük (klip piksellerinin %0,13'ü) ve ağ onu kaçırıyor. Video 9'da sentetik veriyle eğitilen model buluyor ama diğer üçü bulamadığı için ortalama eşiğin altında kalıyor.

**"Video sahte mi değil mi, onu söyleyebiliyor mu?"**
50 klipte (25 sahte, 25 orijinal) AUC %84,6, doğruluk %80 (50 klibin 40'ı). V5'te %59,4 ve %48. Otomatik karar için hâlâ yeterince güvenilir değil.

**"Kaç epoch eğittiniz?"**
Epoch yerine iterasyon sayıyorum: 2 000 iterasyon, batch 24, yani kat başına 48 000 kırpma. Bu sayı ilk değerlendirmeden önce sabitlendi.

**"Neden 720 piksele küçültüyorsunuz?"**
V5 protokolü böyleydi; karşılaştırma adil olsun ve 8 GB GPU'ya sığsın diye korudum. Metrikler yine özgün çözünürlükte hesaplanıyor.

## 5. Açıkça söylemen gereken kısıtlar

- 2, 4, 5 ve plaka videoları hiç bulunamıyor; 3, 9 ve 22 zayıf.
- Her model tek rastgele tohumla eğitildi; güven aralığı yok.
- Bütün sahtecilikler ekip tarafından benzer araçlarla üretildi; başka araçlarla üretilmiş sahtecilikte performans bilinmiyor.
- Sentetik veri gerçek tabelalarda yanlış alarmı artırıyor.
- V5 ve veri seti ekip çalışması; derin öğrenme uzantısı sonradan eklendi.

## 6. Dosyalar

- Rapor: `report/main.pdf` (kaynağı `report/main.tex`)
- Sunum: `report/ASTFD-Net_Sunum.pptx` (her slaytta konuşmacı notu var; 11 ve 12. slaytlarda video gömülü)
- Sonuç videoları: `runs/cv_ens4/videos/` (25 adet)
- Kod: `deep/` klasörü (`model.py` ağ, `train.py` eğitim, `synth.py` sentetik veri, `evaluate.py` metrikler, `make_video.py` video)
