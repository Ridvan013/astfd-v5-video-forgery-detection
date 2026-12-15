"""Build the Turkish presentation deck (report/ASTFD-Net_Sunum.pptx) from the report figures and result videos."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
VID = HERE.parent / 'runs' / 'cv_ens4' / 'videos'
INK, MUTED, BLUE, ORANGE, LIGHT, WHITE = (RGBColor.from_string(c) for c in
                                          ('191919', '666666', '257DE0', 'F47230', 'EEF4FC', 'FFFFFF'))
FONT = 'Calibri'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
count = 0


def text(slide, x, y, w, h, content, size=20, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """content: a string or a list of paragraphs; a paragraph may be (string, dict of overrides)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for side in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
        setattr(frame, side, 0)
    paragraphs = content if isinstance(content, list) else [content]
    for i, item in enumerate(paragraphs):
        value, opt = item if isinstance(item, tuple) else (item, {})
        par = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        par.alignment = align
        par.space_after = Pt(opt.get('after', 8))
        run = par.add_run()
        run.text = value
        run.font.name = FONT
        run.font.size = Pt(opt.get('size', size))
        run.font.bold = opt.get('bold', bold)
        run.font.color.rgb = opt.get('color', color)
    return box


def slide(section, title, notes):
    global count
    count += 1
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.38, 9, 0.3, section.upper(), size=13, bold=True, color=BLUE)
    text(s, 0.6, 0.7, 12.1, 0.9, title, size=32, bold=True)
    text(s, 11.7, 7.0, 1.1, 0.3, str(count), size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 7.0, 8, 0.3, 'ASTFD-Net  ·  Dilan Akbulut', size=12, color=MUTED)
    s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, x, y, w, h, items, size=20):
    text(s, x, y, w, h, [('•  ' + i if not isinstance(i, tuple) else i) for i in items], size=size)


def card(s, x, y, w, h, value, label, color=BLUE):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.08
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.fill.background()
    text(s, x + 0.2, y + 0.15, w - 0.4, h * 0.55, value, size=34, bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, y + h * 0.6, w - 0.4, h * 0.35, label, size=14, color=MUTED)


def box(s, x, y, w, h, label, fill=LIGHT, color=INK, size=14, bold=False):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.1
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BLUE
    shape.line.width = Pt(1.25)
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(label.split('\n')):
        par = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        par.alignment = PP_ALIGN.CENTER
        run = par.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.color.rgb = FONT, Pt(size if i == 0 else size - 2), color
        run.font.bold = bold or i == 0
    return shape


def arrow(s, x1, y1, x2, y2):
    line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = MUTED
    line.line.width = Pt(1.75)
    end = line.line._get_or_add_ln().makeelement('{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd',
                                                 {'type': 'triangle'})
    line.line._get_or_add_ln().append(end)


def picture(s, name, x, y, w):
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), width=Inches(w))


def table(s, x, y, w, rows, widths, size=14, highlight=None, numeric=True):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows)))
    tbl = shape.table
    for c, width in enumerate(widths):
        tbl.columns[c].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if r == 0 else (LIGHT if r == highlight else WHITE)
            par = cell.text_frame.paragraphs[0]
            par.alignment = PP_ALIGN.RIGHT if numeric and c else PP_ALIGN.LEFT
            run = par.add_run()
            run.text = value
            run.font.name, run.font.size = FONT, Pt(size)
            run.font.bold = r == 0 or r == highlight
            run.font.color.rgb = WHITE if r == 0 else INK


# 1 ---------------------------------------------------------------------------------------------------------------
count += 1
s = prs.slides.add_slide(BLANK)
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.35), prs.slide_height)
band.fill.solid(); band.fill.fore_color.rgb = BLUE; band.line.fill.background()
text(s, 1.0, 1.3, 11, 0.4, 'SAYISAL GÖRÜNTÜ İŞLEME  ·  PROJE 2', size=16, bold=True, color=BLUE)
text(s, 1.0, 1.9, 11.3, 2.2, 'ASTFD-Net: Videolardaki yazı ve tabela sahteciliğinin derin öğrenme ile piksel düzeyinde tespiti',
     size=40, bold=True)
text(s, 1.0, 4.5, 11, 1.4, [('Dilan Akbulut  ·  B221202051', dict(size=22, bold=True)),
                            ('Sakarya Üniversitesi, Yazılım Mühendisliği', dict(size=18, color=MUTED)),
                            ('Doç. Dr. İbrahim Delibaşoğlu  ·  2026–2027 Güz', dict(size=18, color=MUTED))])
s.notes_slide.notes_text_frame.text = (
    'Merhaba hocam. Geçen sunumda ASTFD V5 adlı klasik yöntemimizi anlatmıştık. Üç eleştiri almıştık: sonuçlar düşük, '
    'derin öğrenme yok, çıktı videosu yok. Bu sunumda bu üç eksiği nasıl giderdiğimi anlatacağım.')

# 2 ---------------------------------------------------------------------------------------------------------------
s = slide('01 / Problem', 'Geçen sunumdaki üç eksik ve bu çalışmadaki karşılıkları',
          'Problem aynı: dedektöre yalnızca şüpheli video veriliyor, orijinali verilmiyor; her karede değiştirilen pikselleri '
          'işaretlemesi gerekiyor. Eski yöntem V5 elle ayarlanmış kurallarla karar veriyordu; doğrulamada %47 olan F1 testte '
          '%12\'ye düştü, yani kurallar genellemedi. Üç eksiğe karşılık: öğrenen bir ağ, daha yüksek sonuç ve 25 videonun '
          'tamamı için sonuç videosu.')
rows = [('Eleştiri', 'Önce (ASTFD V5)', 'Şimdi (ASTFD-Net)'),
        ('Sonuçlar düşük', 'Test F1 %12,2', 'Test F1 %55,9'),
        ('Derin öğrenme yok', 'Elle ayarlı kurallar', 'Çift akışlı evrişimli ağ'),
        ('Çıktı videosu yok', 'Yalnızca durağan görseller', '25 video için altı panelli MP4')]
table(s, 0.6, 1.9, 12.1, rows, [3.3, 4.0, 4.8], size=18, numeric=False)
bullets(s, 0.6, 4.2, 12.1, 2.5, [
    'Görev: kör (blind) piksel düzeyinde yerelleştirme. Dedektör yalnızca şüpheli videoyu görür.',
    'Orijinal video ve maske yalnızca değerlendirmede kullanılır.',
    'V5 ve 25 videoluk veri seti ekip çalışmasıdır; derin öğrenme uzantısı bu sunumun konusudur.'], size=20)

# 3 ---------------------------------------------------------------------------------------------------------------
s = slide('02 / Veri ve protokol', 'Aynı 25 video, sızıntısız değerlendirme',
          'Veri seti değişmedi: 25 üçlü. Her beşinci kareyi alıyoruz, toplam 6356 kare. Ağ veriyi ezberleyebileceği için '
          'değerlendirmeyi 5 katlı çapraz doğrulama ile yaptım: 25 video 5 gruba ayrılıyor, ağ 4 grupla eğitiliyor ve hiç '
          'görmediği 5. grubu tahmin ediyor. Böylece her video, o sahneyi hiç görmemiş bir modelle puanlanıyor. Eşik 0,5 '
          'sabit, eğitim ayarları ilk değerlendirmeden önce sabitlendi. Karşılaştırma eski rapordaki 15 test videosu '
          'üzerinde, aynı metrik koduyla.')
card(s, 0.6, 1.9, 2.8, 1.5, '25', 'video üçlüsü (orijinal, sahte, maske)')
card(s, 3.6, 1.9, 2.8, 1.5, '6 356', 'örneklenen kare (her 5. kare)')
card(s, 6.6, 1.9, 2.8, 1.5, '%1\'den az', 'sahte piksel oranı')
card(s, 9.6, 1.9, 3.1, 1.5, '5 kat', 'video düzeyinde çapraz doğrulama')
bullets(s, 0.6, 3.9, 12.1, 3, [
    'Her kat: 20 videoyla eğit, hiç görülmemiş 5 videoyu tahmin et. Her video bir kez test edilir.',
    'Bir videonun sahte hali de orijinal hali de aynı katta kalır; sahne eğitim tarafına sızmaz.',
    'Eşik 0,5 sabit; iterasyon sayısı ve öğrenme oranı ilk değerlendirmeden önce sabitlendi.',
    'Karşılaştırma: önceki rapordaki 15 test videosu, aynı metrik kodu (özgün çözünürlük, piksel sayımı).',
    'Piksel doğruluğu (accuracy) kullanılmadı: hiçbir şey işaretlemeyen bir yöntem bile %99\'u geçer.'], size=19)

# 4 ---------------------------------------------------------------------------------------------------------------
s = slide('03 / Temel yöntemler', 'Literatürden temel yöntemler ve ASTFD V5',
          'Karşılaştırdığım temel yöntemler aynı: literatürden dört fikir ve bunların varyantları. ELA, kareyi JPEG ile yeniden '
          'sıkıştırıp hata farkına bakar. STC, ardışık kareler arasındaki hareket telafili farka bakar. Noise, yerel gürültü '
          'seviyesindeki tutarsızlığa bakar. SSIM yapısal benzerliği ölçer. V5 bu kanıtları elle yazılmış ağırlıklarla '
          'birleştiriyordu. Önemli nokta: bu kanıt haritalarını atmadım, yeni ağın ikinci girişi olarak kullanıyorum.')
rows = [('Yöntem', 'Kaynak', 'Baktığı kanıt', 'Test F1'),
        ('ELA + Wavelet', 'Jeronymo ve ark., 2017', 'JPEG yeniden sıkıştırma hatası', '%11,7'),
        ('STC', 'Lin ve Tsay, 2014', 'Hareket telafili zamansal fark', '%1,7'),
        ('Noise', 'Mahdian ve Saic, 2009', 'Yerel gürültü tutarsızlığı', '%0,1'),
        ('SSIM', 'Wang ve ark., 2004', 'Kareler arası yapısal benzerlik', '%0,9'),
        ('ASTFD V5', 'Önceki ekip çalışması', 'Hepsinin elle ayarlı birleşimi', '%12,2')]
table(s, 0.6, 1.9, 12.1, rows, [2.6, 3.4, 4.4, 1.7], size=17, numeric=False)
bullets(s, 0.6, 4.9, 12.1, 2, [
    'Bu kanıt haritaları atılmadı: ELA, STC, SSIM, Noise ve Quietness yeni ağın ikinci girişidir.',
    'V5\'in birleştirilmiş skoru ağa verilmez; yalnızca karşılaştırma için tutulur.'], size=20)

# 5 ---------------------------------------------------------------------------------------------------------------
s = slide('04 / Önerilen model', 'ASTFD-Net: iki akış, her ölçekte öğrenilen geçit',
          'Model bir U-Net: kodlayıcı çözünürlüğü düşürüp anlamı çıkarır, kod çözücü tekrar büyütür. İki kodlayıcı var. '
          'Üstteki, ImageNet üzerinde önceden eğitilmiş ResNet-34; RGB kareye bakar. Alttaki, sıfırdan eğittiğim küçük bir '
          'kodlayıcı; beş adli kanıt haritasına bakar. İkisi beş farklı çözünürlükte geçitli füzyon ile birleşir. Çıkış her '
          'piksel için sahtelik olasılığıdır. Toplam 26,7 milyon parametre. Önceden eğitilmiş olan yalnızca ResNet omurgası; '
          'adli akış, füzyon, sentetik veri ve değerlendirme bu projeye özgü.')
box(s, 0.6, 2.0, 2.2, 1.0, 'RGB kare\n3 kanal')
box(s, 3.4, 2.0, 3.0, 1.0, 'ResNet-34 kodlayıcı\nImageNet ön eğitimli')
box(s, 0.6, 4.0, 2.2, 1.2, 'Adli haritalar\nELA, STC, SSIM,\nNoise, Quietness')
box(s, 3.4, 4.1, 3.0, 1.0, 'Adli kodlayıcı\nsıfırdan eğitildi')
box(s, 7.0, 3.0, 2.2, 1.1, 'Geçitli füzyon\n5 ölçekte', fill=BLUE, color=WHITE)
box(s, 9.6, 3.0, 1.6, 1.1, 'U-Net\nkod çözücü')
box(s, 11.5, 3.0, 1.3, 1.1, 'Olasılık\nharitası')
arrow(s, 2.8, 2.5, 3.4, 2.5); arrow(s, 2.8, 4.6, 3.4, 4.6)
arrow(s, 6.4, 2.5, 7.0, 3.3); arrow(s, 6.4, 4.6, 7.0, 3.8)
arrow(s, 9.2, 3.55, 9.6, 3.55); arrow(s, 11.2, 3.55, 11.5, 3.55)
bullets(s, 0.6, 5.6, 12.1, 1.3, [
    'Önceden eğitilmiş olan yalnızca ResNet-34 omurgasıdır. Adli akış, füzyon, sentetik veri ve protokol projeye özgüdür.',
    '26,7 milyon parametre; bir kat RTX 4070 dizüstü GPU\'da yaklaşık 22 dakikada eğitilir.'], size=18)

# 6 ---------------------------------------------------------------------------------------------------------------
s = slide('04 / Önerilen model', 'Geçitli füzyon: V5\'in sabit ağırlıklarının öğrenilen karşılığı',
          'Füzyon formülü: RGB özelliğine, geçit çarpı adli özellik ekleniyor. Geçit g, iki akışın birleşiminden 1x1 evrişim '
          've sigmoid ile hesaplanan 0 ile 1 arasında bir sayı; her piksel ve her kanal için ayrı. Anlamı: ağ, adli kanıta '
          'nerede güveneceğini kendisi öğreniyor. Örneğin yürüyen bir insanın üzerinde zamansal fark yüksektir ama bu '
          'sahtecilik değildir; geçit orada kapanabilir. V5\'te bu iş 0,10 çarpı ELA artı 0,04 çarpı gürültü gibi sabit '
          'sayılarla yapılıyordu. Toplama biçiminde olması, geçit kapalıyken önceden eğitilmiş özelliklerin bozulmamasını sağlar.')
text(s, 0.6, 1.9, 12.1, 1.0, 'R̃ = R + g ⊙ P(F)          g = σ( W · [R ; F] )', size=34, bold=True, color=BLUE,
     align=PP_ALIGN.CENTER)
bullets(s, 0.6, 3.2, 12.1, 3.6, [
    'R: RGB akışının özelliği.  F: adli akışın özelliği.  P ve W: 1×1 evrişim.  σ: sigmoid.',
    'g her piksel ve kanal için 0 ile 1 arasında bir değerdir: adli kanıtın ne kadar geçeceğini belirler.',
    'Ağ kanıta nerede güveneceğini öğrenir: tabelada açık, yürüyen insanların üzerinde kapalı olabilir.',
    'V5 aynı işi sabit sayılarla yapıyordu (0,10·ELA + 0,04·gürültü + …); bu sayılar 5 videoya bakılarak seçilmişti.',
    'Kayıp: ikili çapraz entropi + Dice. Dice, sahte piksellerin %1\'den az olmasından etkilenmez.'], size=19)

# 7 ---------------------------------------------------------------------------------------------------------------
s = slide('05 / Eğitim', 'Az veriyle eğitim: sentetik sahtecilik ve veri artırma',
          'En büyük risk: 25 video çok az. Üç önlem aldım. Bir: omurga önceden eğitilmiş. İki: veri artırma, yani rastgele '
          'kırpma, ölçekleme, yatay çevirme, renk oynatma. Üç: sentetik sahtecilik. Orijinal videoların üzerine rastgele '
          'yazılı tabela panelleri yerleştirip videoyu yeniden H.264 ile sıkıştıran bir üretici yazdım. Panel ya ekranda sabit '
          'duruyor ya da kamera hareketini takip ediyor. Maske bedavaya geliyor. 50 sentetik klip ürettim. Bir sentetik klip '
          'yalnızca kaynak sahnesi eğitim katındaysa kullanılıyor, yani test sahnesi sızmıyor.')
bullets(s, 0.6, 1.9, 6.2, 5, [
    'Ön eğitimli omurga: 25 videodan genel görsel özellik öğrenilemez.',
    'Kırpma 352×352; %60 olasılıkla sahte bölgenin çevresinden.',
    'Ölçek 0,7–1,3, yatay çevirme, renk kazancı ve kayması.',
    'Sentetik üretici: orijinal videoya rastgele yazılı panel yerleştirir, kamerayı takip ettirir, H.264 ile yeniden kodlar.',
    '50 sentetik klip, 5 158 kare; maske otomatik ve tam.',
    'Sentetik klip yalnızca kaynak sahnesi eğitim katındaysa kullanılır.',
    'AdamW, 2 000 iterasyon, batch 24, one-cycle öğrenme oranı.'], size=18)
picture(s, 'qualitative_25.jpg', 7.0, 2.1, 5.7)
text(s, 7.0, 4.6, 5.7, 0.6, 'Video 25: gerçek veri setinden bir örnek (F1 %99). Sentetik paneller bu tarzı taklit eder.',
     size=13, color=MUTED)

# 8 ---------------------------------------------------------------------------------------------------------------
s = slide('06 / Sonuçlar', '15 test videosunda F1: %12,2\'den %55,9\'a',
          'Ana sonuç. Aynı 15 test videosunda, aynı metrik koduyla: havuzlanmış F1 yüzde 12,2\'den 55,9\'a, videoların eşit '
          'ağırlıklı ortalaması yüzde 18,9\'dan 44,9\'a çıktı. Yanlış alarm oranı da düştü: 0,80\'den 0,32\'ye. Yani kazanç '
          'daha fazla piksel işaretleyerek gelmedi; hem precision hem recall 40 puandan fazla arttı. 25 videonun tamamında '
          'F1 yüzde 66,4. Micro: tüm pikseller tek havuzda. Macro: her video eşit ağırlıkta.')
picture(s, 'f1_comparison.png', 0.6, 1.8, 8.4)
card(s, 9.4, 1.8, 3.3, 1.25, '%55,9', 'micro F1 (V5: %12,2)')
card(s, 9.4, 3.2, 3.3, 1.25, '%44,9', 'macro F1 (V5: %18,9)')
card(s, 9.4, 4.6, 3.3, 1.25, '%0,32', 'yanlış pozitif oranı (V5: %0,80)')
text(s, 0.6, 5.5, 8.4, 1.3, ['Precision %11,8 → %58,8   ·   Recall %12,6 → %53,3   ·   IoU %6,5 → %38,8',
                              ('25 videonun tamamında: micro F1 %66,4, macro F1 %52,6.', dict(color=MUTED))], size=18)

# 9 ---------------------------------------------------------------------------------------------------------------
s = slide('06 / Sonuçlar', 'Video başına sonuç: 9 videoda daha iyi, 5 videoda V5 önde',
          'Ortalama tek başına yanıltıcı olabilir, o yüzden video video gösteriyorum. 15 test videosunun 9\'unda yeni model '
          'daha iyi, 5\'inde V5 daha iyi, biri sıfır-sıfır berabere. 17, 19, 20 ve 25 numaralı videolarda F1 yüzde 90\'ın '
          'üzerinde. Ama 4, 5 ve 22\'de model neredeyse hiçbir şey bulamıyor. Bunları kısıtlar bölümünde açıklayacağım.')
picture(s, 'per_video_f1.png', 0.6, 1.8, 9.0)
text(s, 0.6, 5.9, 12.1, 0.8, 'Ortalama kazanç büyük, ama her videoda değil: küçük ve doğal görünen düzenlemelerde model hâlâ zayıf.', size=18, color=MUTED)
bullets(s, 9.9, 1.9, 2.9, 5, [
    '9 video: ASTFD-Net önde',
    '5 video: V5 önde (3, 5, 9, 22, 24)',
    '1 video: ikisi de sıfır (4)',
    '25 videonun 8\'inde F1 %90 üzeri',
    '7 videoda F1 %7\'nin altında'], size=17)

# 10 --------------------------------------------------------------------------------------------------------------
s = slide('07 / Ablasyon', 'Hangi parça ne kazandırıyor?',
          'Kazancın nereden geldiğini görmek için dört ayrı model eğittim. Sonuç dürüstçe şöyle: dördü de klasik yöntemlerin '
          'çok üzerinde, yani asıl kazanç kararı öğrenmekten geliyor. Yalnızca adli haritaları gören ağ en yüksek micro F1\'i '
          'veriyor; bu, V5\'in çıkardığı kanıtın iyi, birleştirme kuralının zayıf olduğunu gösteriyor. Ama o model macro\'da '
          'en düşük: birkaç büyük videoda çok iyi, çoğunda kötü. Geçitli füzyon macro\'da en dengeli olan. Sentetik veri '
          'recall\'u 44\'ten 70\'e çıkarıyor ama yanlış alarmı iki katına çıkarıyor. 25 video ve tek tohumla derin modeller '
          'arasında kesin bir sıralama iddia etmiyorum. Nihai model dördünün olasılık ortalaması; bu kuralı skorlara '
          'bakmadan önce belirledim.')
rows = [('Model (15 test videosu)', 'Micro F1', 'Macro F1', 'FPR'),
        ('Yalnızca RGB akışı', '51,5', '42,2', '0,20'),
        ('Yalnızca adli akış', '57,8', '31,0', '0,38'),
        ('Geçitli füzyon (iki akış)', '45,6', '43,3', '0,42'),
        ('Geçitli füzyon + sentetik veri', '51,2', '46,6', '0,88'),
        ('ASTFD-Net (dördünün ortalaması)', '55,9', '44,9', '0,32'),
        ('ASTFD V5 (klasik)', '12,2', '18,9', '0,80')]
table(s, 0.6, 1.9, 7.4, rows, [3.9, 1.2, 1.2, 1.1], size=16, highlight=5)
bullets(s, 8.3, 1.9, 4.5, 5, [
    'Her derin model V5\'in en az 3 katı: asıl kazanç kararı öğrenmekten geliyor.',
    'Adli haritalar tek başına güçlü: V5\'in kanıtı iyi, birleştirme kuralı zayıftı.',
    'Füzyon videolar arasında en dengeli olan (macro).',
    'Sentetik veri recall\'u %44\'ten %70\'e çıkarır, yanlış alarmı iki katına çıkarır.',
    'Tek tohum, 25 video: derin modeller arasında kesin sıralama iddia edilmiyor.'], size=16)

# 11 --------------------------------------------------------------------------------------------------------------
for vid, title, note in (
        ('19', 'Demo: video 19, LIBRARY yerine GALLERY (F1 %92,7)',
         'Sonuç videosu. Üst sıra: orijinal kare (yalnızca izleyici için, dedektöre verilmiyor), dedektörün girdisi olan '
         'sahte video ve yeşille gerçek maske. Alt sıra: V5\'in maskesi, ASTFD-Net\'in maskesi ve olasılık haritası. V5 bu '
         'videoda hiçbir şey işaretlemiyor, yeni model bölgenin tamamını buluyor.'),
        ('17', 'Demo: video 17, hareketli gece sahnesi (F1 %96,9)',
         'Kamera hareket ediyor, sahne gece. V5 yanlış tabelayı işaretliyor; ASTFD-Net değiştirilen tabelayı kare kare '
         'takip ediyor.')):
    s = slide('08 / Demo', title, note)
    w = 11.6
    h = w * 898 / 2160 if vid == '19' else w * 752 / 2160
    s.shapes.add_movie(str(VID / f'{vid}_manipulated.mp4'), Inches(0.85), Inches(1.75), Inches(w), Inches(h),
                       poster_frame_image=str(FIG / f'qualitative_{vid}.jpg'), mime_type='video/mp4')
    text(s, 0.85, 1.85 + h, w, 0.5,
         'Üst: orijinal (dedektöre verilmez) · dedektör girdisi · gerçek maske.   Alt: V5 · ASTFD-Net · olasılık haritası.',
         size=14, color=MUTED)

# 13 --------------------------------------------------------------------------------------------------------------
s = slide('09 / Kısıtlar', 'Nerede başarısız: küçük ve kusursuz görünen düzenlemeler',
          'Başarısız olduğu yerleri de göstermem gerekiyor. Video 5\'te tabela yazısı çok doğal değiştirilmiş; ne V5 ne de '
          'yeni model buluyor. 2, 3, 4 ve 22 numaralı videolarda değişiklik çok küçük: klip piksellerinin binde birinden az; '
          '720 piksele küçültünce iyice kayboluyor. En doğrudan çözüm daha yüksek çözünürlükte işlemek; bellek ve süre '
          'nedeniyle denemedim. Diğer kısıtlar: veri seti küçük, her model tek tohumla eğitildi, tüm sahtecilikler benzer '
          'araçlarla üretildi; başka araçla üretilmiş sahtecilikte performans bilinmiyor.')
picture(s, 'qualitative_5.jpg', 0.6, 1.8, 7.3)
text(s, 0.6, 4.95, 7.3, 0.6, 'Video 5: LA FRUTERÍA yerine LA FARMACIA. İki yöntem de kaçırıyor (F1 %0).', size=13,
     color=MUTED)
bullets(s, 8.2, 1.8, 4.6, 5.2, [
    '2, 4, 5 ve plaka videoları hiç bulunamıyor; 3, 9 ve 22 zayıf.',
    '2, 3, 4, 22: düzenleme klip piksellerinin %0,05–0,15\'i.',
    'Çözüm adayı: daha yüksek çözünürlükte işlemek (denenmedi).',
    'Her model tek tohumla eğitildi; güven aralığı yok.',
    'Sahtecilikler benzer araçlarla üretildi; farklı araçlarda performans bilinmiyor.',
    'Video düzeyinde karar: AUC %84,6, doğruluk %80 (V5: %59,4 ve %48).'], size=16)

# 14 --------------------------------------------------------------------------------------------------------------
s = slide('10 / Çalıştırma', 'Nasıl çalıştırılır ve video nasıl üretilir?',
          'Geçen sefer sorulan soru: neden video oluşturamadınız. V5\'te maske videosu için komuta --save-masks eklemek '
          'gerekiyor; bu seçenek her yöntem için kayıpsız bir maske videosu yazar. Yeni hatta sıra şöyle: cache adli haritaları bir kez hesaplar, synth '
          'sentetik klipleri üretir, train her katı eğitir, ensemble dört modelin ortalamasını alır, evaluate metrikleri '
          'hesaplar, make_video altı panelli MP4\'ü yazar.')
code = ['# ASTFD V5: maske videosu yazdırmak için --save-masks gerekir',
        'python -m detection.run_detection detect --input manipulated/19_manip.mp4 \\',
        '        --methods astfd --save-masks',
        '',
        '# ASTFD-Net',
        'python -m deep.cache                       # adli haritaları bir kez hesapla',
        'python -m deep.synth                       # sentetik sahte klipler',
        'python -m deep.train --protocol cv --fold 0 --mode both --name cv_both',
        'python -m deep.ensemble --runs cv_rgb cv_forensic cv_both cv_syn --name cv_ens4',
        'python -m deep.evaluate --name cv_ens4     # precision, recall, F1, IoU, FPR',
        'python -m deep.make_video --name cv_ens4   # altı panelli sonuç videosu']
panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.8), Inches(12.1), Inches(4.3))
panel.adjustments[0] = 0.03
panel.fill.solid(); panel.fill.fore_color.rgb = RGBColor.from_string('1E2430'); panel.line.fill.background()
box_ = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(3.9))
for i, line in enumerate(code):
    par = box_.text_frame.paragraphs[0] if i == 0 else box_.text_frame.add_paragraph()
    run = par.add_run(); run.text = line or ' '
    run.font.name, run.font.size = 'Consolas', Pt(15)
    run.font.color.rgb = RGBColor.from_string('8FD19E' if line.startswith('#') else 'F2F2F2')
text(s, 0.6, 6.3, 12.1, 0.5, 'Sonuç videoları: runs/cv_ens4/videos/ (25 adet).  Python 3.13, PyTorch 2.7, OpenCV.', size=16,
     color=MUTED)

# 15 --------------------------------------------------------------------------------------------------------------
s = slide('11 / Sonuç', 'Ne değişti, ne öğrendik?',
          'Özet: V5\'in çıkardığı kanıt işe yarıyordu, sorun elle yazılmış birleştirme kuralıydı. Kararı öğrenen bir ağa '
          'bırakınca, test sahnesi hiç görülmeden F1 yüzde 12\'den 56\'ya çıktı ve yanlış alarm azaldı. İki akış farklı '
          'videolarda başarılı, birlikte en dengeli sonucu veriyor. Hâlâ çözülmemiş 7 video var. Gelecek iş: yüksek '
          'çözünürlük, ağa birden çok ardışık kare vermek, çoklu tohum ve bağımsız bir veri kaynağında test. Teşekkürler.')
bullets(s, 0.6, 1.9, 12.1, 4.8, [
    'V5\'in adli kanıtı bilgilendiriciydi; onu sınırlayan elle yazılmış birleştirme kuralıydı.',
    'Kararı öğrenen çift akışlı ağ: test F1 %12,2 → %55,9, yanlış pozitif %0,80 → %0,32.',
    'RGB ve adli akış farklı videolarda başarılı; birleşimleri videolar arasında en dengeli sonucu veriyor.',
    'Sentetik sahtecilik recall\'u artırır, precision\'ı düşürür.',
    'Çok küçük veya kusursuz görünen 7 düzenleme hâlâ bulunamıyor.',
    'Gelecek çalışma: yüksek çözünürlük, ardışık karelerin ağa girdi olması, çoklu tohum, bağımsız kaynaktan test verisi.'],
        size=20)

# 16 --------------------------------------------------------------------------------------------------------------
s = slide('Kaynaklar', 'Kaynaklar', 'Kullandığım temel kaynaklar.')
refs = ['Jeronymo, Borges, Coelho. Image forgery detection by semi-automatic wavelet soft-thresholding with error level analysis. Expert Systems with Applications, 2017.',
        'Lin, Tsay. A passive approach for effective detection and localization of region-level video forgery with spatio-temporal coherence analysis. Digital Investigation, 2014.',
        'Mahdian, Saic. Using noise inconsistencies for blind image forensics. Image and Vision Computing, 2009.',
        'Wang, Bovik, Sheikh, Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE TIP, 2004.',
        'He, Zhang, Ren, Sun. Deep residual learning for image recognition. CVPR, 2016.',
        'Ronneberger, Fischer, Brox. U-Net: convolutional networks for biomedical image segmentation. MICCAI, 2015.',
        'Zhou, Han, Morariu, Davis. Learning rich features for image manipulation detection. CVPR, 2018.',
        'Wu, AbdAlmageed, Natarajan. ManTra-Net. CVPR, 2019.',
        'Dwibedi, Misra, Hebert. Cut, paste and learn. ICCV, 2017.',
        'Milletari, Navab, Ahmadi. V-Net. 3DV, 2016.   ·   Loshchilov, Hutter. Decoupled weight decay regularization. ICLR, 2019.',
        'Lakshminarayanan, Pritzel, Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS, 2017.']
text(s, 0.6, 1.8, 12.1, 5, [(f'[{i}]  {r}', dict(after=5)) for i, r in enumerate(refs, 1)], size=13)

out = HERE / 'ASTFD-Net_Sunum.pptx'
prs.save(out)
print(out, count, 'slides')
