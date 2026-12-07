"""Build the final presentation (docs/PPT_Final_Kelompok15.pptx) from the report figures and results."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'docs/laporan_final/figures'
INK, MUTED, ACCENT, SOFT = RGBColor(0x1a, 0x1a, 0x1a), RGBColor(0x5a, 0x5a, 0x5a), RGBColor(0x1b, 0x6e, 0xa8), RGBColor(0xee, 0xf3, 0xf8)
PLACE = RGBColor(0xb0, 0x5a, 0x00)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]

def text(slide, x, y, w, h, lines, size=18, bold=False, color=INK, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(6)
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.name = 'Calibri'
        r.font.color.rgb = PLACE if ln.startswith('[Isi') else color
    return tb

def slide(title, sub=None):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    text(s, 0.6, 0.35, 12.1, 0.9, title, 30, True)
    if sub: text(s, 0.6, 1.1, 12.1, 0.5, sub, 16, False, MUTED)
    return s

def bullets(s, lines, x=0.6, y=1.8, w=12.1, h=5, size=20):
    text(s, x, y, w, h, ['•  ' + l for l in lines], size)

def pic(s, name, x, y, w=None, h=None):
    kw = {}
    if w: kw['width'] = Inches(w)
    if h: kw['height'] = Inches(h)
    s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)

def table(s, rows, x, y, w, col_w=None, size=15, bold_last=False):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v); p = c.text_frame.paragraphs[0]; p.font.size = Pt(size); p.font.name = 'Calibri'
            p.font.bold = (i == 0) or (bold_last and i == len(rows) - 1); p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            c.fill.solid(); c.fill.fore_color.rgb = ACCENT if i == 0 else (SOFT if i % 2 == 0 else RGBColor(255, 255, 255))
            p.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else INK
    if col_w:
        for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)

# 1 title
s = prs.slides.add_slide(blank)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = ACCENT; bg.line.fill.background()
text(s, 0.9, 2.0, 11.5, 1.8, 'Inspeksi Visual Botol PET Aquviva 700 ml', 44, True, RGBColor(255, 255, 255))
text(s, 0.9, 3.7, 11.5, 1.0, 'Pengolahan Citra Digital, Machine Learning, dan Deep Learning (MobileNetV3, DINOv2)', 22, False, RGBColor(255, 255, 255))
text(s, 0.9, 5.4, 11.5, 1.2, ['Kelompok 15, Pengolahan Citra Digital dan Visi Komputer', 'Edesius Jaty Giovanni, Alia Atikah Sana, [Isi: nama mahasiswa 3]'], 18, False, RGBColor(255, 255, 255))

# 2 masalah
s = slide('Masalah dan tujuan')
bullets(s, ['Cacat kemasan botol (penyok, label miring, label hilang) mudah dilihat mata, tetapi pemeriksaan manual lambat dan tidak konsisten.',
            'Tujuan: mengelompokkan satu foto botol ke empat kelas dan menunjukkan letak botolnya.',
            'Kelas: normal, penyok, label miring, label hilang.',
            'Wajib dibandingkan: PCD + ML, Raw + DL, PCD + DL.'])

# 3 data
s = slide('Data primer', '156 foto botol Aquviva, diambil sendiri di lingkungan UB')
table(s, [['Kelas', 'Train', 'Val', 'Test', 'Total'], ['normal', 16, 12, 13, 41], ['penyok', 15, 11, 11, 37], ['label miring', 17, 13, 12, 42], ['label hilang', 14, 11, 11, 36], ['Total', 62, 47, 47, 156]],
      0.6, 1.9, 5.6, [2.0, 0.9, 0.9, 0.9, 0.9], 16, True)
pic(s, 'samples.png', 6.5, 1.9, w=6.3)
text(s, 0.6, 4.8, 5.8, 2.2, ['Split acak per foto, berstratifikasi, 40:30:30, seed 2026.', 'Tanpa ID botol: botol yang sama dapat muncul di beberapa split.', '[Isi: lokasi, tanggal, kamera, jarak, pencahayaan]'], 15, False, MUTED)

# 4 pipeline
s = slide('Pipeline sistem', 'Tiga jalur dari foto yang sama')
pic(s, 'pipeline.png', 1.4, 1.9, w=10.5)

# 5 PCD
s = slide('Pengolahan citra: dari foto ke ROI tegak')
pic(s, 'pcd_steps.png', 1.6, 1.4, w=10.0)
bullets(s, ['Tutup botol dicari dengan mask warna HSV, lalu tepi Canny dan komponen terhubung di sekitar tutup.',
            'Sumbu botol dari PCA, citra diputar tegak dan dipotong menjadi ROI.',
            'CLAHE diuji hanya pada tahap deteksi tepi, bukan sebagai masukan classifier.'], y=5.0, h=2.2, size=18)

# 6 ML
s = slide('Fitur manual dan machine learning klasik')
bullets(s, ['64 fitur dari ROI: kepadatan tepi, profil lebar badan, ciri label (sudut, luas, tinta), tekstur GLCM, statistik keabuan.',
            'SVM (linear/RBF) dan XGBoost, bobot kelas seimbang.',
            'Hiperparameter dipilih dengan validasi silang 5-lipat pada data latih, metrik macro-F1.',
            'Hasil: SVM F1 val 0,775 dan XGBoost 0,571.'])

# 7 DL
s = slide('Deep learning: backbone beku', 'MobileNetV3-Large dan DINOv2 ViT-S/14')
bullets(s, ['MobileNetV3: bobot ImageNet beku, 960 dimensi GAP, dropout 0,2, satu lapis linear. AdamW, 20 epoch.',
            'DINOv2 (facebook/dinov2-small): class token 384 dimensi, regresi logistik. Konfigurasi utama ditetapkan sebelum eksperimen.',
            'Masukan 224x224 letterbox: foto utuh (Raw) atau ROI (PCD).',
            'Augmentasi 5 salinan per foto latih, seluruh salinan satu foto berada di lipatan yang sama.',
            'Seleksi hanya dari validasi silang data latih. Validasi dan test tidak dipakai menyetel.'], size=19)

# 8 hasil val
s = slide('Hasil pada data validasi (47 foto)')
table(s, [['Eksperimen', 'Metode', 'Acc.', 'Prec.', 'Rec.', 'F1'],
          ['PCD + ML', 'SVM', '0,766', '0,784', '0,770', '0,775'], ['PCD + ML', 'XGBoost', '0,553', '0,594', '0,557', '0,571'],
          ['Raw + DL', 'MobileNetV3', '0,787', '0,829', '0,789', '0,788'], ['PCD + DL', 'MobileNetV3', '0,915', '0,925', '0,914', '0,918'],
          ['Raw + DL', 'DINOv2', '0,830', '0,852', '0,834', '0,841'], ['PCD + DL', 'DINOv2', '0,957', '0,962', '0,958', '0,959']],
      0.6, 1.7, 7.6, [1.5, 1.7, 1.1, 1.1, 1.1, 1.1], 15, True)
pic(s, 'val_f1.png', 8.5, 1.7, w=4.4)
text(s, 0.6, 5.0, 12, 1.8, ['Satu foto = sekitar 2,1 poin akurasi. Selisih 2-3 foto antar model belum cukup untuk menyatakan satu model pasti lebih baik.'], 16, False, MUTED)

# 9 hasil test
s = slide('Hasil pada data uji (47 foto)', 'Dievaluasi sekali setelah konfigurasi dikunci. Eksploratif.')
table(s, [['Eksperimen', 'Metode', 'Acc.', 'Prec.', 'Rec.', 'F1'],
          ['PCD + ML', 'SVM', '0,617', '0,650', '0,628', '0,619'], ['PCD + ML', 'XGBoost', '0,617', '0,668', '0,628', '0,632'],
          ['Raw + DL', 'MobileNetV3', '0,745', '0,772', '0,756', '0,751'], ['PCD + DL', 'MobileNetV3', '0,809', '0,846', '0,816', '0,805'],
          ['Raw + DL', 'DINOv2', '-', '-', '-', 'belum diuji'], ['PCD + DL', 'DINOv2', '-', '-', '-', 'belum diuji']],
      0.6, 1.8, 8.4, [1.6, 1.8, 1.2, 1.2, 1.2, 1.4], 15)
bullets(s, ['DINOv2 dipilih sebagai model utama dari CV dan validasi, tetapi masih perlu diuji pada data uji.',
            'Test sudah beberapa kali dianalisis pada pengembangan dan merupakan resplit foto lama: bukan estimasi independen.'], y=5.0, h=2.2, size=17)

# 10 PCD effect
s = slide('Pengaruh PCD', 'ΔF1 = F1(PCD) - F1(Raw)')
table(s, [['Model', 'Val Raw', 'Val PCD', 'ΔF1 val', 'ΔF1 test'], ['MobileNetV3', '0,788', '0,918', '+0,130', '+0,054'], ['DINOv2', '0,841', '0,959', '+0,118', 'belum diuji']],
      0.6, 1.9, 8.0, [2.4, 1.4, 1.4, 1.4, 1.4], 17)
bullets(s, ['Arah dampak sama pada kedua model dan kedua split, tetapi menyusut pada test.',
            'Dugaan: ROI membuat botol tegak dan memenuhi bingkai, sehingga penyok dan letak label jatuh pada posisi tetap. Belum diuji dengan ablasi yang mengisolasi faktor.',
            'Pada 54 foto botol lain (model sebelum data digabung), ROI tidak lebih baik dari foto utuh, tetapi selang kepercayaan saling tumpang tindih.'], y=3.7, h=3.4, size=18)

# 11 CLAHE
s = slide('Ablasi CLAHE sebelum deteksi tepi', 'IoU kotak botol terhadap 71 anotasi manual (train dan val)')
table(s, [['Varian', 'IoU rata-rata', 'IoU ≥ 0,75', 'Sumbu ketemu'], ['Tanpa CLAHE', '0,792', '80%', '93%'], ['CLAHE clip 1', '0,806', '87%', '90%'], ['CLAHE clip 2', '0,807', '90%', '87%'], ['CLAHE clip 4', '0,743', '72%', '87%']],
      0.6, 1.9, 7.2, [2.4, 1.6, 1.6, 1.6], 16)
bullets(s, ['IoU naik, tetapi lebih banyak foto jatuh ke kotak cadangan.',
            'Pada test: SVM 0,619 ke 0,630, XGBoost 0,632 ke 0,684, PCD+DL frozen 0,805 ke 0,794, partial 0,827 ke 0,848.',
            'Kesimpulan: tidak konsisten. Model final tidak memakai CLAHE.'], y=4.4, h=2.8, size=18)

# 12 error
s = slide('Analisis keberhasilan dan kegagalan')
pic(s, 'cm_mobilenet_pcd_val.png', 0.6, 1.5, w=4.5); pic(s, 'cm_dino_pcd_val.png', 5.3, 1.5, w=4.5)
bullets(s, ['DINOv2 PCD: 2 salah dari 47.', 'Raw: normal dan label miring tertukar.', 'ROI gagal pada normal01: kotak jatuh di dasar botol.'], x=10.0, y=1.7, w=3.1, h=4.5, size=16)

# 13 demo
s = slide('Demo web', 'Unggah foto, lihat kotak botol dan kelas dari enam model')
pic(s, 'demo_screenshot.png', 0.6, 1.7, w=8.2)
bullets(s, ['FastAPI di Hugging Face Space, frontend statis di Vercel.', 'Foto tidak disimpan.', 'HTTP, CLI, dan prediksi tersimpan cocok pada 282 prediksi validasi.', '[Isi: tautan demo publik]'], x=9.1, y=1.7, w=3.9, h=5, size=16)

# 14 kontribusi
s = slide('Kontribusi anggota')
table(s, [['Anggota', 'Kontribusi'], ['Mahasiswa 1', '[Isi: kontribusi aktual]'], ['Mahasiswa 2', '[Isi: kontribusi aktual]'], ['Mahasiswa 3', '[Isi: kontribusi aktual]']], 0.6, 1.9, 12.1, [3.0, 9.1], 18)

# 15 kesimpulan
s = slide('Kesimpulan dan keterbatasan')
bullets(s, ['ROI berbasis tutup meningkatkan F1 model deep learning dibanding foto utuh pada validasi (0,788 ke 0,918; 0,841 ke 0,959) dan uji (0,751 ke 0,805).',
            'Deep learning backbone beku mengungguli SVM dan XGBoost dengan 64 fitur manual.',
            'DINOv2 PCD adalah model utama, MobileNetV3 pembanding. DINOv2 belum diuji pada data uji.',
            'CLAHE menaikkan IoU kotak tetapi tidak konsisten memperbaiki klasifikasi.',
            'Keterbatasan: 156 foto, tanpa ID botol, test bukan estimasi independen. Langkah berikut: foto botol fisik baru untuk uji akhir.'], size=19)

out = ROOT / 'docs/PPT_Final_Kelompok15.pptx'; prs.save(out); print(out, len(prs.slides.__iter__.__self__._sldIdLst), 'slides')
