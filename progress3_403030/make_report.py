"""Build a report directly from saved metrics, without selecting on test."""
from pathlib import Path
import pandas as pd
from common import load_json

def markdown_table(frame):
    def val(x):
        if isinstance(x,float):return f'{x:.4f}'
        return str(x)
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(val,row))+' |' for row in frame.itertuples(index=False,name=None))

def make_report(output):
    out=Path(output);comparison=out/'comparison.csv'
    if not comparison.exists():return
    table=pd.read_csv(comparison)
    cfg=load_json(out/'dl_selected_config.json') if (out/'dl_selected_config.json').exists() else None
    parts=['# Progress3 v3.3 — split 40:30:30 dan augmentasi\n',
        'Eksperimen lanjutan pada pembagian ulang foto yang sama (40 train, 31 validation, 31 test). '
        'Test sudah pernah dilihat untuk diagnosis; hasil test berikut bersifat eksploratif dan bukan estimasi peningkatan independen. '
        'Label tetap; split dibuat ulang sesuai rasio 40:30:30. Identitas botol fisik belum tersedia.\n',
        '## Seluruh hasil\n',markdown_table(table),
        '\nAccuracy dan macro-F1 berbeda. Satu foto test setara 3.23 poin persentase accuracy. Jangan menganggap skor validation sebagai akurasi deployment.\n']
    if cfg:
        parts.extend(['## Seleksi DL dari train CV\n',
            f"Strategi pasangan yang dipilih: **{cfg['selected_strategy']}**. Pasangan utama: {', '.join(cfg['selected_models'])}.\n",
            'Pemilihan mengikuti mean macro-F1 TRAIN CV raw/PCD, bukan skor validation atau test. '
            'Seluruh strategi tetap disimpan, termasuk partial fine-tuning yang bisa memiliki skor test lebih tinggi. '
            'Skor CV adalah kriteria seleksi; ini bukan nested CV.\n'])
    if (out/'baseline_comparison.csv').exists():
        parts.extend(['## Perbandingan dengan baseline v3 pada test lama\n',
            markdown_table(pd.read_csv(out/'baseline_comparison.csv')),
            '\nVarian partial ditampilkan untuk transparansi; skor test tertinggi tidak menggantikan pilihan pasangan dari CV. '
            'Perubahan v3 ke v3.1 mencakup beberapa bagian pipeline sekaligus, sehingga tabel ini tidak mengisolasi efek satu perbaikan.\n'])
    for split in ['train','val']:
        vp=out/'vision_audit'/split/f'{split}_vision_audit.csv'
        if vp.exists():
            d=pd.read_csv(vp);has=d[d.class_name!='label_hilang'];absent=d[d.class_name=='label_hilang']
            parts.extend([f'## Audit semantik {split}\n',
                f"Proposal ROI: {int(d.roi_found.sum())}/{len(d)}. Label ditemukan pada foto berlabel: {int(has.label_found.sum())}/{len(has)}; "
                f"sudut tersedia: {int(has.label_angle_valid.sum())}/{len(has)}. False detection pada kelas label hilang: {int(absent.label_found.sum())}/{len(absent)}. "
                'Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.\n'])
    for name,title in [('ml_cv_summary.csv','ML train-only selection CV'),('dl_cv_summary.csv','DL train-only selection CV')]:
        if (out/name).exists():parts.extend([f'## {title}\n',markdown_table(pd.read_csv(out/name)),'\n'])
    parts.extend(['## Perubahan yang benar-benar dijalankan\n',
        '- ROI cap-anchored dari citra saja, rotasi saat sumbu ditemukan, tinggi kanonik 512; fallback dan kegagalan tetap ditandai.\n'
        '- Deteksi kertas label dibatasi outline botol dan didukung tinta dengan kontras lokal; pantulan background berwarna tidak otomatis dianggap tinta.\n'
        '- Profil lebar dinormalisasi tinggi botol. Normal reference, imputer, scaler dipasang ulang di setiap fold train.\n'
        '- GLCM d dipilih per model dari kandidat CLI. ML menggunakan 5-fold; DL default 3-fold karena biaya fine-tuning.\n'
        '- DL melatih head 20 epoch; partial kemudian melatih 2 block terakhir 8 epoch. BN running statistics dibekukan; perubahan tensor backbone diverifikasi.\n'
        '- Augmentasi brightness/contrast, rotasi/translasi kecil, Gaussian noise dan blur ringan hanya pada parent TRAIN fold. Default 5 view tambahan per foto, total 240 views dari 40 foto primer. Validation/test tetap original. Tidak ada deformasi elastis atau rotasi label terpisah.\n',
        '## Pemeriksaan kualitas dan keterbatasan\n',
        'Lihat `verification.json` untuk kesetaraan seluruh prediksi validation setelah reload dan audit pemisahan parent CV. '
        'Lihat `backbone_update_*_final.json` untuk bukti bobot backbone berubah dan BN running statistics tidak berubah. '
        'Lihat `vision_audit/` untuk proposal ROI dan overlay mask label. Proposal ditemukan tidak sama dengan bounding box benar menurut anotasi manusia.\n',
        'Pengukuran sudut sekarang tersedia, tetapi MAE sudut dan IoU ROI terhadap anotasi manual belum diukur. '
        '`manual_geometry_annotations_template.csv` dan `evaluate_annotations.py` disediakan untuk evaluasi itu; tidak ada ground truth geometri yang direkayasa. '
        'Heuristik ini bergantung pada cap biru dan karakter label Aquviva; botol atau desain lain perlu divalidasi ulang.\n',
        'Grad-CAM berada di `importance/`; peta ini beresolusi rendah dan tidak membuktikan ketergantungan kausal pada background. '
        'Permutation importance hanya pada 31 validation dan sensitif terhadap korelasi fitur. '
        'Pengumpulan botol independen dan kondisi pengambilan yang seimbang masih diperlukan; kode tidak dapat menciptakan sampel primer baru.\n'])
    (out/'RESULTS_REPORT.md').write_text('\n'.join(parts)+'\n')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();make_report(a.output)
