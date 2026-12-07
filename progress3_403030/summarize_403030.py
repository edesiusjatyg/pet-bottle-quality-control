"""Combine both completed experiments without changing any selected model."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_json,save_json

def md(frame):
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.4f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))

def build(data,primary,heads,out):
    data,primary,heads,out=map(Path,[data,primary,heads,out]);out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(primary/'comparison.csv').assign(experiment='primary')
    b=pd.read_csv(heads/'comparison.csv').assign(experiment='head_comparison')
    combined=pd.concat([a,b],ignore_index=True);combined.to_csv(out/'all_results.csv',index=False)
    test=combined[combined.split=='test'].copy();test.to_csv(out/'test_results.csv',index=False)
    config=load_json(heads/'selected_config.json');dl=load_json(primary/'dl_selected_config.json')
    metadata=pd.read_csv(data/'metadata.csv');counts=metadata.groupby(['split','class_name']).size().unstack(fill_value=0)
    counts.to_csv(out/'class_counts.csv')
    aug=pd.read_csv(heads/'raw_train_augmentation_lineage.csv')
    aug_summary={'train_originals':int(metadata.split.eq('train').sum()),'total_train_views':len(aug),
        'additional_augmented_views':int((aug.augmentation_index>0).sum()),
        'views_with_noise':int((aug.noise_std_0_255>0).sum()),'views_with_blur':int((aug.blur_radius_px>0).sum()),
        'max_noise_std_0_255':float(aug.noise_std_0_255.max()),'max_blur_radius':float(aug.blur_radius_px.max()),
        'validation_test_augmented':False}
    save_json(out/'augmentation_summary.json',aug_summary)
    selected={'primary_dl_strategy':dl['selected_strategy'],'primary_dl_models':dl['selected_models'],
        'classifier_family':config['selected_family'],'classifier_models':config['selected_models'],
        'selection_changed_after_test':False}
    save_json(out/'selected_models.json',selected)
    # Check common linear controls across the two independent training scripts.
    control=[]
    for branch in ['raw','pcd']:
        for split in ['train','val','test']:
            old=pd.read_csv(primary/f'dl_{branch}_frozen_lr003_{split}_predictions.csv')
            new=pd.read_csv(heads/f'head_linear_{branch}_{split}_predictions.csv')
            match=old.image_id.tolist()==new.image_id.tolist() and np.array_equal(old.predicted_label,new.predicted_label)
            if not match:raise ValueError('Independent linear control predictions differ')
            control.append({'branch':branch,'split':split,'n':len(old),'exact_match':True})
    save_json(out/'linear_control_equivalence.json',{'checks':control,'predictions_matched':sum(x['n'] for x in control)})
    for name,paths in [('primary',[primary/'raw_augmentation_lineage.csv',primary/'pcd_augmentation_lineage.csv']),
                       ('heads',[heads/'raw_train_augmentation_lineage.csv',heads/'pcd_train_augmentation_lineage.csv'])]:
        p,q=map(pd.read_csv,paths)
        pd.testing.assert_frame_equal(p,q)
    # All named aggregate results have only 31 original test images.
    if not test.empty and not (test.n==31).all():raise ValueError('Unexpected test size')
    if not test.empty:
        plot=test.sort_values('macro_f1')
        fig,ax=plt.subplots(figsize=(10,7))
        ax.barh(plot.model,plot.macro_f1,color=['#2b6f9d' if e=='primary' else '#c87932' for e in plot.experiment])
        ax.set(xlim=(0,1),xlabel='Macro-F1',title='40:30:30 resplit — exploratory test (31 original photos)')
        for i,v in enumerate(plot.macro_f1):ax.text(v+.008,i,f'{v:.3f}',va='center',fontsize=8)
        fig.tight_layout();fig.savefig(out/'test_comparison.png',dpi=150);plt.close(fig)
    prior=pd.read_csv(data/'prior_to_new_split_counts.csv')
    prior_test={str(row.iloc[0]):int(row['test']) for _,row in prior.iterrows()}
    head_plan=load_json(heads/'search_plan.json');copies=head_plan['augmentation_copies']
    report=['# Progress3 v3.3 — split 40:30:30 dan augmentasi\n',
        'Pembagian ulang random stratified per foto, seed 2026: **40 train, 31 validation, 31 test** dari 102 foto yang sama. Label dan byte citra disiapkan tetap; keanggotaan split berubah. Nomor foto bukan ID botol fisik.\n',
        '## Distribusi kelas\n',md(counts.reset_index()),
        '\n## Augmentasi train\n',
        f"40 foto primer + {copies} augmentasi/foto = **{len(aug)} training views**, bukan {len(aug)} foto atau botol independen. "
        f"{aug_summary['views_with_noise']} views memiliki Gaussian noise dan {aug_summary['views_with_blur']} memiliki blur. "
        'Rotasi ±6°, translasi ±2%, brightness 0.85–1.15, contrast 0.90–1.10, noise σ 1–6 pada skala RGB 0–255 (probabilitas 0.6), Gaussian blur radius 0.1–0.7 (probabilitas 0.5). Original selalu dipertahankan. Validation/test tidak diaugmentasi.\n',
        'Untuk CV, hanya augmentasi parent pada fold fit yang digunakan. Setiap original heldout dinilai sekali per seed. Raw/PCD menerima parameter augmentasi yang sama. ML klasik memakai 40 original tanpa augmentasi; perbandingan ML vs DL mencakup perbedaan pipeline ini.\n',
        '## Hasil test lengkap\n',md(test[['experiment','model','n','accuracy','macro_f1']]),
        '\n![Exploratory test comparison](test_comparison.png)\n',
        '## Seleksi sebelum test\n',
        f"Eksperimen utama memilih strategi DL **{dl['selected_strategy']}** dari mean paired train CV. "
        f"Perbandingan classifier memilih family **{config['selected_family']}**. Semua checkpoint kandidat tetap disimpan. "
        'Skor test tertinggi tidak menggantikan keputusan CV.\n',
        'CV ML klasik: 5-fold pada 40 original. CV frozen/partial DL utama: 3-fold. Perbandingan head linear/native/RBF: 5-fold × seed 2026/42/7 pada parent yang sama. CV dipakai untuk tuning, bukan nested CV. Fold yang tumpang tindih bukan sampel independen dan SD bukan confidence interval.\n',
        '## Interpretasi yang diperbolehkan\n',
        'Angka versi 60:20:20 dan 40:30:30 tidak boleh dipakai sebagai efek kausal perubahan split atau augmentasi: jumlah original train, isi validation/test dan augmentasi berubah bersamaan. Total views yang hampir sama juga tidak menggantikan jumlah foto primer yang lebih sedikit.\n',
        f"Semua 102 foto pernah dipakai dalam eksperimen sebelumnya. Pada split baru, 31 test terdiri atas {prior_test.get('train',0)} foto yang dahulu train, {prior_test.get('val',0)} yang dahulu validation, dan {prior_test.get('test',0)} yang dahulu test. Model baru dilatih ulang dari bobot ImageNet dan parent train baru, tanpa overlap foto dalam split saat ini, tetapi test baru ini bukan evaluasi independen dari seluruh pengembangan metode. Identitas botol fisik belum diketahui.\n",
        '## Keanggotaan split lama ke baru\n',md(prior),
        '\n## Verifikasi dan file\n',
        'Lihat results/verification.json (8 model utama), results_head_comparison/verification.json (6 classifier), serta lineage CSV. '
        'Kontrol linear dari dua script mereproduksi prediksi identik pada seluruh 102 foto × 2 cabang. CNN backbone dan retained projection bersumber dari pretrained ImageNet asli. Tidak ada custom MLP baru.\n',
        'Seluruh run ini memakai CPU. Script dan notebook mendukung rerun CUDA; hasil CUDA belum diuji di mesin ini. Manual ROI IoU/angle MAE tetap membutuhkan anotasi manusia. Data test independen dan ID botol baru tetap diperlukan untuk klaim generalisasi.\n']
    (out/'REPORT_403030.md').write_text('\n'.join(report)+'\n')
    print(test[['model','accuracy','macro_f1']].to_string(index=False))
    return combined

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--primary',required=True);p.add_argument('--heads',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();build(a.data,a.primary,a.heads,a.out)
