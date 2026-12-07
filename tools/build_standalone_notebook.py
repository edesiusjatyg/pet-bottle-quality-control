"""Build the single-file submission notebook with all project source embedded."""
from pathlib import Path
import json,hashlib,textwrap,ast
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True),'execution_count':None,'outputs':[]})
md('''# Aquviva, full pipeline dalam satu notebook
**Kelompok 15, Teknik Informatika, Fakultas Ilmu Komputer, Universitas Brawijaya.**

| Anggota | NIM | Email |
|---|---|---|
| Edesius Jaty Giovanni (Ivan) | 245150200111021 | edesiusjatyg@student.ub.ac.id |
| Alia Atikah Sana (Alia) | 245150207111053 | aliaatikah12@student.ub.ac.id |

Notebook ini memuat seluruh source PCD, fitur manual, SVM, XGBoost, MobileNetV3,
DINOv2, evaluasi dan inferensi. Tidak mengunduh file Python atau clone repository.
Setiap cell `%%writefile` berisi source yang bisa dibaca, lalu menuliskannya ke
folder kerja agar import, checkpoint dan checksum kode dapat berjalan.
**Berkas yang dikumpulkan cukup IPYNB ini.** Dependencies, dataset dan pretrained
weights tetap diperlukan. Koneksi awal diperlukan untuk mengunduhnya.

1. Buka di Jupyter atau Google Colab, gunakan Python 3.12 jika tersedia.
2. Pilih GPU bila tersedia, lalu jalankan dari atas ke bawah.
3. Mode default memakai konfigurasi eksperimen lengkap. Mode sanity hanya untuk
   pemeriksaan alur, hasilnya tidak menggantikan angka laporan final.
4. Simpan/download notebook dan folder output setelah selesai.

Kontribusi: seluruh dataset dikerjakan bersama Ivan dan Alia, ML oleh Alia,
deep learning oleh Ivan. Akuisisi di UB sekitar empat minggu, memakai iPhone pada jarak sekitar 40–70 cm, sudut frontal dan miring sekitar 45°. Label miring dibuat dengan melepas dan memasang ulang label secara miring. Label hilang dipotret saat label dilepas. Penyok dibuat setelah label dipasang kembali. Angka jarak/sudut adalah perkiraan, bukan anotasi per foto. Seluruh dataset lengkap berjumlah 156 foto. Tidak ada foto tambahan yang masih menunggu pengumpulan.

**Batasan evaluasi:** 156 foto, 62 train, 47 validation, 47 test. Split per foto,
bukan per botol. Test adalah resplit foto lama yang sudah dipakai dalam penelitian.
Semua hasil test tetap eksploratif. Tidak memilih model dari skor test.
''')
code('''import os,sys,subprocess,importlib.util
INSTALL = os.environ.get('AQUVIVA_NOTEBOOK_INSTALL','1') == '1'
if INSTALL:
    packages=['numpy==2.3.5','pandas==2.2.3','Pillow==13.0.0',
              'opencv-python-headless==5.1.0.95','scikit-learn==1.8.0',
              'xgboost==2.1.4','joblib==1.5.3','matplotlib==3.10.8',
              'transformers==4.57.3','huggingface_hub==0.36.0']
    subprocess.check_call([sys.executable,'-m','pip','install','-q',*packages])
    if importlib.util.find_spec('torch') is None or importlib.util.find_spec('torchvision') is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',
                              'torch==2.10.0','torchvision==0.25.0',
                              '--index-url','https://download.pytorch.org/whl/cpu'])
print('Dependencies ready. Restart kernel if Jupyter requests a restart after installation.')''')
md('''## 1. Konfigurasi dan lokasi output
Default adalah eksperimen lengkap. Biaya waktu bergantung hardware, terutama
ekstraksi DINOv2 dan partial fine-tuning MobileNetV3. Sanity mode mempertahankan
seluruh 156 foto dan keenam model, tetapi mengurangi epoch, augmentasi dan CV.
Gunakan folder run baru untuk eksperimen baru. Test yang sudah dievaluasi tidak
boleh diulang untuk menyetel model. Tidak ada perubahan ke dataset asli.''')
code('''from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
FAST_SANITY = os.environ.get('AQUVIVA_NOTEBOOK_FAST','0') == '1'
WORK = Path(os.environ.get('AQUVIVA_NOTEBOOK_WORKDIR','aquviva_notebook_work')).resolve()
WORK.mkdir(parents=True,exist_ok=True)
os.chdir(WORK)
CODE = WORK/'progress3_403030';CODE.mkdir(exist_ok=True)
(WORK/'tools').mkdir(exist_ok=True)
DATA = Path(os.environ.get('AQUVIVA_NOTEBOOK_DATA_ROOT',str(WORK/'data/comvis_dataset_v4'))).resolve()
RUN_ID = os.environ.get('AQUVIVA_NOTEBOOK_RUN_ID',datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
BASE = WORK/'runs'/RUN_ID/'baseline';DINO=WORK/'runs'/RUN_ID/'dino'
PROFILE = {'ml_folds':2,'dl_folds':2,'head_epochs':1,'fine_epochs':1,'copies':0,'dino_folds':2,'dino_seeds':[2026]} if FAST_SANITY else {'ml_folds':5,'dl_folds':3,'head_epochs':20,'fine_epochs':8,'copies':5,'dino_folds':5,'dino_seeds':[2026,42,7]}
PREPROCESSING={'clahe_edge':0.0,'clahe_cap':0.0,'tile':8}
print('SANITY ONLY, do not report these scores as the final experiment' if FAST_SANITY else 'FULL experiment profile')
print(WORK,PROFILE)
''')
md('''## 2. Data primer, download terverifikasi
Data diambil dari **commit tetap** repository publik. Yang diunduh hanya
metadata, split dan gambar, bukan source `.py`. Jika dataset sudah ada lokal,
isi `AQUVIVA_NOTEBOOK_DATA_ROOT` sebelum menjalankan notebook. Checksum seluruh
file dicek. Orientasi/resize 1024 sudah dilakukan pada versi dataset ini.
File kamera resolusi penuh dan bukti proses akuisisi tidak direkayasa di sini.''')
metadata={name:hashlib.sha256((ROOT/'data/comvis_dataset_v4'/name).read_bytes()).hexdigest() for name in ['metadata.csv','class_names.json','dataset_revision.json','class_mapping.json','class_counts.csv','splits/train.csv','splits/val.csv','splits/test.csv']}
code('''import urllib.request,concurrent.futures,csv,time
DATA_COMMIT='e95e81804046bea5428341585f0626fef502437a'
DATA_URL='https://raw.githubusercontent.com/edesiusjatyg/pet-bottle-quality-control/'+DATA_COMMIT+'/data/comvis_dataset_v4/'
EXPECTED_META='''+repr(metadata)+'''
def sha_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def download(relative,expected):
    target=(DATA/relative).resolve()
    if not target.is_relative_to(DATA):raise ValueError('Unsafe dataset path')
    if target.exists() and sha_file(target)==expected:return
    target.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(DATA_URL+relative,timeout=60) as response:body=response.read()
            if hashlib.sha256(body).hexdigest()!=expected:raise ValueError('Dataset checksum mismatch: '+relative)
            target.write_bytes(body);return
        except Exception:
            if attempt==2:raise
            time.sleep(attempt+1)
for relative,sha in EXPECTED_META.items():download(relative,sha)
records=list(csv.DictReader((DATA/'metadata.csv').open()))
items=[(row[path],row[sha]) for row in records for path,sha in [('image_path','prepared_sha256'),('dl224_path','dl224_sha256')]]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(lambda item:download(*item),items))
assert len(records)==156
print('Verified metadata and',len(items),'image files')
''')
md('''## 3. Seluruh source pipeline
Cell berikut adalah source lengkap, bukan wrapper yang mengambil kode dari GitHub.
Penulisan modul ke folder kerja hanya cara menjalankan source dalam notebook.
PCD dan fitur tetap dapat dibaca/diubah langsung di cell masing-masing.''')
modules=['common.py','vision.py','features.py','ml.py','deep_learning.py','audit_vision.py','verify.py','explain.py','make_report.py','run.py','predict.py','dino_frozen.py','dino_test.py','dino_linear.py','dino_predict.py']
for name in modules:
    md('### '+name+'\n'+{'common.py':'Metadata, kelas, checksum dan metrik.','vision.py':'HSV tutup, Canny, morfologi, PCA, ROI dan CLAHE opsional.','features.py':'Ekstraksi fitur bentuk, label, tekstur GLCM dan referensi normal.','ml.py':'SVM/XGBoost dengan train-only cross-validation.','deep_learning.py':'MobileNetV3, augmentasi parent-safe, frozen head dan partial fine-tuning.','dino_frozen.py':'DINOv2 frozen features dan classifier kecil.','dino_test.py':'Konfigurasi terkunci dan evaluasi test satu kali.'}.get(name,'Modul pendukung pipeline lengkap.'))
    source=(ROOT/'progress3_403030'/name).read_text()
    cells.append({'cell_type':'code','metadata':{},'source':('%%writefile progress3_403030/'+name+'\n'+source).splitlines(keepends=True),'execution_count':None,'outputs':[]})
    cells[-1]['metadata']['embedded_source_sha256']=hashlib.sha256(source.encode()).hexdigest()
source=(ROOT/'tools/export_dino_linear.py').read_text()
cells.append({'cell_type':'code','metadata':{'embedded_source_sha256':hashlib.sha256(source.encode()).hexdigest()},'source':('%%writefile tools/export_dino_linear.py\n'+source).splitlines(keepends=True),'execution_count':None,'outputs':[]})
md('''## 4. Audit, statistik dan contoh data train
Contoh visual diambil dari train. Augmentasi tidak menambah jumlah foto primer.
Data validation/test tidak dipakai saat fitting scaler, referensi normal atau model.''')
code('''sys.path.insert(0,str(CODE))
import numpy as np,pandas as pd,torch,matplotlib.pyplot as plt
from common import audit,read_split,load_rgb,save_json,load_json
from deep_learning import choose_device
DEVICE=str(choose_device('auto'))
print('device:',DEVICE,'torch:',torch.__version__)
print(json.dumps(audit(DATA),indent=2))
frame=pd.read_csv(DATA/'metadata.csv')
display(pd.crosstab(frame.class_name,frame.split).reindex(columns=['train','val','test']))
train=read_split(DATA,'train');val=read_split(DATA,'val')
fig,axes=plt.subplots(1,4,figsize=(12,4))
examples=train.groupby('class_name',sort=True).head(1).to_dict('records')
for ax,row in zip(axes,examples):
    ax.imshow(load_rgb(DATA/row['image_path'],512));ax.set_title(row['class_name']);ax.axis('off')
plt.show()
''')
md('''## 5. Contoh PCD dan fitur manual
CLAHE di sini hanya memengaruhi pencarian ROI sebelum Canny. Crop classifier tetap
berasal dari RGB asli. Model utama memakai CLAHE off. Panel berikut membandingkan
foto utuh dengan ROI serta mask geometri, tanpa mengganti label dataset.''')
code('''from vision import prepare,locate
from features import extract,FEATURE_COLUMNS
rgb=load_rgb(DATA/examples[0]['image_path'],1024)
roi,geometry,mask=prepare(rgb,'roi',PREPROCESSING)
fig,axes=plt.subplots(1,3,figsize=(11,4))
for ax,image,title in zip(axes,[rgb,roi,mask],['Raw','ROI tegak','Mask badan']):
    ax.imshow(image,cmap='gray' if image.ndim==2 else None);ax.set_title(title);ax.axis('off')
plt.show()
f,_,_=extract(rgb,'roi',1,PREPROCESSING)
display(pd.DataFrame([f]).reindex(columns=FEATURE_COLUMNS))
print('Feature count:',len(FEATURE_COLUMNS))
''')
md('''## 6. Training PCD + ML, SVM dan XGBoost
CV memakai train saja. Reference normal, imputasi, standardisasi dan model di-fit
ulang di fitting fold. Validation dilaporkan setelah seleksi hyperparameter.''')
code('''import ml,deep_learning,run as project_run
BASE.mkdir(parents=True,exist_ok=True)
if (BASE/'ml_selected_config.json').exists():raise FileExistsError('Pilih RUN_ID baru untuk training baru')
save_json(BASE/'training_source_fingerprints.json',project_run.core_hashes())
save_json(BASE/'dataset_audit.json',audit(DATA))
save_json(BASE/'notebook_profile.json',{'sanity_only':FAST_SANITY,'profile':PROFILE,'preprocessing':PREPROCESSING})
ml.run_cv(DATA,BASE,glcm_distances=(1,2,4),folds=PROFILE['ml_folds'],seed=2026,preprocessing=PREPROCESSING)
''')
md('''## 7. Training Raw + DL dan PCD + DL, MobileNetV3
Bandingkan foto utuh dengan ROI. Pilihan frozen/partial dan learning rate berasal
dari train CV berpasangan. Kelima augmentasi satu parent tetap satu fold.
Pretrained ImageNet weights diunduh dari torchvision bila belum tersedia.''')
code('''deep_learning.run_cv(DATA,BASE,device_request=DEVICE,size=224,folds=PROFILE['dl_folds'],
                     head_epochs=PROFILE['head_epochs'],fine_epochs=PROFILE['fine_epochs'],
                     batch=16,copies=PROFILE['copies'],blocks=2,seed=2026,
                     preprocessing=PREPROCESSING)
from verify import verify
verify(DATA,BASE,DEVICE)
project_run.summary(BASE)
''')
md('''## 8. Training DINOv2 Raw dan PCD
Backbone ViT-S/14 tetap frozen. Konfigurasi utama adalah class token + logistic
regression. Class+mean dan SVM merupakan ablation dan tidak dipilih dari validation.
Regularisasi dipilih dari rata-rata CV raw/PCD. DINOv3 belum menjadi eksperimen final.''')
code('''import dino_frozen
if (DINO/'selected_config.json').exists():raise FileExistsError('Pilih RUN_ID baru untuk training DINO baru')
dino_frozen.train(DATA,DINO,device_request=DEVICE,folds=PROFILE['dino_folds'],
                  seeds=PROFILE['dino_seeds'],copies=PROFILE['copies'],size=224,aug_seed=2026)
display(pd.read_csv(DINO/'comparison_val.csv'))
''')
md('''## 9. Ablation CLAHE pada validation, opsional
Set `RUN_CLAHE_ABLATION=True` untuk mengulangi ML/MobileNet pada train/validation
sama dengan CLAHE sebelum Canny. Tambahan runtime cukup besar. Kandidat ablation
tidak dievaluasi pada test dan tidak mengganti model utama dari skor validation.
Analisis pengaruh PCD utama juga ditunjukkan langsung oleh pasangan raw/PCD.''')
code('''RUN_CLAHE_ABLATION=False
if RUN_CLAHE_ABLATION:
    contrast=WORK/'runs'/RUN_ID/'clahe_validation_only'
    pre={**PREPROCESSING,'clahe_edge':2.0}
    ml.run_cv(DATA,contrast,folds=PROFILE['ml_folds'],preprocessing=pre)
    deep_learning.run_cv(DATA,contrast,device_request=DEVICE,folds=PROFILE['dl_folds'],
        head_epochs=PROFILE['head_epochs'],fine_epochs=PROFILE['fine_epochs'],
        copies=PROFILE['copies'],preprocessing=pre)
    print('Validation-only CLAHE ablation saved:',contrast)
else:
    print('CLAHE ablation tidak dijalankan. Model utama tetap CLAHE off.')
''')
md('''## 10. Kunci konfigurasi, lalu evaluasi test
Setelah titik ini, tidak ada refit atau perubahan hyperparameter. Test tetap
**eksploratif**, bukan bukti generalisasi ke botol fisik baru. Evaluator menolak
pengulangan pada run yang sama. Hanya konfigurasi utama DINO dinilai pada test.''')
code('''import dino_test
if not (BASE/'selection_lock.json').exists():project_run.lock(DATA,BASE)
if not (BASE/'test_evaluation_receipt.json').exists():project_run.evaluate_test(DATA,BASE,DEVICE)
else:print('Menggunakan hasil test baseline yang sudah tersimpan, tanpa evaluasi ulang.')
if not (DINO/'final_test_lock.json').exists():dino_test.lock(DATA,DINO)
if not (DINO/'final_test/receipt.json').exists():dino_test.evaluate_test(DATA,DINO,DEVICE)
else:print('Menggunakan hasil test DINO yang sudah tersimpan, tanpa evaluasi ulang.')
project_run.summary(BASE)
''')
md('''## 11. Tabel enam model, confusion matrix dan analisis error
Tabel berasal dari checkpoint run ini, bukan angka hardcoded. Jika sanity mode,
angka ini hanya bukti alur. Selisih PCD dihitung dari skor penuh sebelum pembulatan.''')
code('''from common import CLASSES
base_cfg=load_json(BASE/'dl_selected_config.json')
chosen=['svm','xgboost',*base_cfg['selected_models']]
results=[]
for split in ['val','test']:
    for name in chosen+['dino_cls_logreg_raw','dino_cls_logreg_pcd']:
        folder=BASE if not name.startswith('dino_') else DINO/('final_test' if split=='test' else '')
        m=load_json(folder/f'{name}_{split}_metrics.json')
        results.append({'model':name,'split':split,'n':m['n'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1']})
table=pd.DataFrame(results);display(table)
table.to_csv(BASE.parent/'six_model_comparison.csv',index=False)
for split in ['val','test']:
    raw=table.query("model=='dino_cls_logreg_raw' and split==@split").macro_f1.iloc[0]
    pcd=table.query("model=='dino_cls_logreg_pcd' and split==@split").macro_f1.iloc[0]
    print('DINO PCD minus Raw',split,round(pcd-raw,6))
m=load_json(DINO/'final_test/dino_cls_logreg_pcd_test_metrics.json')
fig,ax=plt.subplots(figsize=(6,5));ax.imshow(m['confusion_matrix'],cmap='Blues')
ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Prediksi',ylabel='Ground truth')
plt.xticks(rotation=25)
for y in range(4):
    for x in range(4):ax.text(x,y,str(m['confusion_matrix'][y][x]),ha='center')
plt.show()
errors=pd.read_csv(DINO/'final_test/dino_cls_logreg_pcd_test_predictions.csv')
display(errors[~errors.correct][['source_filename','class_name','predicted_label']])
''')
md('''## 12. Inferensi foto baru, enam model
Tidak memakai nama file atau label sebagai input prediksi. Untuk mengganti foto,
ubah `NEW_IMAGE` ke path foto sendiri. Contoh default memakai satu validation
original agar notebook tetap bisa dijalankan tanpa upload interaktif.''')
code('''# Ekspor head NumPy dari classifier run ini, tanpa training ulang.
import importlib.util
spec=importlib.util.spec_from_file_location('export_dino_linear',WORK/'tools/export_dino_linear.py')
export_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(export_module)
export_module.export(DINO)
from predict import predict as predict_baseline
from dino_predict import predict as predict_dino
NEW_IMAGE=DATA/val.iloc[0].image_path  # ganti dengan Path('/path/foto_baru.jpg')
answers={}
for name in ['svm','xgboost',*base_cfg['selected_models']]:
    answers.update(predict_baseline(NEW_IMAGE,BASE,name,DEVICE))
answers.update(predict_dino(NEW_IMAGE,DINO))
display(pd.DataFrame([{'model':name,'predicted_label':answer['label']} for name,answer in answers.items()]))
assert len(answers)==6
plt.figure(figsize=(4,5));plt.imshow(load_rgb(NEW_IMAGE,1024));plt.axis('off');plt.show()
print('Inference selesai. Probabilitas belum dikalibrasi, keputusan harus ditinjau pada foto baru.')
''')
md('''## 13. Simpan output dan catatan pengumpulan
Source tunggal adalah notebook ini. Folder kerja yang terbentuk berisi modul
hasil cell, checkpoint, cache, log, prediksi, confusion matrix dan receipt.
Simpan checkpoint bila ingin inference tanpa training ulang.

Laporan dan PPT yang telah disusun memakai eksperimen v4 tersimpan, bukan hasil
sanity notebook. Angka saat retraining dapat berbeda menurut versi library,
hardware dan profil. Jangan mengisi laporan menggunakan run sanity.

Repositori: https://github.com/edesiusjatyg/pet-bottle-quality-control
Dataset publik, source asal, SHA dan keterbatasan: metadata terverifikasi di atas.
Penjelasan metode DINOv2: https://arxiv.org/abs/2304.07193
Inspeksi botol terkait: https://doi.org/10.3390/engproc2022020009
''')
code('''import zipfile
archive=WORK/f'aquviva_outputs_{RUN_ID}.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
    for file in sorted(BASE.parent.rglob('*')):
        if file.is_file():bundle.write(file,file.relative_to(WORK))
print('Output tersimpan:',archive)
print('Profil:', 'SANITY, bukan hasil final' if FAST_SANITY else 'FULL')
''')
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'},'aquviva':{'standalone_source':True,'source_fetch_required':False,'dataset_commit':'e95e81804046bea5428341585f0626fef502437a','default_profile':'full','members':['Edesius Jaty Giovanni','Alia Atikah Sana'],'identity_complete':True,'program':'Teknik Informatika','student_ids':['245150200111021','245150207111053'],'emails':['edesiusjatyg@student.ub.ac.id','aliaatikah12@student.ub.ac.id']}},'nbformat':4,'nbformat_minor':5}
class RemoveDocstrings(ast.NodeTransformer):
    def visit_Module(self,node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body.pop(0)
        return node

    def visit_FunctionDef(self,node):
        self.visit_Module(node)
        if not node.body:
            node.body=[ast.Pass()]
        return node

    visit_AsyncFunctionDef=visit_FunctionDef
    visit_ClassDef=visit_FunctionDef

section_names=[
    '# Aquviva full pipeline',
    '## Configuration',
    '## Data loading',
    '## Pipeline modules',
    '## Data audit',
    '## Preprocessing and feature extraction',
    '## Machine learning training',
    '## MobileNetV3 training',
    '## DINOv2 training',
    '## CLAHE ablation',
    '## Test evaluation',
    '## Model comparison and error analysis',
    '## Inference',
    '## Output export',
]
module_names={
    'common.py':'Common utilities','vision.py':'Image preprocessing',
    'features.py':'Feature extraction','ml.py':'Machine learning',
    'deep_learning.py':'Deep learning','audit_vision.py':'Preprocessing audit',
    'verify.py':'Prediction verification','explain.py':'Model explanations',
    'make_report.py':'Result reporting','run.py':'Experiment workflow',
    'predict.py':'Baseline inference','dino_frozen.py':'DINO feature extraction',
    'dino_test.py':'DINO test evaluation','dino_linear.py':'DINO linear heads',
    'dino_predict.py':'DINO inference',
}
section_index=0
messages={
    'ROI tegak':'Upright ROI','Mask badan':'Body mask',
    'Pilih RUN_ID baru untuk training baru':'Choose a new RUN_ID for a new training run',
    'Pilih RUN_ID baru untuk training DINO baru':'Choose a new RUN_ID for a new DINO training run',
    'CLAHE ablation tidak dijalankan. Model utama tetap CLAHE off.':'CLAHE ablation disabled. The primary model uses CLAHE off.',
    'Menggunakan hasil test baseline yang sudah tersimpan, tanpa evaluasi ulang.':'Using saved baseline test results without reevaluation.',
    'Menggunakan hasil test DINO yang sudah tersimpan, tanpa evaluasi ulang.':'Using saved DINO test results without reevaluation.',
    'Prediksi':'Prediction',
    'Inference selesai. Probabilitas belum dikalibrasi, keputusan harus ditinjau pada foto baru.':'Inference complete. Probabilities are uncalibrated.',
    'Output tersimpan:':'Output saved:',
    'Profil:':'Profile:',
    'SANITY, bukan hasil final':'SANITY, not final experiment results',
}
for i,cell in enumerate(cells):
    cell['id']=f'aquviva-{i:03d}'
    if cell['cell_type']=='markdown':
        title=''.join(cell['source']).splitlines()[0]
        if title.startswith('### '):
            heading='### '+module_names[title[4:]]
        else:
            heading=section_names[section_index]
            section_index+=1
        cell['source']=[heading+'\n']
        continue
    source=''.join(cell['source'])
    magic=''
    if source.startswith('%%writefile '):
        magic,source=source.split('\n',1)
        magic+='\n'
    for old,new in messages.items():
        source=source.replace(old,new)
    tree=RemoveDocstrings().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    normalized=ast.unparse(tree)+'\n'
    cell['source']=(magic+normalized).splitlines(keepends=True)
    if magic:
        cell['metadata']['upstream_source_sha256']=cell['metadata'].pop('embedded_source_sha256')
        cell['metadata']['embedded_source_sha256']=hashlib.sha256(normalized.encode()).hexdigest()
notebook['metadata']['aquviva']['style']={
    'markdown':'section headings only','code_comments':False,
    'docstrings':False,'variable_language':'English',
    'embedded_source_format':'AST normalized, comments and docstrings removed',
}
path=ROOT/'Aquviva_Final_Full_Pipeline.ipynb';path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print(path,'cells',len(cells),'bytes',path.stat().st_size)
if __name__=='__main__':pass
