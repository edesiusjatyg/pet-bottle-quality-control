"""Build the shared final table directly from the selected saved model metrics."""
from pathlib import Path
import csv, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
MODELS=[('PCD+ML','SVM','svm'),('PCD+ML','XGBoost','xgboost'),
        ('Raw+DL','MobileNetV3','dl_raw_frozen_lr003'),('PCD+DL','MobileNetV3','dl_pcd_frozen_lr003'),
        ('Raw+DL','DINOv2','dino_cls_logreg_raw'),('PCD+DL','DINOv2','dino_cls_logreg_pcd')]


def collect():
    rows=[];sources={}
    for split in ['val','test']:
        for experiment,model,name in MODELS:
            folder=ROOT/'progress3_403030'/('results_v4_baseline' if model!='DINOv2' else 'results_v4_dino_v2s')
            if model=='DINOv2' and split=='test':folder=folder/'final_test'
            file=folder/f'{name}_{split}_metrics.json';m=json.loads(file.read_text())
            rows.append({'split':split,'experiment':experiment,'model':model,'key':name,
                         'accuracy':m['accuracy'],'precision':sum(v['precision'] for v in m['per_class'].values())/4,
                         'recall':sum(v['recall'] for v in m['per_class'].values())/4,'macro_f1':m['macro_f1'],'n':m['n']})
            sources[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
    out=ROOT/'docs/final_verification';out.mkdir(exist_ok=True)
    for name,data in [('final_metrics.json',rows),('final_metric_sources.json',sources)]:
        (out/name).write_text(json.dumps(data,indent=2)+'\n')
    with (out/'final_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    print('Collected 12 rows from saved selected-model metrics')
    return rows


if __name__=='__main__':collect()
