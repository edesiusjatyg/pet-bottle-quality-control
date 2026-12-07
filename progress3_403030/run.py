"""Progress3 v3.1: train-only selection, real fine-tuning, reproducible artifacts."""
from pathlib import Path
import argparse,datetime,json,os,platform,sys,time,traceback
from importlib.metadata import version,PackageNotFoundError
import numpy as np,pandas as pd
from common import dataset_root,identity,digest,save_json,load_json,audit
from vision import preprocessing_config

HERE=Path(__file__).resolve().parent
CORE=['common.py','vision.py','features.py','ml.py','deep_learning.py']

def core_hashes():return {p:digest(HERE/p) for p in CORE}

def resolve_preprocessing(out,clahe_edge=None,tile=None):
    saved=[]
    for name in ['ml_selected_config.json','dl_selected_config.json']:
        if (out/name).exists():
            saved.append(preprocessing_config(load_json(out/name).get('preprocessing')))
    config=dict(saved[0]) if saved else preprocessing_config()
    if clahe_edge is not None:config['clahe_edge']=clahe_edge
    if tile is not None:config['tile']=tile
    config=preprocessing_config(config)
    if any(c!=config for c in saved):
        raise ValueError('Preprocessing differs from this run. Choose a fresh --output directory.')
    return config

def environment():
    import torch
    names=['numpy','pandas','Pillow','opencv-python-headless','scikit-learn','xgboost','torch','torchvision','matplotlib','joblib']
    packages={}
    for p in names:
        try:packages[p]=version(p)
        except PackageNotFoundError:packages[p]='not installed'
    return {'python':platform.python_version(),'platform':platform.platform(),'logical_cpus':os.cpu_count(),
        'torch_threads':torch.get_num_threads(),'cuda_available':torch.cuda.is_available(),
        'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'packages':packages}

def lock(root,out):
    old=out/'training_source_fingerprints.json'
    if old.exists() and load_json(old)!=core_hashes():raise ValueError('Training source changed: use a fresh run.')
    ml=load_json(out/'ml_selected_config.json');dl=load_json(out/'dl_selected_config.json')
    if ml['dataset']!=identity(root) or dl['dataset']!=identity(root):raise ValueError('Dataset mismatch')
    resolve_preprocessing(out)
    save_json(out/'selection_lock.json',{'dataset':identity(root),'core_sha256':core_hashes(),
        'config_sha256':{p:digest(out/p) for p in ['ml_selected_config.json','dl_selected_config.json']},
        'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'test_not_used_by_selection_code':True,'test_independent_of_research_hypotheses':False,
        'evaluation_scope':'exploratory follow-up on previously inspected test set'})

def evaluate_test(root,out,device):
    receipt=out/'test_evaluation_receipt.json'
    if receipt.exists():raise ValueError('Test already evaluated in this run; use existing results.')
    conf=load_json(out/'selection_lock.json')
    if conf['dataset']!=identity(root) or conf['core_sha256']!=core_hashes():raise ValueError('Dataset or source changed after lock')
    if any(digest(out/p)!=sha for p,sha in conf['config_sha256'].items()):raise ValueError('Configuration changed after lock')
    from ml import evaluate_cv_models
    from deep_learning import evaluate_models
    evaluate_cv_models(root,out,'test');evaluate_models(root,out,'test',device)
    save_json(receipt,{'evaluated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'selection_lock_sha256':digest(out/'selection_lock.json'),'models':8,
        'scope':'exploratory, previously inspected test; not an independent improvement estimate'})

def summary(out):
    rows=[]
    for p in sorted(out.glob('*_metrics.json')):
        name,split=None,None
        for s in ['train','val','test']:
            suffix=f'_{s}_metrics.json'
            if p.name.endswith(suffix):name=p.name[:-len(suffix)];split=s;break
        if not split:continue
        m=load_json(p);rows.append({'model':name,'split':split,'n':m['n'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1']})
    d=pd.DataFrame(rows);d.to_csv(out/'comparison.csv',index=False)
    from make_report import make_report
    make_report(out)
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all','ml','dl','vision','explain','verify','lock','test','report'],nargs='?',default='all')
    default_data=HERE/'data/comvis_dataset_403030'
    p.add_argument('--data',default=str(default_data) if default_data.exists() else None)
    p.add_argument('--output',default=str(HERE/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--glcm-distances',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--ml-folds',type=int,default=5);p.add_argument('--dl-folds',type=int,default=3)
    p.add_argument('--size',type=int,default=224);p.add_argument('--head-epochs',type=int,default=20)
    p.add_argument('--fine-epochs',type=int,default=8);p.add_argument('--unfreeze-blocks',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--augmentation-copies',type=int,default=5)
    p.add_argument('--backbone',default=str(HERE/'models/backbone_imagenet_v2.pt'))
    p.add_argument('--importance-repeats',type=int,default=10)
    p.add_argument('--clahe-edge',type=float,default=None,help='CLAHE clip limit before Canny for ROI detection; 0 disables it, 2 is the v4 experiment.')
    p.add_argument('--clahe-tile',type=int,default=None,help='CLAHE grid size (default 8). Inherits saved settings when continuing a run.')
    p.add_argument('--evaluate-test',action='store_true')
    a=p.parse_args();root=dataset_root(a.data);out=Path(a.output).expanduser().resolve()
    try:preprocessing=resolve_preprocessing(out,a.clahe_edge,a.clahe_tile)
    except ValueError as e:p.error(str(e))
    if min(a.ml_folds,a.dl_folds)<2 or max(a.ml_folds,a.dl_folds)>14:p.error('CV folds must be between 2 and 14')
    if min(a.head_epochs,a.fine_epochs,a.batch_size,a.size,a.importance_repeats)<1 or a.augmentation_copies<0:p.error('Invalid training dimensions/counts')
    if not 1<=a.unfreeze_blocks<=17:p.error('--unfreeze-blocks must be 1..17')
    if min(a.glcm_distances)<1:p.error('GLCM d must be positive')
    for stage,cfg in [('ml','ml_selected_config.json'),('dl','dl_selected_config.json')]:
        if a.stage in ['all',stage] and (out/cfg).exists():p.error(f'{cfg} already exists; choose a fresh --output')
    out.mkdir(parents=True,exist_ok=True)
    class Tee:
        def __init__(self,stream,f):self.stream,self.f=stream,f
        def write(self,s):self.stream.write(s);self.f.write(s);self.f.flush()
        def flush(self):self.stream.flush();self.f.flush()
    start=time.perf_counter();oldout,olderr=sys.stdout,sys.stderr
    with (out/'run.log').open('a') as log:
        sys.stdout=Tee(oldout,log);sys.stderr=Tee(olderr,log)
        try:
            save_json(out/f'command_{a.stage}.json',{'argv':sys.argv,'args':vars(a),'dataset':str(root)})
            save_json(out/f'environment_{a.stage}.json',environment())
            if a.stage in ['all','ml','dl']:
                for name in ['ml_selected_config.json','dl_selected_config.json']:
                    if (out/name).exists() and load_json(out/name)['dataset']!=identity(root):
                        raise ValueError('Dataset differs from this run; choose a fresh --output.')
                fp=out/'training_source_fingerprints.json'
                if fp.exists() and load_json(fp)!=core_hashes():raise ValueError('Training core changed: use a new output')
                save_json(fp,core_hashes());save_json(out/'dataset_audit.json',audit(root))
            if a.stage in ['all','vision']:
                from audit_vision import audit as vision_audit
                for split in ['train','val']:vision_audit(root,out/'vision_audit'/split,split,preprocessing)
            if a.stage in ['all','ml']:
                from ml import run_cv
                run_cv(root,out,a.glcm_distances,a.ml_folds,a.seed,preprocessing)
            if a.stage in ['all','dl']:
                from deep_learning import run_cv
                run_cv(root,out,a.device,a.size,a.dl_folds,a.head_epochs,a.fine_epochs,a.batch_size,a.augmentation_copies,a.unfreeze_blocks,a.seed,a.backbone,preprocessing)
            if a.stage in ['all','verify']:
                from verify import verify
                verify(root,out,a.device)
            if a.stage in ['all','explain']:
                from explain import run
                run(root,out,a.device,a.importance_repeats)
            if a.stage=='lock' or (a.stage=='all' and a.evaluate_test):lock(root,out)
            if a.stage=='test' or (a.stage=='all' and a.evaluate_test):evaluate_test(root,out,a.device)
            if a.stage in ['all','report','test','verify','dl','ml']:
                print(summary(out).to_string(index=False),flush=True)
            save_json(out/f'status_{a.stage}.json',{'status':'completed','seconds':time.perf_counter()-start})
        except Exception as e:
            save_json(out/f'status_{a.stage}.json',{'status':'failed','error':str(e),'seconds':time.perf_counter()-start})
            traceback.print_exc();raise
        finally:sys.stdout,sys.stderr=oldout,olderr

if __name__=='__main__':main()
