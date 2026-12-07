"""Compare native-head CLAHE controls at identical learning rates on validation."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'progress3_403030'))
import numpy as np
import pandas as pd
import torch
from common import digest,identity,load_json,save_json,read_split,report_predictions
from head_comparison import load_projection,projected,train_small_output,source_hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--clahe',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('Choose a fresh --out')
    a.out.mkdir(parents=True);(a.out/'models').mkdir()
    torch.set_num_threads(2)
    train,val=read_split(a.data,'train'),read_split(a.data,'val')
    rows=[];provenance={}
    for label,folder in [('baseline',a.baseline),('clahe',a.clahe)]:
        cfg=load_json(folder/'selected_config.json');plan=load_json(folder/'search_plan.json')
        if cfg['dataset']!=identity(a.data) or cfg['source_sha256']!=source_hashes():
            raise ValueError('Dataset or source differs from cached run')
        projection_path=folder/cfg['projection_path']
        if digest(projection_path)!=cfg['projection_sha256']:raise ValueError('Projection changed')
        projection=load_projection(projection_path)
        cv=pd.read_csv(folder/'cv_trials.csv')
        provenance[label]={'selected_config_sha256':digest(folder/'selected_config.json'),
                           'preprocessing':cfg.get('preprocessing'),'caches':{}}
        for branch in ['raw','pcd']:
            cached=[]
            for split,frame in [('train',train),('val',val)]:
                path=folder/'cache'/f'{branch}_{split}.npz'
                with np.load(path,allow_pickle=False) as d:
                    key=json.loads(str(d['key'].item()))
                    if key['image_ids']!=frame.image_id.tolist():raise ValueError('Cache image order changed')
                    if key['preprocessing']!=cfg['preprocessing']:raise ValueError('Cache preprocessing changed')
                    cached.append((projected(d['z'],projection),d['y'].copy()))
                provenance[label]['caches'][path.name]=digest(path)
            (z,y),(zv,yv)=cached
            np.testing.assert_array_equal(yv,val.class_id.to_numpy())
            for lr in [.001,.003]:
                model,_=train_small_output(z,y,lr,plan['epochs'],plan['batch_size'],2026,torch.device('cpu'))
                name=f'{label}_native_{branch}_lr{lr:g}'
                path=a.out/'models'/f'{name}.pt'
                torch.save({'state_dict':model.state_dict(),'lr':lr,'family':'native','branch':branch},path)
                with torch.inference_mode():pred=model(torch.as_tensor(zv)).argmax(1).numpy()
                m=report_predictions(a.out,name,'val',val,pred)
                trials=cv[(cv.family=='native')&(cv.branch==branch)&(cv.parameters==json.dumps({'lr':lr},sort_keys=True))]
                rows.append({'run':label,'branch':branch,'learning_rate':lr,'cv_macro_f1':trials.macro_f1.mean(),
                             'val_macro_f1':m['macro_f1'],'val_accuracy':m['accuracy'],'n_validation':len(val)})
                selected=cfg['models'][f'head_native_{branch}']['parameters']['lr']
                if lr==selected:
                    saved=pd.read_csv(folder/f'head_native_{branch}_val_predictions.csv')
                    np.testing.assert_array_equal(np.array(cfg['dataset']['class_names'])[pred],saved.predicted_label)
    table=pd.DataFrame(rows);table.to_csv(a.out/'native_matched_controls.csv',index=False)
    save_json(a.out/'provenance.json',{'dataset':identity(a.data),'sources':provenance,
              'selection_changed':False,'test_used':False,'raw_pcd_shared_hyperparameters':True,
              'ablation_script_sha256':digest(__file__)})
    print(table.to_string(index=False))


if __name__=='__main__':main()
