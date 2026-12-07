"""Prediction from saved models: no training, filename parsing, or label input."""
from pathlib import Path
import argparse,json
import joblib,numpy as np,pandas as pd
from common import load_rgb,load_json,digest,CLASSES
from features import extract,reference_apply
from ml import predict_model

def predict(image,results,model='all',device='auto'):
    results=Path(results);rgb=load_rgb(image,1024);out={}
    if model in ['all','svm','xgboost']:
        cfg=load_json(results/'ml_selected_config.json')
        for name,c in cfg['models'].items():
            if model not in ['all',name]:continue
            path=results/c['model_path']
            if digest(path)!=c['model_sha256']:raise ValueError('ML checksum mismatch')
            f,info,_=extract(rgb,'roi',c['glcm_distance'],cfg.get('preprocessing'))
            x=reference_apply(pd.DataFrame([f]),c['reference']);fitted=joblib.load(path)
            out[name]={'label':str(predict_model(name,fitted,x)[0]),'glcm_distance':c['glcm_distance'],
                'roi_found':info['roi_found'],'axis_found':info['axis_found'],'label_found':f['label_found']}
    if model=='all' or model.startswith('dl_') or model=='selected':
        from deep_learning import load_model,normalize,predict_tensor,choose_device
        from vision import prepare,letterbox
        cfg=load_json(results/'dl_selected_config.json');dev=choose_device(device)
        names=cfg['models'] if model=='all' else cfg['selected_models'] if model=='selected' else [model]
        for name in names:
            fitted,c,_=load_model(results,name,dev)
            im=prepare(rgb,'roi',cfg.get('preprocessing'))[0] if c['branch']=='pcd' else rgb
            tensor=normalize(np.stack([letterbox(im,cfg['size'])]))
            prob=predict_tensor(fitted,tensor,dev)[0]
            out[name]={'label':CLASSES[int(prob.argmax())],'softmax':dict(zip(CLASSES,map(float,prob))),
                'selected_pair':name in cfg['selected_models']}
    if not out:raise ValueError(f'Unknown or unavailable model: {model}')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',required=True)
    p.add_argument('--results',default=str(Path(__file__).parent/'results'));p.add_argument('--model',default='all')
    p.add_argument('--device',default='auto');a=p.parse_args()
    print(json.dumps(predict(a.image,a.results,a.model,a.device),indent=2))
