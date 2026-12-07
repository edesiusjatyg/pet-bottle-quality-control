"""Evaluate previously fitted fixed-LR native controls once, without refitting."""
from pathlib import Path
import argparse,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'progress3_403030'))
import numpy as np
import pandas as pd
import torch
from common import identity,digest,load_json,save_json,read_split,report_predictions
from head_comparison import load_projection,projected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--clahe',type=Path,required=True)
    p.add_argument('--controls',type=Path,required=True)
    a=p.parse_args();receipt=a.controls/'test_receipt.json'
    if receipt.exists():raise FileExistsError('Controls already evaluated on test')
    frame=read_split(a.data,'test');rows=[];hashes={}
    for label,folder in [('baseline',a.baseline),('clahe',a.clahe)]:
        cfg=load_json(folder/'selected_config.json')
        if cfg['dataset']!=identity(a.data):raise ValueError('Dataset changed')
        if not (folder/'test_receipt.json').exists():raise ValueError('Evaluate locked head run first')
        projection_path=folder/cfg['projection_path']
        if digest(projection_path)!=cfg['projection_sha256']:raise ValueError('Projection changed')
        projection=load_projection(projection_path)
        for branch in ['raw','pcd']:
            with np.load(folder/'cache'/f'{branch}_test.npz',allow_pickle=False) as data:
                key=json.loads(str(data['key'].item()))
                if key['dataset']!=identity(a.data) or key['image_ids']!=frame.image_id.tolist():raise ValueError('Cache dataset/order changed')
                if key['preprocessing']!=cfg['preprocessing']:raise ValueError('Preprocessing changed')
                z=projected(data['z'],projection)
            for lr in [.001,.003]:
                name=f'{label}_native_{branch}_lr{lr:g}'
                path=a.controls/'models'/f'{name}.pt'
                hashes[name]=digest(path)
                saved=torch.load(path,map_location='cpu',weights_only=True)
                assert saved['lr']==lr and saved['branch']==branch
                model=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(1280,4))
                model.load_state_dict(saved['state_dict']);model.eval()
                with torch.inference_mode():pred=model(torch.as_tensor(z)).argmax(1).numpy()
                m=report_predictions(a.controls,name,'test',frame,pred)
                rows.append({'run':label,'branch':branch,'learning_rate':lr,'test_macro_f1':m['macro_f1'],
                             'test_accuracy':m['accuracy'],'n_test':len(frame)})
    table=pd.DataFrame(rows);table.to_csv(a.controls/'native_matched_test_controls.csv',index=False)
    save_json(receipt,{'dataset':identity(a.data),'model_sha256':hashes,'models_refit':False,
              'test_used_for_selection':False,'scope':'exploratory resplit; previously inspected test',
              'evaluation_script_sha256':digest(__file__)})
    print(table.to_string(index=False))


if __name__=='__main__':main()
