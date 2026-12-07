"""Train-only CV ablation of bottle crops, guarded crops and label context.

Uses the frozen native MobileNetV3 head, matched parent augmentation and input
sizes 224/320. Validation is reported after selection. Test is never read here.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import torch

from common import CLASSES, digest, identity, load_json, load_rgb, metrics, read_split, report_predictions, save_json
from deep_learning import BottleModel, choose_device, embeddings, normalize
from head_comparison import cv_splits, initialize_weights, projected, train_small_output, view_indices
from vision import letterbox, prepare, preprocessing_config

HERE=Path(__file__).resolve().parent
REGIONS=('bottle','guarded_bottle','label_context')
SOURCES=('region_experiment.py','common.py','deep_learning.py','head_comparison.py','vision.py')


def source_hashes():
    return {name:digest(HERE/name) for name in SOURCES}


def region_input(rgb, region='bottle', preprocessing=None):
    if region not in REGIONS:raise ValueError(f'Unknown region: {region}')
    body,info,_=prepare(rgb,'roi',preprocessing)
    details={**info,'region':region,'region_fallback':False,'context_box':None}
    if region=='bottle':return body,details
    # An unknown axis is not evidence of a full, correctly localized bottle.
    # Preserve the full photograph rather than magnifying an unreliable crop.
    if not info['axis_found'] or info.get('fallback'):
        details.update(region_fallback=True,region_fallback_reason='unreliable_bottle_axis')
        return rgb.copy(),details
    if region=='guarded_bottle':return body,details
    # Full width retains the body reference. Fixed fractions avoid depending on
    # the existing label mask, which can select reflections instead of paper.
    # Do not rotate the label independently: relative tilt is the target signal.
    h,w=body.shape[:2];y0=int(.12*h);y1=int(.82*h)
    details['context_box']=[0,y0,w,y1]
    return body[y0:y1].copy(),details


def image_views(root,frame,region,size,copies,seed,preprocessing):
    images=[];targets=[];parents=[];lineage=[];diagnostics=[]
    for i,row in enumerate(frame.to_dict('records')):
        rgb=load_rgb(Path(root)/row['image_path'],1024)
        crop,details=region_input(rgb,region,preprocessing)
        diagnostics.append({'image_id':row['image_id'],'source_filename':row['source_filename'],
                            'class_name':row['class_name'],**details})
        base=Image.fromarray(letterbox(crop,size))
        for aug in range(copies+1):
            rng=np.random.default_rng(seed+i*1009+aug*9176)
            b,c,angle,tx,ty=(1.,1.,0.,0,0) if aug==0 else (
                float(rng.uniform(.85,1.15)),float(rng.uniform(.9,1.1)),float(rng.uniform(-6,6)),
                int(rng.uniform(-.02,.02)*size),int(rng.uniform(-.02,.02)*size))
            im=ImageEnhance.Contrast(ImageEnhance.Brightness(base).enhance(b)).enhance(c)
            if aug:im=im.rotate(angle,Image.Resampling.BILINEAR,translate=(tx,ty),fillcolor=(128,128,128))
            blur=float(rng.uniform(.1,.7)) if aug and rng.random()<.5 else 0.
            noise=float(rng.uniform(1.,6.)) if aug and rng.random()<.6 else 0.
            if blur:im=im.filter(ImageFilter.GaussianBlur(blur))
            if noise:
                a=np.asarray(im).astype(np.float32)+rng.normal(0,noise,(*im.size[::-1],3))
                im=Image.fromarray(np.clip(np.rint(a),0,255).astype(np.uint8))
            images.append(np.array(im));targets.append(int(row['class_id']));parents.append(i)
            lineage.append({'image_id':row['image_id'],'parent_index':i,'augmentation_index':aug,
                            'brightness':b,'contrast':c,'rotation_deg':angle,'translate_x':tx,'translate_y':ty,
                            'blur_radius_px':blur,'noise_std_0_255':noise})
    return normalize(np.stack(images)),np.array(targets),np.array(parents),pd.DataFrame(lineage),pd.DataFrame(diagnostics)


def cache(root,frame,region,size,split,out,trunk,projection,device,options):
    path=out/'cache'/f'{region}_{size}_{split}.npz';path.parent.mkdir(exist_ok=True)
    copies=options['augmentation_copies'] if split=='train' else 0
    key={'dataset':identity(root),'image_ids':frame.image_id.tolist(),'region':region,'size':size,
         'copies':copies,'seed':options['seed'],'preprocessing':options['preprocessing'],
         'source_sha256':source_hashes(),'backbone_sha256':digest(out/'models/backbone_imagenet_v2.pt'),
         'projection_sha256':digest(out/'models/native_projection.pt')}
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if json.loads(str(data['key'].item()))!=key:raise ValueError('Cache provenance changed')
            return data['z'].copy(),data['y'].copy(),data['parents'].copy(),data['aug'].copy()
    x,y,parents,lineage,diagnostics=image_views(root,frame,region,size,copies,options['seed'],options['preprocessing'])
    z=projected(embeddings(trunk,x,device,options['batch_size']).numpy(),projection)
    del x;gc.collect()
    lineage.to_csv(out/f'{region}_{size}_{split}_lineage.csv',index=False)
    diagnostics.to_csv(out/f'{region}_{size}_{split}_roi.csv',index=False)
    aug=lineage.augmentation_index.to_numpy()
    np.savez_compressed(path,z=z,y=y,parents=parents,aug=aug,key=np.array(json.dumps(key,sort_keys=True)))
    return z,y,parents,aug


def check_train_val(root):
    # Deliberately only load train/validation files. No test pixels or predictions.
    train,val=read_split(root,'train'),read_split(root,'val')
    both=pd.concat([train,val])
    if both.image_id.duplicated().any() or both.pixel_sha256.duplicated().any():raise ValueError('Train/validation duplicates')
    for row in both.to_dict('records'):
        path=Path(root)/row['image_path']
        if digest(path)!=row['prepared_sha256']:raise ValueError(f'Changed image: {row["image_id"]}')
    return train,val


def train(root,out,device='auto',sizes=(224,320),regions=REGIONS,folds=5,seeds=(2026,42,7),
          epochs=20,batch=16,copies=5,seed=2026,preprocessing=None):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Choose a fresh output directory')
    if not sizes or min(sizes)<32 or epochs<1 or batch<1 or copies<0:raise ValueError('Invalid training options')
    if len(set(seeds))!=len(seeds) or not seeds:raise ValueError('CV seeds must be nonempty and unique')
    if set(regions)-set(REGIONS):raise ValueError('Unknown region')
    train_frame,val=check_train_val(root)
    if not 2<=folds<=train_frame.class_id.value_counts().min():raise ValueError('Invalid folds')
    out.mkdir(parents=True);dev=choose_device(device)
    plan={'dataset':identity(root),'source_sha256':source_hashes(),'sizes':list(sizes),'regions':list(regions),
          'folds':folds,'cv_seeds':list(seeds),'epochs':epochs,'batch_size':batch,'augmentation_copies':copies,
          'seed':seed,'preprocessing':preprocessing_config(preprocessing),'learning_rates':[.001,.003],
          'selection':'mean train-CV macro-F1, accuracy, then declaration order',
          'validation_used_for_selection':False,'test_used':False,'test_pixels_read':False,
          'native_projection_frozen':True,'backbone_frozen':True,'trainable_parameters':5124,
          'label_context_y_fractions':[.12,.82],'crop_policy_predeclared':True}
    save_json(out/'search_plan.json',plan)
    from importlib.metadata import version
    save_json(out/'environment.json',{'python':sys.version,'device':str(dev),
              'packages':{k:version(k) for k in ['torch','torchvision','numpy','pandas','scikit-learn','Pillow','opencv-python-headless']}})
    state,projection=initialize_weights(out,HERE/'models/backbone_imagenet_v2.pt',HERE/'models/native_projection.pt')
    trunk=BottleModel(state).eval()
    for p in trunk.parameters():p.requires_grad=False
    splits=list(cv_splits(train_frame,folds,seeds));membership=[]
    for cv_seed,fold,it,iv in splits:
        for role,idx in [('fit',it),('heldout',iv)]:
            membership.extend({'seed':cv_seed,'fold':fold,'role':role,'image_id':train_frame.iloc[i].image_id} for i in idx)
    pd.DataFrame(membership).to_csv(out/'cv_membership.csv',index=False)
    rows=[]
    for region in regions:
        for size in sizes:
            print(f'Extracting {region} input {size}',flush=True)
            z,y,parents,aug=cache(root,train_frame,region,size,'train',out,trunk,projection,dev,plan)
            for lr in plan['learning_rates']:
                for cv_seed,fold,it,iv in splits:
                    ti,vi=view_indices(parents,aug,it,iv)
                    head,_=train_small_output(z[ti],y[ti],lr,epochs,batch,cv_seed+fold,dev)
                    with torch.inference_mode():pred=head(torch.as_tensor(z[vi])).argmax(1).numpy()
                    m=metrics(y[vi],pred)
                    rows.append({'region':region,'size':size,'learning_rate':lr,'seed':cv_seed,'fold':fold,
                                 'macro_f1':m['macro_f1'],'accuracy':m['accuracy']})
            pd.DataFrame(rows).to_csv(out/'cv_trials.csv',index=False)
            print(f'CV complete: {region} {size}',flush=True)
    cv=pd.DataFrame(rows)
    summary=cv.groupby(['region','size','learning_rate'],sort=False)[['macro_f1','accuracy']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in summary.columns]
    summary.to_csv(out/'cv_summary.csv',index=False)
    order=summary.sort_values(['macro_f1_mean','accuracy_mean'],ascending=False,kind='stable')
    winner=order.iloc[0]
    config={'dataset':identity(root),'source_sha256':source_hashes(),'preprocessing':plan['preprocessing'],
            'selected_model':f'{winner.region}_{int(winner["size"])}','models':{},
            'backbone_path':'models/backbone_imagenet_v2.pt','backbone_sha256':digest(out/'models/backbone_imagenet_v2.pt'),
            'projection_path':'models/native_projection.pt','projection_sha256':digest(out/'models/native_projection.pt'),
            'validation_used_for_selection':False,'test_used':False}
    # All choices are fixed from train CV BEFORE loading any validation features.
    for region in regions:
        for size in sizes:
            best=order[(order.region==region)&(order['size']==size)].iloc[0]
            name=f'{region}_{size}';lr=float(best.learning_rate)
            z,y,_,aug=cache(root,train_frame,region,size,'train',out,trunk,projection,dev,plan)
            head,history=train_small_output(z,y,lr,epochs,batch,seed,dev)
            path=out/'models'/f'{name}.pt'
            torch.save({'state_dict':head.state_dict(),'input_dim':1280,'region':region,'size':size,'learning_rate':lr},path)
            config['models'][name]={'region':region,'size':size,'learning_rate':lr,'cv_macro_f1':float(best.macro_f1_mean),
                                    'model_path':f'models/{name}.pt','sha256':digest(path)}
            pd.DataFrame(history).to_csv(out/f'{name}_history.csv',index=False)
            with torch.inference_mode():pred=head(torch.as_tensor(z[aug==0])).argmax(1).numpy()
            report_predictions(out,name,'train',train_frame,pred)
    save_json(out/'selected_config.json',config)
    checks=[]
    for name,c in config['models'].items():
        z,y,_,_=cache(root,val,c['region'],c['size'],'val',out,trunk,projection,dev,plan)
        head=load_head(out,c)
        with torch.inference_mode():pred=head(torch.as_tensor(z)).argmax(1).numpy()
        report_predictions(out,name,'val',val,pred)
        # Independently rerun image preprocessing + CNN rather than trusting cache.
        x,_,_,_,_=image_views(root,val,c['region'],c['size'],0,seed,plan['preprocessing'])
        actual_z=projected(embeddings(trunk,x,dev,batch).numpy(),projection);del x;gc.collect()
        with torch.inference_mode():actual=head(torch.as_tensor(actual_z)).argmax(1).numpy()
        np.testing.assert_array_equal(actual,pred)
        checks.append({'model':name,'validation_predictions_matched':len(val)})
    save_json(out/'verification.json',{'models':checks,'validation_predictions_matched':sum(x['validation_predictions_matched'] for x in checks),
              'fold_parents_disjoint':True,'test_used':False,'test_pixels_read':False})
    save_json(out/'selection_lock.json',{'selected_config_sha256':digest(out/'selected_config.json'),
              'source_sha256':source_hashes(),'dataset':identity(root),'test_used':False})
    report(out)
    print('Selected from train CV:',config['selected_model'],flush=True)
    return config


def load_head(out,setting):
    path=Path(out)/setting['model_path']
    if digest(path)!=setting['sha256']:raise ValueError('Changed checkpoint')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    head=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(1280,4))
    head.load_state_dict(saved['state_dict']);return head.eval()


def predict(image,out,model=None,device='auto'):
    out=Path(out);cfg=load_json(out/'selected_config.json')
    if cfg['source_sha256']!=source_hashes():raise ValueError('Source differs from trained run')
    name=model or cfg['selected_model'];setting=cfg['models'][name]
    for key in ['backbone','projection']:
        if digest(out/cfg[f'{key}_path'])!=cfg[f'{key}_sha256']:raise ValueError('Changed pretrained weights')
    dev=choose_device(device)
    trunk=BottleModel(torch.load(out/cfg['backbone_path'],map_location='cpu',weights_only=True)).eval()
    from head_comparison import load_projection
    projection=load_projection(out/cfg['projection_path'])
    rgb=load_rgb(image,1024);crop,info=region_input(rgb,setting['region'],cfg['preprocessing'])
    x=normalize(np.stack([letterbox(crop,setting['size'])]))
    z=projected(embeddings(trunk,x,dev,1).numpy(),projection)
    with torch.inference_mode():prob=load_head(out,setting)(torch.as_tensor(z)).softmax(1).numpy()[0]
    return {'model':name,'label':CLASSES[int(prob.argmax())],'softmax':dict(zip(CLASSES,map(float,prob))),
            'region_fallback':info['region_fallback']}


def report(out):
    out=Path(out);cfg=load_json(out/'selected_config.json');rows=[]
    for name,c in cfg['models'].items():
        row={'model':name,'learning_rate':c['learning_rate'],'cv_macro_f1':c['cv_macro_f1']}
        for split in ['train','val']:
            m=load_json(out/f'{name}_{split}_metrics.json');row[f'{split}_macro_f1']=m['macro_f1'];row[f'{split}_accuracy']=m['accuracy']
        rows.append(row)
    table=pd.DataFrame(rows);table.to_csv(out/'comparison.csv',index=False)
    (out/'RESULTS_REPORT.md').write_text('# Label context and resolution ablation\n\n'
        f"Selected by TRAIN CV: **{cfg['selected_model']}**.\n\n"
        'Frozen pretrained MobileNetV3 + frozen native projection; only the 5124-parameter output is trained. '
        'Identical parent CV and augmentation policy. Selection does not use validation or test. '
        'Label context uses full ROI width and vertical range 12–82%, preserving body reference. '
        'Guarded variants return the full photograph when ROI axis is unknown. '
        'Validation is not independent after prior development; fresh independent photos are needed for final evaluation.\n\n'
        '```csv\n'+table.to_csv(index=False)+'```\n')
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['train','predict'])
    p.add_argument('--data',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='auto');p.add_argument('--sizes',type=int,nargs='+',default=[224,320])
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--augmentation-copies',type=int,default=5)
    p.add_argument('--clahe-edge',type=float,default=0);p.add_argument('--image');p.add_argument('--model')
    a=p.parse_args()
    if a.stage=='train':
        if not a.data:p.error('--data is required')
        train(a.data,a.output,a.device,a.sizes,epochs=a.epochs,copies=a.augmentation_copies,preprocessing={'clahe_edge':a.clahe_edge})
    else:
        if not a.image:p.error('--image is required')
        print(json.dumps(predict(a.image,a.output,a.model,a.device),indent=2))
