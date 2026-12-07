"""v3.3 split 40:30:30: compare a linear head, retained pretrained native head, and RBF-SVM.

The CNN is identical and frozen for every candidate. No newly trained MLP.
Selection uses repeated, matched TRAIN-only CV. Old test is exploratory only.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,platform,shutil,sys,time,traceback
from pathlib import Path
from importlib.metadata import version
import cv2,joblib,numpy as np,pandas as pd,torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import CLASSES,read_split,identity,load_json,save_json,digest,metrics,report_predictions,load_rgb
from deep_learning import BottleModel,seed_all,choose_device,image_views,normalize,embeddings
from vision import prepare,letterbox,preprocessing_config

HERE=Path(__file__).resolve().parent
FAMILIES=['linear','native','rbf']
BRANCHES=['raw','pcd']
CORE=['head_comparison.py','common.py','deep_learning.py','vision.py']

def source_hashes():return {p:digest(HERE/p) for p in CORE}

def tensor_digest(state):
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load_projection(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if set(state)!={'weight','bias'} or state['weight'].shape!=(1280,960) or state['bias'].shape!=(1280,):
        raise ValueError('Expected actual MobileNetV3 pretrained classifier.0 weights (960 -> 1280)')
    layer=nn.Linear(960,1280);layer.load_state_dict(state)
    projection=nn.Sequential(layer,nn.Hardswish())
    for p in projection.parameters():p.requires_grad=False
    return projection.eval()

def initialize_weights(out,backbone_path,projection_path=None):
    folder=out/'models';folder.mkdir(parents=True,exist_ok=True)
    backbone_state=torch.load(backbone_path,map_location='cpu',weights_only=True)
    dest=folder/'backbone_imagenet_v2.pt'
    if Path(backbone_path).resolve()!=dest.resolve():shutil.copy2(backbone_path,dest)
    projection_dest=folder/'native_projection.pt'
    if projection_path and Path(projection_path).is_file():
        if Path(projection_path).resolve()!=projection_dest.resolve():shutil.copy2(projection_path,projection_dest)
        prov_path=Path(projection_path).with_name('native_projection_provenance.json')
        provenance=load_json(prov_path) if prov_path.exists() else {'source':'explicit supplied projection; dimensions checked'}
    elif projection_dest.exists():
        p=folder/'native_projection_provenance.json'
        provenance=load_json(p) if p.exists() else {'source':'existing local projection; dimensions checked'}
    else:
        weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2
        state=weights.get_state_dict(progress=True,check_hash=True)
        trunk={k:v for k,v in state.items() if not k.startswith('classifier.')}
        if set(trunk)!=set(backbone_state) or not all(torch.equal(v,backbone_state[k]) for k,v in trunk.items()):
            raise ValueError('Downloaded native head does not belong to the same pretrained backbone')
        projection={k.removeprefix('classifier.0.'):v for k,v in state.items() if k.startswith('classifier.0.')}
        torch.save(projection,projection_dest)
        provenance={'weights':'MobileNet_V3_Large_Weights.IMAGENET1K_V2','source_url':weights.url,
            'backbone_exactly_matches_v3_1':True,'random_initialization_used':False}
    projection=load_projection(projection_dest)
    provenance.update(projection_tensor_sha256=tensor_digest(projection[0].state_dict()),projection_sha256=digest(projection_dest))
    save_json(folder/'native_projection_provenance.json',provenance)
    return backbone_state,projection

class FrozenHeadNet(nn.Module):
    def __init__(self,backbone_state,family='linear',projection=None):
        super().__init__()
        if family not in ['linear','native']:raise ValueError('Torch head must be linear or retained native')
        self.family=family;self.backbone=BottleModel(backbone_state).backbone
        self.projection=projection if family=='native' else nn.Identity()
        if family=='native' and projection is None:raise ValueError('Pretrained native projection is required')
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(1280 if family=='native' else 960,4))
        for p in self.backbone.parameters():p.requires_grad=False
        for p in self.projection.parameters():p.requires_grad=False
    def train(self,mode=True):
        super().train(mode);self.backbone.eval();self.projection.eval();return self
    def from_embeddings(self,z):return self.head(self.projection(z))
    def forward(self,x):return self.from_embeddings(self.backbone(x))

def train_small_output(z,y,lr,epochs,batch,seed,device):
    """Train only dropout + one output layer. The native hidden layer is frozen."""
    seed_all(seed);head=nn.Sequential(nn.Dropout(.2),nn.Linear(z.shape[1],4)).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.001)
    y=torch.as_tensor(y,dtype=torch.long);z=torch.as_tensor(z,dtype=torch.float32)
    counts=torch.bincount(y,minlength=4).float()
    if torch.any(counts==0):raise ValueError('All four classes must occur in each fit fold')
    loss_fn=nn.CrossEntropyLoss(weight=(len(y)/(4*counts)).to(device));gen=torch.Generator().manual_seed(seed)
    history=[]
    for epoch in range(1,epochs+1):
        total=0.;head.train()
        for idx in torch.randperm(len(y),generator=gen).split(batch):
            opt.zero_grad(set_to_none=True);loss=loss_fn(head(z[idx].to(device)),y[idx].to(device));loss.backward();opt.step()
            total+=float(loss.detach())*len(idx)
        history.append({'epoch':epoch,'train_loss':total/len(y)})
    head.cpu().eval();return head,history

def grids():
    return {'linear':[{'lr':.001},{'lr':.003}], 'native':[{'lr':.001},{'lr':.003}],
        # On standardized 960-d vectors gamma='scale' is about 0.00104.
        # Explicit values span smaller/larger bandwidths rather than repeat it.
        'rbf':[{'C':c,'gamma':g} for c in [.1,1.,10.] for g in ['scale',.0001,.01]]}

def new_svm(params):return make_pipeline(StandardScaler(),SVC(kernel='rbf',class_weight='balanced',decision_function_shape='ovr',break_ties=True,**params))

def cv_splits(frame,folds,seeds):
    for seed in seeds:
        for fold,(fit,held) in enumerate(StratifiedKFold(folds,shuffle=True,random_state=seed).split(frame,frame.class_id)):
            yield seed,fold,fit,held

def view_indices(parents,aug_indices,fit,held):
    ti=np.flatnonzero(np.isin(parents,fit));vi=np.flatnonzero(np.isin(parents,held)&(aug_indices==0))
    if set(parents[ti])&set(parents[vi]):raise ValueError('Augmented parent overlaps fit and heldout')
    return ti,vi

def cache_features(root,frame,branch,split,out,backbone,device,size,copies,seed,batch,preprocessing=None):
    path=out/'cache'/f'{branch}_{split}.npz';path.parent.mkdir(exist_ok=True)
    key={'dataset':identity(root),'image_ids':frame.image_id.tolist(),'branch':branch,'size':size,
        'copies':copies,'augmentation_seed':seed,'preprocessing':preprocessing_config(preprocessing),'source_sha256':source_hashes(),
        'backbone_sha256':digest(out/'models/backbone_imagenet_v2.pt')}
    if path.exists():
        with np.load(path,allow_pickle=False) as d:
            if json.loads(str(d['key'].item()))!=key:raise ValueError('Cache provenance changed; choose a new output')
            return d['z'].copy(),d['y'].copy(),d['parents'].copy(),d['augmentation_index'].copy()
    x,y,parents,lineage=image_views(root,frame,branch,size,copies,seed,preprocessing)
    z=embeddings(backbone,x,device,batch).numpy();del x
    lineage.to_csv(out/f'{branch}_{split}_augmentation_lineage.csv',index=False)
    aug=lineage.augmentation_index.to_numpy()
    np.savez_compressed(path,z=z,y=y.numpy(),parents=parents,augmentation_index=aug,key=np.array(json.dumps(key,sort_keys=True)))
    return z,y.numpy(),parents,aug

def projected(z,projection):
    with torch.inference_mode():return projection(torch.as_tensor(z,dtype=torch.float32)).numpy()

def torch_head_predictions(head,z):
    with torch.inference_mode():return head(torch.as_tensor(z,dtype=torch.float32)).argmax(1).numpy()

def train(root,out,device_request='auto',folds=5,seeds=(2026,42,7),epochs=20,batch=16,copies=5,size=224,augmentation_seed=2026,
          backbone_path=None,projection_path=None,preprocessing=None):
    preprocessing=preprocessing_config(preprocessing)
    root,out=Path(root),Path(out)
    if (out/'selected_config.json').exists() or (out/'cv_trials.csv').exists():raise ValueError('Output already contains an experiment; use a fresh directory')
    out.mkdir(parents=True,exist_ok=True);device=choose_device(device_request)
    frame=read_split(root,'train');seeds=list(seeds)
    if len(set(seeds))!=len(seeds):raise ValueError('CV seeds must be unique')
    if not 2<=folds<=frame.class_id.value_counts().min():raise ValueError('Invalid fold count')
    if min(epochs,batch,size)<=0 or copies<0:raise ValueError('Invalid training options')
    plan={'dataset':identity(root),'preprocessing':preprocessing,'families':FAMILIES,'branches':BRANCHES,'grids':grids(),'folds':folds,'cv_seeds':seeds,
        'epochs':epochs,'batch_size':batch,'augmentation_copies':copies,'augmentation_seed':augmentation_seed,'size':size,
        'optimizer':'AdamW','weight_decay':.001,'dropout':.2,'backbone_frozen':True,'native_projection_frozen':True,
        'new_mlp_trained':False,'validation_used_for_selection':False,'test_used_for_selection':False,
        'selection':'Shared hyperparameters per family maximize mean TRAIN-CV macro-F1 across raw/pcd and every seed/fold; accuracy then declaration order on ties.',
        'family_selection':'Highest paired mean TRAIN-CV macro-F1; declaration order on exact ties.',
        'cv_is_nested':False,'overlapping_repeats_are_not_independent_samples':True,'final_refit_seed':2026,
        'same_augmented_parent_set_for_all_classifiers':True,'source_sha256':source_hashes(),'device':str(device)}
    save_json(out/'search_plan.json',plan)
    backbone_state,projection=initialize_weights(out,backbone_path or HERE/'models/backbone_imagenet_v2.pt',projection_path)
    trunk=BottleModel(backbone_state)
    for p in trunk.parameters():p.requires_grad=False
    trunk.eval();rows=[];pred_rows=[];history=[];data={}
    membership=[]
    for seed,fold,fit,held in cv_splits(frame,folds,seeds):
        for role,indices in [('fit',fit),('heldout',held)]:
            membership.extend({'seed':seed,'fold':fold,'role':role,'image_id':frame.iloc[i].image_id} for i in indices)
    pd.DataFrame(membership).to_csv(out/'cv_membership.csv',index=False)
    for branch in BRANCHES:
        print('Caching identical frozen CNN features:',branch,flush=True)
        z,y,parents,aug=cache_features(root,frame,branch,'train',out,trunk,device,size,copies,augmentation_seed,batch,preprocessing)
        zn=projected(z,projection);data[branch]=(z,zn,y,parents,aug)
        for seed,fold,fit,held in cv_splits(frame,folds,seeds):
            ti,vi=view_indices(parents,aug,fit,held)
            for family,grid in grids().items():
                values=zn if family=='native' else z
                for candidate,params in enumerate(grid):
                    if family=='rbf':
                        model=new_svm(params);model.fit(values[ti],y[ti]);pred=model.predict(values[vi])
                    else:
                        model,h=train_small_output(values[ti],y[ti],params['lr'],epochs,batch,seed+fold,device)
                        pred=torch_head_predictions(model,values[vi])
                        history.extend({'branch':branch,'family':family,'candidate':candidate,'seed':seed,'fold':fold,**t} for t in h)
                    m=metrics(y[vi],pred)
                    rows.append({'branch':branch,'family':family,'candidate':candidate,'seed':seed,'fold':fold,
                        'parameters':json.dumps(params,sort_keys=True),'macro_f1':m['macro_f1'],'accuracy':m['accuracy']})
                    pred_rows.extend({'branch':branch,'family':family,'candidate':candidate,'seed':seed,'fold':fold,
                        'image_id':frame.iloc[int(parents[v])].image_id,'true_id':int(t),'predicted_id':int(p)} for v,t,p in zip(vi,y[vi],pred))
            pd.DataFrame(rows).to_csv(out/'cv_trials.csv',index=False)
            print(f'{branch}: matched CV seed={seed} fold={fold+1}/{folds} complete',flush=True)
    table=pd.DataFrame(rows);predictions=pd.DataFrame(pred_rows)
    predictions.to_csv(out/'cv_predictions_all.csv',index=False)
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    means=table.groupby(['family','candidate','parameters'],sort=False)[['macro_f1','accuracy']].mean().reset_index()
    means.to_csv(out/'paired_candidate_scores.csv',index=False)
    config={'dataset':identity(root),'preprocessing':preprocessing,'models':{},'size':size,'augmentation_seed':augmentation_seed,
        'backbone_path':'models/backbone_imagenet_v2.pt','backbone_sha256':digest(out/'models/backbone_imagenet_v2.pt'),
        'projection_path':'models/native_projection.pt','projection_sha256':digest(out/'models/native_projection.pt'),
        'source_sha256':source_hashes(),'new_mlp_trained':False,'selection':'matched_repeated_train_only_cv'}
    selected_rows=[];selected_oof=[];family_scores={};audit=[]
    for family in FAMILIES:
        candidates=means[means.family==family].sort_values(['macro_f1','accuracy','candidate'],ascending=[False,False,True],kind='stable')
        best=candidates.iloc[0];candidate=int(best.candidate);params=json.loads(best.parameters)
        family_scores[family]=float(best.macro_f1)
        selected_rows.append(table[(table.family==family)&(table.candidate==candidate)])
        selected_oof.append(predictions[(predictions.family==family)&(predictions.candidate==candidate)])
        for branch,(z,zn,y,parents,aug) in data.items():
            values=zn if family=='native' else z;name=f'head_{family}_{branch}'
            if family=='rbf':
                model=new_svm(params);model.fit(values,y);path=out/'models'/f'{name}.joblib';joblib.dump(model,path)
                train_pred=model.predict(values[aug==0]);trainable=None
            else:
                model,h=train_small_output(values,y,params['lr'],epochs,batch,2026,device)
                history.extend({'branch':branch,'family':family,'candidate':candidate,'seed':2026,'fold':'final',**t} for t in h)
                path=out/'models'/f'{name}.pt';torch.save({'state_dict':model.state_dict(),'input_dim':values.shape[1],
                    'family':family,'branch':branch,'dropout':.2,'parameters':params},path)
                train_pred=torch_head_predictions(model,values[aug==0]);trainable=sum(p.numel() for p in model.parameters())
                if trainable!=(5124 if family=='native' else 3844):raise ValueError('Unexpected classifier parameter count')
            config['models'][name]={'family':family,'branch':branch,'parameters':params,'input_features':int(values.shape[1]),
                'model_path':'models/'+path.name,'sha256':digest(path),'paired_cv_macro_f1':float(best.macro_f1),
                'trainable_output_parameters':trainable}
            audit.append({'model':name,'trainable_cnn_parameters':0,'trainable_projection_parameters':0,
                'trainable_output_parameters':trainable,'new_mlp_trained':False})
            report_predictions(out,name,'train',frame,train_pred)
    winner=max(FAMILIES,key=lambda f:family_scores[f]);config['selected_family']=winner
    config['paired_family_scores']=family_scores;config['selected_models']=[f'head_{winner}_{b}' for b in BRANCHES]
    save_json(out/'selected_config.json',config)
    chosen=pd.concat(selected_rows);chosen.to_csv(out/'selected_cv_scores.csv',index=False)
    pd.concat(selected_oof).to_csv(out/'selected_oof_predictions.csv',index=False)
    summary=chosen.groupby(['family','branch'],sort=False)[['macro_f1','accuracy']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_') for c in summary.columns];summary.to_csv(out/'cv_summary.csv',index=False)
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    save_json(out/'parameter_audit.json',{'models':audit,'projection_tensor_sha256':tensor_digest(projection[0].state_dict()),
        'backbone_tensor_sha256':tensor_digest(backbone_state),'projection_source':load_json(out/'models/native_projection_provenance.json')})
    print('TRAIN-CV selected family:',winner,family_scores,flush=True)
    evaluate_split(root,out,'val',device_request)
    return config

def load_classifier(out,name):
    out=Path(out);cfg=load_json(out/'selected_config.json')
    if name not in cfg['models']:raise ValueError(f'Unknown model {name}')
    c=cfg['models'][name];path=out/c['model_path']
    if digest(path)!=c['sha256']:raise ValueError('Classifier checkpoint checksum changed')
    if c['family']=='rbf':return joblib.load(path),c,cfg
    saved=torch.load(path,map_location='cpu',weights_only=True)
    head=nn.Sequential(nn.Dropout(saved['dropout']),nn.Linear(saved['input_dim'],4));head.load_state_dict(saved['state_dict'])
    return head.eval(),c,cfg

def load_network(out,name,device='cpu'):
    out=Path(out);head,c,cfg=load_classifier(out,name)
    if c['family']=='rbf':raise ValueError('RBF-SVM has no differentiable torch network; use occlusion')
    for key in ['backbone','projection']:
        if digest(out/cfg[f'{key}_path'])!=cfg[f'{key}_sha256']:raise ValueError(f'{key} checksum changed')
    base=torch.load(out/cfg['backbone_path'],map_location='cpu',weights_only=True)
    projection=load_projection(out/cfg['projection_path']) if c['family']=='native' else None
    network=FrozenHeadNet(base,c['family'],projection);network.head.load_state_dict(head.state_dict())
    return network.to(device).eval(),c,cfg

def scores_from_embeddings(out,name,z):
    head,c,cfg=load_classifier(out,name)
    if c['family']=='rbf':return head.decision_function(z)
    if c['family']=='native':z=projected(z,load_projection(Path(out)/cfg['projection_path']))
    with torch.inference_mode():return head(torch.as_tensor(z,dtype=torch.float32)).numpy()

def evaluate_split(root,out,split,device_request='auto'):
    root,out=Path(root),Path(out);cfg=load_json(out/'selected_config.json')
    if cfg['dataset']!=identity(root):raise ValueError('Dataset changed after selection')
    if cfg['source_sha256']!=source_hashes():raise ValueError('Source changed after training; choose a new output')
    frame=read_split(root,split);device=choose_device(device_request)
    backbone_state=torch.load(out/cfg['backbone_path'],map_location='cpu',weights_only=True);trunk=BottleModel(backbone_state).eval()
    for branch in BRANCHES:
        z,_,_,_=cache_features(root,frame,branch,split,out,trunk,device,cfg['size'],0,cfg['augmentation_seed'],16,cfg.get('preprocessing'))
        for name,c in cfg['models'].items():
            if c['branch']!=branch:continue
            scores=scores_from_embeddings(out,name,z);pred=scores.argmax(1)
            report_predictions(out,name,split,frame,pred)
            np.save(out/f'{name}_{split}_scores.npy',scores)

def verify(root,out,device_request='auto'):
    root,out=Path(root),Path(out);cfg=load_json(out/'selected_config.json');val=read_split(root,'val');device=choose_device(device_request)
    checks=[]
    for branch in BRANCHES:
        with np.load(out/'cache'/f'{branch}_val.npz',allow_pickle=False) as d:z=d['z']
        x,_,_,_=image_views(root,val,branch,cfg['size'],0,cfg['augmentation_seed'],cfg.get('preprocessing'))
        for name,c in cfg['models'].items():
            if c['branch']!=branch:continue
            logits=scores_from_embeddings(out,name,z);saved=pd.read_csv(out/f'{name}_val_predictions.csv')
            if saved.image_id.tolist()!=val.image_id.tolist() or not np.array_equal(np.array(CLASSES)[logits.argmax(1)],saved.predicted_label):
                raise ValueError(f'Checkpoint prediction mismatch: {name}')
            if c['family']!='rbf':
                model,_,_=load_network(out,name,device);parts=[]
                with torch.inference_mode():
                    for ids in torch.arange(len(x)).split(16):parts.append(model(x[ids].to(device)).cpu().numpy())
                actual=np.concatenate(parts)
                np.testing.assert_allclose(actual,logits,atol=2e-5,rtol=2e-5)
                if not np.array_equal(actual.argmax(1),logits.argmax(1)):raise ValueError('Image pipeline and cached embedding predictions differ')
                if any(p.requires_grad for p in model.backbone.parameters()) or any(p.requires_grad for p in model.projection.parameters()):
                    raise ValueError('Backbone/projection unexpectedly trainable')
            checks.append({'model':name,'validation_predictions_matched':len(val),'image_embedding_equivalence':c['family']!='rbf'})
    membership=pd.read_csv(out/'cv_membership.csv');train_ids=set(read_split(root,'train').image_id)
    for (seed,fold),g in membership.groupby(['seed','fold']):
        fit=set(g[g.role=='fit'].image_id);held=set(g[g.role=='heldout'].image_id)
        if fit&held or fit|held!=train_ids:raise ValueError('CV membership overlap/incomplete coverage')
    oof=pd.read_csv(out/'selected_oof_predictions.csv')
    for _,g in oof.groupby(['seed','branch','family']):
        if g.image_id.duplicated().any() or set(g.image_id)!=train_ids:raise ValueError('OOF parent coverage mismatch')
    # Feature cache must contain the same parent augmentation membership for both branches.
    with np.load(out/'cache/raw_train.npz') as a,np.load(out/'cache/pcd_train.npz') as b:
        if not np.array_equal(a['parents'],b['parents']) or not np.array_equal(a['augmentation_index'],b['augmentation_index']):
            raise ValueError('Raw/PCD augmentation parents differ')
    projection=load_projection(out/cfg['projection_path'])
    audit=load_json(out/'parameter_audit.json')
    if tensor_digest(projection[0].state_dict())!=audit['projection_tensor_sha256']:raise ValueError('Frozen pretrained projection changed')
    summary={'models':checks,'validation_predictions_matched':sum(c['validation_predictions_matched'] for c in checks),
        'fold_parents_disjoint':True,'same_parent_augmentation_for_raw_pcd':True,'all_oof_originals_once_per_seed':True,
        'pretrained_projection_unchanged':True,'new_mlp_trained':False,'test_used':False}
    save_json(out/'verification.json',summary);print('Verification passed:',summary['validation_predictions_matched'],'validation predictions',flush=True)
    return summary

def lock(root,out):
    out=Path(out);cfg=load_json(out/'selected_config.json')
    if cfg['dataset']!=identity(root) or cfg['source_sha256']!=source_hashes():raise ValueError('Dataset/source changed')
    if not (out/'verification.json').exists():raise ValueError('Verify checkpoints before locking')
    save_json(out/'selection_lock.json',{'dataset':identity(root),'source_sha256':source_hashes(),
        'selected_config_sha256':digest(out/'selected_config.json'),'selected_models':cfg['selected_models'],
        'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'test_used_by_selection_code':False,'test_independent_of_research_hypotheses':False})

def test(root,out,device_request='auto'):
    out=Path(out)
    if (out/'test_receipt.json').exists():raise ValueError('Test already evaluated; use existing results')
    conf=load_json(out/'selection_lock.json')
    if conf['dataset']!=identity(root) or conf['source_sha256']!=source_hashes() or conf['selected_config_sha256']!=digest(out/'selected_config.json'):
        raise ValueError('Selection lock no longer matches')
    evaluate_split(root,out,'test',device_request)
    save_json(out/'test_receipt.json',{'scope':'exploratory follow-up on previously inspected test; not an independent improvement estimate',
        'models_evaluated':6,'selection_lock_sha256':digest(out/'selection_lock.json'),
        'evaluated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})

def predict(image,out,model='all',device_request='auto'):
    out=Path(out);cfg=load_json(out/'selected_config.json');device=choose_device(device_request)
    rgb=load_rgb(image,1024);state=torch.load(out/cfg['backbone_path'],map_location='cpu',weights_only=True)
    trunk=BottleModel(state).to(device).eval();names=list(cfg['models']) if model=='all' else cfg['selected_models'] if model=='selected' else [model]
    result={}
    for branch in BRANCHES:
        selected=[n for n in names if n in cfg['models'] and cfg['models'][n]['branch']==branch]
        if not selected:continue
        im=prepare(rgb,'roi',cfg.get('preprocessing'))[0] if branch=='pcd' else rgb;x=normalize(np.stack([letterbox(im,cfg['size'])])).to(device)
        with torch.inference_mode():z=trunk.backbone(x).cpu().numpy()
        for name in selected:
            scores=scores_from_embeddings(out,name,z)[0];c=cfg['models'][name]
            item={'label':CLASSES[int(scores.argmax())],'family':c['family'],'selected_by_cv':name in cfg['selected_models']}
            if c['family']=='rbf':item['decision_scores']=dict(zip(CLASSES,map(float,scores)));item['scores_are_probabilities']=False
            else:
                p=np.exp(scores-scores.max());p/=p.sum();item['softmax']=dict(zip(CLASSES,map(float,p)))
            result[name]=item
    if len(result)!=len(names):raise ValueError('Unknown model requested')
    return result

def report(out):
    out=Path(out);rows=[]
    for path in out.glob('head_*_metrics.json'):
        for split in ['train','val','test']:
            suffix=f'_{split}_metrics.json'
            if path.name.endswith(suffix):
                m=load_json(path);rows.append({'model':path.name[:-len(suffix)],'split':split,'n':m['n'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1']});break
    d=pd.DataFrame(rows).sort_values(['model','split']);d.to_csv(out/'comparison.csv',index=False)
    cfg=load_json(out/'selected_config.json');cv=pd.read_csv(out/'cv_summary.csv')
    def md(frame):
        return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
    counts={split: int(d.loc[d.split==split,'n'].iloc[0]) for split in d.split.unique()}
    prep=preprocessing_config(cfg.get('preprocessing'))
    text=[f"# Retained native head and RBF-SVM — {cfg['dataset']['version']}\n",
        'No custom MLP was trained. CNN and native pretrained projection are frozen. All three classifier families use identical images, augmentation parents, and repeated TRAIN-CV folds.\n',
        f"Selected paired family from TRAIN CV: **{cfg['selected_family']}**. Selected models: {', '.join(cfg['selected_models'])}.\n",
        '## TRAIN-only selection CV\n',md(cv),
        '\nSD is variation across overlapping seed/fold scores, not a confidence interval. CV scores were used for tuning and are not unbiased nested-CV performance estimates.\n',
        '## All final results\n',md(d),
        f'\nReported split counts: {counts}. Dataset is a resplit including previously used photos. Every test result is exploratory. Highest test score does not replace the predeclared CV selection.\n',
        '## Architectures\n',
        '- Linear: pretrained frozen CNN → GAP 960 → dropout 0.2 → Linear(960,4); 3,844 trainable output parameters.\n'
        '- Native: same frozen CNN → GAP 960 → actual frozen pretrained Linear(960,1280) → Hardswish → dropout 0.2 → new Linear(1280,4); 5,124 trainable output parameters.\n'
        '- RBF: same CNN GAP 960 → fold-fitted StandardScaler → class-balanced RBF-SVM. Decision scores are not calibrated probabilities.\n',
        'Native and linear train for a fixed 20 epochs by default, no heldout early stopping. Hyperparameters are shared across raw/PCD within each family and selected using the paired mean CV macro-F1. Final refit seed is fixed to 2026; seeds were not selected by their score.\n',
        f"Raw uses the full RGB image with letterbox. PCD uses bottle ROI/alignment, with CLAHE-before-Canny clip {prep['clahe_edge']:g}, tile {prep['tile']}. Crops retain original RGB pixels. Input is {cfg['size']}×{cfg['size']}, ImageNet-normalized.\n",
        'Checkpoint reload and image-vs-embedding equivalence: `verification.json`. Source/selection integrity: `search_plan.json`, `selection_lock.json`, `test_receipt.json`. Full source and dataset provenance are preserved.\n']
    (out/'HEAD_COMPARISON_REPORT.md').write_text('\n'.join(text)+'\n')
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all','train','verify','lock','test','explain','report','predict'],nargs='?',default='all')
    p.add_argument('--data',default=str(HERE/'data/comvis_dataset_403030'));p.add_argument('--output',default=str(HERE/'runs'/datetime.datetime.now().strftime('heads_%Y%m%d_%H%M%S')))
    p.add_argument('--device',default='auto');p.add_argument('--folds',type=int,default=5);p.add_argument('--cv-seeds',type=int,nargs='+',default=[2026,42,7])
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--size',type=int,default=224)
    p.add_argument('--augmentation-copies',type=int,default=5);p.add_argument('--augmentation-seed',type=int,default=2026)
    p.add_argument('--backbone',default=str(HERE/'models/backbone_imagenet_v2.pt'))
    p.add_argument('--projection',default=str(HERE/'models/native_projection.pt'))
    p.add_argument('--importance-repeats',type=int,default=10);p.add_argument('--evaluate-test',action='store_true')
    p.add_argument('--clahe-edge',type=float,default=None);p.add_argument('--clahe-tile',type=int,default=None)
    p.add_argument('--image');p.add_argument('--model',default='all')
    a=p.parse_args();out=Path(a.output).resolve();root=Path(a.data).resolve()
    saved=load_json(out/'selected_config.json') if (out/'selected_config.json').exists() else None
    prep=preprocessing_config(saved.get('preprocessing') if saved else None)
    if a.clahe_edge is not None:prep['clahe_edge']=a.clahe_edge
    if a.clahe_tile is not None:prep['tile']=a.clahe_tile
    try:prep=preprocessing_config(prep)
    except ValueError as e:p.error(str(e))
    if saved and prep!=preprocessing_config(saved.get('preprocessing')):p.error('Preprocessing differs from saved run')
    if a.stage=='predict':
        if not a.image:p.error('--image is required')
        print(json.dumps(predict(a.image,out,a.model,a.device),indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    class Tee:
        def __init__(self,stream,file):self.stream,self.file=stream,file
        def write(self,s):self.stream.write(s);self.file.write(s);self.file.flush()
        def flush(self):self.stream.flush();self.file.flush()
    stdout,stderr=sys.stdout,sys.stderr;start=time.perf_counter()
    with (out/'run.log').open('a') as log:
        sys.stdout=Tee(stdout,log);sys.stderr=Tee(stderr,log)
        try:
            save_json(out/f'command_{a.stage}.json',{'argv':sys.argv,'options':vars(a)})
            save_json(out/f'environment_{a.stage}.json',{'python':platform.python_version(),'platform':platform.platform(),
                'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'packages':{k:version(k) for k in ['torch','torchvision','numpy','pandas','scikit-learn','opencv-python-headless','joblib']}})
            if a.stage in ['all','train']:
                train(root,out,a.device,a.folds,a.cv_seeds,a.epochs,a.batch_size,a.augmentation_copies,a.size,a.augmentation_seed,a.backbone,a.projection,prep)
            if a.stage in ['all','verify']:verify(root,out,a.device)
            if a.stage in ['all','explain']:
                from head_explain import run as explain
                explain(root,out,a.device,a.importance_repeats)
            if a.stage=='lock' or (a.stage=='all' and a.evaluate_test):lock(root,out)
            if a.stage=='test' or (a.stage=='all' and a.evaluate_test):test(root,out,a.device)
            if (out/'selected_config.json').exists():print(report(out).to_string(index=False),flush=True)
            save_json(out/f'status_{a.stage}.json',{'status':'completed','elapsed_seconds':time.perf_counter()-start})
        except Exception as e:
            save_json(out/f'status_{a.stage}.json',{'status':'failed','error':str(e),'elapsed_seconds':time.perf_counter()-start})
            traceback.print_exc();raise
        finally:sys.stdout,sys.stderr=stdout,stderr

if __name__=='__main__':main()
