"""Train-only CV of frozen and genuinely partially fine-tuned MobileNetV3.

Both full-image (raw) and cap-anchored ROI (pcd) receive paired augmentation.
CV selects one shared strategy across the pair. Validation never stops training.
"""
from __future__ import annotations
import copy,random,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from PIL import Image,ImageEnhance,ImageFilter
from torchvision.models import mobilenet_v3_large,MobileNet_V3_Large_Weights
from sklearn.model_selection import StratifiedKFold
from common import CLASSES,load_rgb,read_split,save_json,load_json,metrics,report_predictions,identity,digest
from vision import prepare,letterbox,preprocessing_config

MEAN=torch.tensor([.485,.456,.406])[None,:,None,None]
STD=torch.tensor([.229,.224,.225])[None,:,None,None]

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def choose_device(name='auto'):
    torch.set_num_threads(4)
    if name=='auto':return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch or use --device cpu.')
    return torch.device(name)

def normalize(images):
    x=torch.as_tensor(np.asarray(images).copy()).permute(0,3,1,2).float()/255
    return (x-MEAN)/STD

class BottleModel(nn.Module):
    def __init__(self,backbone_state=None,dropout=.2):
        super().__init__()
        self.backbone=mobilenet_v3_large(weights=None)
        self.backbone.classifier=nn.Identity()
        if backbone_state is not None:self.backbone.load_state_dict(backbone_state)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(960,4))
    def forward(self,x):return self.head(self.backbone(x))

def pretrained_state(path):
    path=Path(path)
    if not path.exists():
        b=mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2);b.classifier=nn.Identity()
        path.parent.mkdir(parents=True,exist_ok=True);torch.save(b.state_dict(),path)
    return torch.load(path,map_location='cpu',weights_only=True)

def image_views(root,frame,branch,size=224,copies=5,seed=2026,preprocessing=None):
    images=[];targets=[];parents=[];lineage=[]
    for i,r in enumerate(frame.to_dict('records')):
        rgb=load_rgb(Path(root)/r['image_path'],1024)
        if branch=='pcd':rgb=prepare(rgb,'roi',preprocessing)[0]
        base=Image.fromarray(letterbox(rgb,size))
        for aug in range(copies+1):
            # Same parameters for full-image/ROI branches and every CV run.
            rng=np.random.default_rng(seed+i*1009+aug*9176)
            b,c,angle,tx,ty=(1.,1.,0.,0,0) if aug==0 else (
                float(rng.uniform(.85,1.15)),float(rng.uniform(.9,1.1)),float(rng.uniform(-6,6)),
                int(rng.uniform(-.02,.02)*size),int(rng.uniform(-.02,.02)*size))
            im=ImageEnhance.Contrast(ImageEnhance.Brightness(base).enhance(b)).enhance(c)
            if aug:im=im.rotate(angle,Image.Resampling.BILINEAR,translate=(tx,ty),fillcolor=(128,128,128))
            blur_radius=float(rng.uniform(.1,.7)) if aug and rng.random()<.5 else 0.
            noise_std=float(rng.uniform(1.,6.)) if aug and rng.random()<.6 else 0.
            if blur_radius:im=im.filter(ImageFilter.GaussianBlur(blur_radius))
            if noise_std:
                noisy=np.asarray(im).astype(np.float32)+rng.normal(0,noise_std,(*im.size[::-1],3))
                im=Image.fromarray(np.clip(np.rint(noisy),0,255).astype(np.uint8))
            images.append(np.array(im));targets.append(int(r['class_id']));parents.append(i)
            lineage.append({'image_id':r['image_id'],'parent_index':i,'augmentation_index':aug,
                'brightness':b,'contrast':c,'rotation_deg':angle,'translate_x':tx,'translate_y':ty,
                'blur_radius_px':blur_radius,'noise_std_0_255':noise_std})
    return normalize(np.stack(images)),torch.tensor(targets),np.array(parents),pd.DataFrame(lineage)

def embeddings(model,x,device,batch=16):
    model.to(device).eval();out=[]
    with torch.inference_mode():
        for ids in torch.arange(len(x)).split(batch):out.append(model.backbone(x[ids].to(device)).cpu())
    return torch.cat(out)

def train_head(features,y,lr,epochs,batch,device,seed):
    seed_all(seed);head=nn.Sequential(nn.Dropout(.2),nn.Linear(960,4)).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.001)
    counts=torch.bincount(y,minlength=4).float();weight=len(y)/(4*counts)
    loss_fn=nn.CrossEntropyLoss(weight=weight.to(device));history=[]
    gen=torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        head.train();total=0
        for idx in torch.randperm(len(y),generator=gen).split(batch):
            opt.zero_grad();loss=loss_fn(head(features[idx].to(device)),y[idx].to(device));loss.backward();opt.step()
            total+=float(loss.detach())*len(idx)
        history.append({'phase':'head','epoch':epoch+1,'train_loss':total/len(y)})
    return {k:v.detach().cpu().clone() for k,v in head.state_dict().items()},history

def configure_partial(model,blocks=2):
    for p in model.backbone.parameters():p.requires_grad=False
    for block in list(model.backbone.features.children())[-blocks:]:
        for p in block.parameters():p.requires_grad=True
    for p in model.head.parameters():p.requires_grad=True

def finetune(model,x,y,device,epochs=8,batch=16,blocks=2,lr=1e-5,head_lr=1e-4,seed=2026):
    seed_all(seed);configure_partial(model,blocks);model.to(device)
    opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':lr},
        {'params':model.head.parameters(),'lr':head_lr}],weight_decay=.001)
    counts=torch.bincount(y,minlength=4).float();loss_fn=nn.CrossEntropyLoss(weight=(len(y)/(4*counts)).to(device))
    amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
    gen=torch.Generator().manual_seed(seed);history=[]
    # One actually trainable tensor is audited before/after, not a configuration flag.
    key=next(k for k,p in model.backbone.named_parameters() if p.requires_grad)
    before=dict(model.backbone.named_parameters())[key].detach().cpu().clone()
    bn_before={k:v.detach().cpu().clone() for k,v in model.named_buffers() if 'running_' in k}
    for epoch in range(epochs):
        model.train()
        # Small-batch running statistics stay at pretrained values. Affine BN
        # parameters in unfrozen blocks may still learn; this is intentional.
        for module in model.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
        total=0.;start=time.perf_counter()
        for idx in torch.randperm(len(y),generator=gen).split(batch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                loss=loss_fn(model(x[idx].to(device)),y[idx].to(device))
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=float(loss.detach())*len(idx)
        history.append({'phase':'partial','epoch':epoch+1,'train_loss':total/len(y),'seconds':time.perf_counter()-start})
        print(f'  partial epoch {epoch+1}/{epochs}: loss={total/len(y):.4f}',flush=True)
    after=dict(model.backbone.named_parameters())[key].detach().cpu()
    delta=float((after-before).abs().max())
    if delta==0:raise RuntimeError('Fine-tuning did not change the unfrozen backbone tensor')
    unchanged=all(torch.equal(v,dict(model.named_buffers())[k].detach().cpu()) for k,v in bn_before.items())
    if not unchanged:raise RuntimeError('BatchNorm running statistics unexpectedly changed')
    audit={'tensor_checked':key,'max_abs_update':delta,'bn_running_statistics_unchanged':unchanged,
        'trainable_backbone_parameters':sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
        'trainable_head_parameters':sum(p.numel() for p in model.head.parameters())}
    model.cpu();return model,history,audit

def predict_tensor(model,x,device,batch=16):
    model.to(device).eval();probs=[]
    with torch.inference_mode():
        for ids in torch.arange(len(x)).split(batch):probs.append(model(x[ids].to(device)).softmax(1).cpu())
    return torch.cat(probs).numpy()

def run_cv(root,output,device_request='auto',size=224,folds=3,head_epochs=20,fine_epochs=8,batch=16,copies=5,blocks=2,seed=2026,backbone=None,preprocessing=None):
    preprocessing=preprocessing_config(preprocessing)
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True);(output/'models').mkdir(exist_ok=True)
    device=choose_device(device_request);seed_all(seed)
    source=Path(backbone) if backbone else Path(__file__).parent/'models/backbone_imagenet_v2.pt'
    base=pretrained_state(source)
    saved_backbone=output/'models/backbone_imagenet_v2.pt';torch.save(base,saved_backbone)
    frame=read_split(root,'train');cv=list(StratifiedKFold(folds,shuffle=True,random_state=seed).split(frame,frame.class_id))
    strategy_names=['frozen_lr001','frozen_lr003','partial']
    plan={'dataset':identity(root),'preprocessing':preprocessing,'seed':seed,'folds':folds,'size':size,'head_epochs':head_epochs,
        'fine_epochs':fine_epochs,'batch_size':batch,'augmentation_copies':copies,'unfreeze_last_blocks':blocks,
        'head_learning_rates':[.001,.003],'fine_backbone_lr':1e-5,'fine_head_lr':1e-4,'weight_decay':.001,
        'dropout':.2,'partial_initialized_from_head_lr':.003,'bn_running_stats':'frozen','device':str(device),
        'selection':'mean TRAIN-CV macro-F1 across raw and pcd; declaration order on ties',
        'validation_used_for_selection':False,'test_used_for_selection':False,'cv_is_nested':False,
        'fixed_epochs_no_holdout_checkpoint_selection':True,'paired_geometric_augmentation':True}
    save_json(output/'dl_search_plan.json',plan)
    rows=[];histories=[];final_cfg={'dataset':identity(root),'preprocessing':preprocessing,'models':{},'size':size,'seed':seed,
        'backbone_path':'models/backbone_imagenet_v2.pt','backbone_sha256':digest(saved_backbone)}
    members=[]
    for fold,(it,iv) in enumerate(cv):
        for role,ids in [('fit',it),('heldout',iv)]:members.extend({'fold':fold,'role':role,'image_id':frame.iloc[i].image_id} for i in ids)
    pd.DataFrame(members).to_csv(output/'dl_cv_membership.csv',index=False)
    for branch in ['raw','pcd']:
        print(f'Preparing {branch} image views on {device}',flush=True)
        x,y,parents,lineage=image_views(root,frame,branch,size,copies,seed,preprocessing)
        lineage.to_csv(output/f'{branch}_augmentation_lineage.csv',index=False)
        frozen=BottleModel(base);features=embeddings(frozen,x,device,batch);del frozen
        for fold,(it,iv) in enumerate(cv):
            ti=np.flatnonzero(np.isin(parents,it));vi=np.flatnonzero(np.isin(parents,iv)&(lineage.augmentation_index.to_numpy()==0))
            assert not set(parents[ti])&set(parents[vi])
            head_state=None
            for lr,tag in [(.001,'frozen_lr001'),(.003,'frozen_lr003')]:
                state,history=train_head(features[ti],y[ti],lr,head_epochs,batch,device,seed+fold)
                head=nn.Sequential(nn.Dropout(.2),nn.Linear(960,4));head.load_state_dict(state);head.eval()
                with torch.inference_mode():pred=head(features[vi]).argmax(1).numpy()
                m=metrics(y[vi].numpy(),pred);rows.append({'branch':branch,'strategy':tag,'fold':fold,**{k:m[k] for k in ['macro_f1','accuracy']}})
                histories.extend({'branch':branch,'strategy':tag,'fold':fold,**h} for h in history)
                if lr==.003:head_state=state
            model=BottleModel(base);model.head.load_state_dict(head_state)
            print(f'{branch} CV fold {fold+1}/{folds}: partial fine-tuning',flush=True)
            model,history,weight_audit=finetune(model,x[ti],y[ti],device,fine_epochs,batch,blocks,seed=seed+fold)
            probs=predict_tensor(model,x[vi],device,batch);m=metrics(y[vi].numpy(),probs.argmax(1))
            rows.append({'branch':branch,'strategy':'partial','fold':fold,**{k:m[k] for k in ['macro_f1','accuracy']}})
            histories.extend({'branch':branch,'strategy':'partial','fold':fold,**h} for h in history)
            save_json(output/f'backbone_update_{branch}_fold{fold}.json',weight_audit)
            pd.DataFrame(rows).to_csv(output/'dl_cv_trials.csv',index=False)
            pd.DataFrame(histories).to_csv(output/'dl_training_history.csv',index=False)
            del model
        # Refit each predeclared strategy on all TRAIN originals and views.
        # All strategies retained transparently; only CV marks the selected pair.
        final_head=None
        for lr,tag in [(.001,'frozen_lr001'),(.003,'frozen_lr003')]:
            state,history=train_head(features,y,lr,head_epochs,batch,device,seed)
            name=f'dl_{branch}_{tag}';path=output/'models'/f'{name}.pt'
            torch.save({'head_state':state,'dropout':.2,'strategy':tag,'branch':branch,'size':size},path)
            final_cfg['models'][name]={'branch':branch,'strategy':tag,'model_path':f'models/{name}.pt','sha256':digest(path),'full_state':False}
            histories.extend({'branch':branch,'strategy':tag,'fold':'final',**h} for h in history)
            if lr==.003:final_head=state
        model=BottleModel(base);model.head.load_state_dict(final_head)
        print(f'{branch}: final partial fine-tuning on all TRAIN photos',flush=True)
        model,history,weight_audit=finetune(model,x,y,device,fine_epochs,batch,blocks,seed=seed)
        name=f'dl_{branch}_partial';path=output/'models'/f'{name}.pt'
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'dropout':.2,'strategy':'partial','branch':branch,'size':size},path)
        final_cfg['models'][name]={'branch':branch,'strategy':'partial','model_path':f'models/{name}.pt','sha256':digest(path),'full_state':True}
        save_json(output/f'backbone_update_{branch}_final.json',weight_audit)
        histories.extend({'branch':branch,'strategy':'partial','fold':'final',**h} for h in history)
        del model,x,features
    trials=pd.DataFrame(rows)
    summary=trials.groupby(['strategy','branch'],sort=False)[['macro_f1','accuracy']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(output/'dl_cv_summary.csv',index=False)
    scores={tag:float(trials[trials.strategy==tag].macro_f1.mean()) for tag in strategy_names}
    selected=max(strategy_names,key=lambda tag:scores[tag]);final_cfg['selected_strategy']=selected;final_cfg['paired_cv_scores']=scores
    final_cfg['selected_models']=[f'dl_raw_{selected}',f'dl_pcd_{selected}']
    save_json(output/'dl_selected_config.json',final_cfg)
    pd.DataFrame(histories).to_csv(output/'dl_training_history.csv',index=False)
    print('Selected DL strategy from TRAIN CV:',selected,scores,flush=True)
    for split in ['train','val']:evaluate_models(root,output,split,device_request)
    return final_cfg

def load_model(output,name,device='cpu'):
    output=Path(output);cfg=load_json(output/'dl_selected_config.json');c=cfg['models'][name];path=output/c['model_path']
    if digest(path)!=c['sha256']:raise ValueError('Model checksum mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if c['full_state']:
        model=BottleModel();model.load_state_dict(saved['state_dict'])
    else:
        bp=output/cfg['backbone_path']
        if digest(bp)!=cfg['backbone_sha256']:raise ValueError('Backbone checksum mismatch')
        model=BottleModel(torch.load(bp,map_location='cpu',weights_only=True));model.head.load_state_dict(saved['head_state'])
    return model.to(device).eval(),c,cfg

def evaluate_models(root,output,split='test',device_request='auto'):
    device=choose_device(device_request);cfg=load_json(Path(output)/'dl_selected_config.json');frame=read_split(root,split)
    if cfg['dataset']!=identity(root):raise ValueError('Dataset changed')
    for branch in ['raw','pcd']:
        x,y,_,_=image_views(root,frame,branch,cfg['size'],0,cfg['seed'],cfg.get('preprocessing'))
        for name,c in cfg['models'].items():
            if c['branch']!=branch:continue
            model,_,_=load_model(output,name,device);prob=predict_tensor(model,x,device)
            report_predictions(output,name,split,frame,prob.argmax(1));del model
