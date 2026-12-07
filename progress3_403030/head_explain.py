"""Validation-only explanations for v3.2; no fitting or test-based selection."""
from pathlib import Path
import numpy as np,pandas as pd,torch,cv2
from PIL import Image,ImageDraw
from common import CLASSES,load_json,save_json,read_split,load_rgb
from deep_learning import choose_device,BottleModel,image_views,embeddings
from head_comparison import load_classifier,load_network,load_projection
from vision import prepare,letterbox

def macro_f1(y,p):
    cm=np.bincount(np.asarray(y)*4+np.asarray(p),minlength=16).reshape(4,4);denom=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*np.diag(cm),denom,out=np.zeros(4,dtype=float),where=denom>0).mean())

def embedding_scorer(out,name):
    head,c,cfg=load_classifier(out,name)
    if c['family']=='rbf':return head.decision_function
    projection=load_projection(Path(out)/cfg['projection_path']) if c['family']=='native' else torch.nn.Identity()
    def score(z):
        with torch.inference_mode():return head(projection(torch.as_tensor(z,dtype=torch.float32))).numpy()
    return score

def panel(original,heat,title,detail):
    size=original.shape[0]
    colors=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    overlay=np.uint8(original*.6+colors*.4)
    im=Image.new('RGB',(size*2,size+38),'white');im.paste(Image.fromarray(original),(0,0));im.paste(Image.fromarray(overlay),(size,0))
    draw=ImageDraw.Draw(im);draw.text((3,size+2),title,fill='black');draw.text((3,size+20),detail,fill='black')
    return im

def save_contact(tiles,path):
    canvas=Image.new('RGB',(1200,180*((len(tiles)+3)//4)),'white')
    for i,tile in enumerate(tiles):
        thumb=tile.copy();thumb.thumbnail((300,180));canvas.paste(thumb,((i%4)*300,(i//4)*180))
    canvas.save(path)

def run(root,out,device_request='auto',repeats=10,channel_block=32):
    root,out=Path(root),Path(out);cfg=load_json(out/'selected_config.json');folder=out/'importance';folder.mkdir(exist_ok=True)
    val=read_split(root,'val');truth=val.class_id.to_numpy();device=choose_device(device_request)
    rng=np.random.default_rng(2026);permutations=[rng.permutation(len(val)) for _ in range(repeats)]
    backbone=torch.load(out/cfg['backbone_path'],map_location='cpu',weights_only=True)
    records=[];occlusion_rows=[]
    for branch in ['raw','pcd']:
        with np.load(out/'cache'/f'{branch}_val.npz',allow_pickle=False) as data:z=data['z']
        x,_,_,_=image_views(root,val,branch,cfg['size'],0,cfg['augmentation_seed'],cfg.get('preprocessing'))
        pictures=[]
        for row in val.to_dict('records'):
            rgb=load_rgb(root/row['image_path'],1024)
            if branch=='pcd':rgb=prepare(rgb,'roi',cfg.get('preprocessing'))[0]
            pictures.append(letterbox(rgb,cfg['size']))
        for name,c in cfg['models'].items():
            if c['branch']!=branch:continue
            score=embedding_scorer(out,name);original_scores=score(z);pred=original_scores.argmax(1)
            baseline=macro_f1(truth,pred);importance=[]
            # All families are perturbed in the SAME 960-dimensional CNN space.
            # Blocks are arbitrary channel indices, not physical bottle parts.
            for start in range(0,z.shape[1],channel_block):
                stop=min(z.shape[1],start+channel_block);drops=[]
                for perm in permutations:
                    changed=z.copy();changed[:,start:stop]=z[perm,start:stop]
                    drops.append(baseline-macro_f1(truth,score(changed).argmax(1)))
                importance.append({'channel_start':start,'channel_stop_exclusive':stop,
                    'mean_macro_f1_drop':float(np.mean(drops)),'std_macro_f1_drop':float(np.std(drops))})
            pd.DataFrame(importance).sort_values('mean_macro_f1_drop',ascending=False).to_csv(folder/f'{name}_channel_blocks.csv',index=False)
            destination=folder/name;destination.mkdir(exist_ok=True);tiles=[]
            if c['family']!='rbf':
                network,_,_=load_network(out,name,device)
                for i,row in enumerate(val.to_dict('records')):
                    captured={}
                    def hook(_module,_inputs,value):captured['activation']=value;value.retain_grad()
                    handle=network.backbone.features[-1].register_forward_hook(hook)
                    xx=x[i:i+1].to(device).requires_grad_(True);network.zero_grad(set_to_none=True)
                    logits=network(xx);target=int(logits.argmax(1));logits[0,target].backward()
                    activation=captured['activation'];weights=activation.grad.mean((2,3),keepdim=True)
                    cam=torch.relu((weights*activation).sum(1))[0].detach().cpu().numpy()
                    native_shape=list(cam.shape);cam=cv2.resize(cam,(cfg['size'],cfg['size']));cam/=max(float(cam.max()),1e-8)
                    im=panel(pictures[i],cam,row['source_filename'],f"true={row['class_name']} pred={CLASSES[target]}")
                    im.save(destination/f"{row['image_id']}.jpg");tiles.append(im);handle.remove()
                    records.append({'model':name,'image_id':row['image_id'],'source_filename':row['source_filename'],
                        'true_label':row['class_name'],'prediction':CLASSES[target],'method':'gradcam','native_heatmap_shape':str(native_shape)})
                del network
                save_contact(tiles,folder/f'{name}_gradcam_contact.jpg')
            else:
                # sklearn SVC does not expose the CNN autograd graph. Report an
                # actual input-occlusion sensitivity map rather than fake Grad-CAM.
                trunk=BottleModel(backbone).to(device).eval()
                for p in trunk.parameters():p.requires_grad=False
                size=cfg['size'];bounds=np.linspace(0,size,5,dtype=int)
                mean=torch.tensor([.485,.456,.406]).view(3,1,1);std=torch.tensor([.229,.224,.225]).view(3,1,1)
                fill=(128/255-mean)/std
                for i,row in enumerate(val.to_dict('records')):
                    views=[x[i].clone()]
                    for gy in range(4):
                        for gx in range(4):
                            xx=x[i].clone();xx[:,bounds[gy]:bounds[gy+1],bounds[gx]:bounds[gx+1]]=fill
                            views.append(xx)
                    zz=embeddings(trunk,torch.stack(views),device,16).numpy();scores=score(zz)
                    target=int(scores[0].argmax());drop=(scores[0,target]-scores[1:,target]).reshape(4,4)
                    np.save(destination/f"{row['image_id']}_signed_occlusion.npy",drop)
                    positive=np.maximum(drop,0);heat=cv2.resize(positive,(size,size),interpolation=cv2.INTER_NEAREST)
                    heat/=max(float(heat.max()),1e-8)
                    im=panel(pictures[i],heat,row['source_filename'],f"true={row['class_name']} pred={CLASSES[target]}")
                    im.save(destination/f"{row['image_id']}.jpg");tiles.append(im)
                    records.append({'model':name,'image_id':row['image_id'],'source_filename':row['source_filename'],
                        'true_label':row['class_name'],'prediction':CLASSES[target],'method':'input_occlusion_decision_score','native_heatmap_shape':'[4,4]'})
                    occlusion_rows.extend({'model':name,'image_id':row['image_id'],'grid_y':gy,'grid_x':gx,
                        'target_label':CLASSES[target],'decision_score_drop':float(drop[gy,gx])} for gy in range(4) for gx in range(4))
                del trunk
                save_contact(tiles,folder/f'{name}_occlusion_contact.jpg')
            print('Validation explanations complete:',name,flush=True)
    pd.DataFrame(records).to_csv(folder/'visual_explanation_predictions.csv',index=False)
    pd.DataFrame(occlusion_rows).to_csv(folder/'rbf_occlusion_scores.csv',index=False)
    save_json(folder/'scope.json',{'split':'val','n':len(val),'repeats':repeats,'channel_block_size':channel_block,
        'models_refit':False,'test_used':False,'same_channel_permutation_for_all_families':True,
        'rbf_visualization':'input occlusion, not Grad-CAM','channel_groups_are_physical_parts':False})
    (folder/'README.md').write_text('''# Validation-only explanations\n\nAll six models: jointly permuted blocks of 32 CNN channels, measured by validation macro-F1 drop. All families use identical permutations in the original 960-dimensional embedding space. Native projection is applied after this perturbation. Blocks are arbitrary latent channel indices, not named bottle properties. Negative drops are retained in CSV.\n\nLinear and retained-native heads: Grad-CAM at the last convolution; the native resolution is 7x7 for input 224.\n\nRBF-SVM: 4x4 input occlusion grid. Each patch is replaced by RGB 128 and the entire CNN+SVM prediction is recomputed. Heatmaps display positive drops in the original predicted-class OVR decision score; signed values are saved separately. Decision scores are not probabilities. This is not Grad-CAM.\n\nThese are diagnostics on the validation photos, not causal proof of background reliance. Occluded images can be out of distribution, particularly with transparent PET. Correlated channels can make permutation importance unstable. No test-based fitting or model selection occurs here.\n''')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--repeats',type=int,default=10);a=p.parse_args()
    run(a.data,a.output,a.device,a.repeats)
