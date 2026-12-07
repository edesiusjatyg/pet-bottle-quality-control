"""Validation-only importance and Grad-CAM for the new saved checkpoints."""
from pathlib import Path
import numpy as np,pandas as pd,torch,cv2,joblib
from PIL import Image,ImageDraw
from common import load_json,read_split,load_rgb,save_json,metrics
from features import SHAPE,DERIVED,LABEL,TEXTURE,reference_apply
from ml import feature_table,predict_model
from deep_learning import choose_device,load_model,image_views,embeddings
from vision import prepare,letterbox

def fast_f1(y,p):
    cm=np.bincount(y*4+p,minlength=16).reshape(4,4)
    denom=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*np.diag(cm),denom,out=np.zeros(4,dtype=float),where=denom>0).mean())

def run(root,output,device_request='auto',repeats=10):
    output=Path(output);folder=output/'importance';folder.mkdir(exist_ok=True)
    val=read_split(root,'val');dev=choose_device(device_request);rng=np.random.default_rng(2026)
    cfg=load_json(output/'ml_selected_config.json')
    for name,c in cfg['models'].items():
        raw=feature_table(root,val,'roi',glcm_distance=c['glcm_distance'],preprocessing=cfg.get('preprocessing'));xx=reference_apply(raw,c['reference'])
        model=joblib.load(output/c['model_path']);base=metrics(val.class_name,predict_model(name,model,xx))['macro_f1'];rows=[]
        for group,cols in [('shape',SHAPE+DERIVED),('label',LABEL),('texture_intensity',TEXTURE)]:
            drops=[]
            for _ in range(repeats):
                shuffled=xx.copy();order=rng.permutation(len(xx));shuffled[cols]=xx[cols].iloc[order].to_numpy()
                drops.append(base-metrics(val.class_name,predict_model(name,model,shuffled))['macro_f1'])
            rows.append({'group':group,'mean_f1_drop':np.mean(drops),'std_f1_drop':np.std(drops)})
        pd.DataFrame(rows).to_csv(folder/f'{name}_group_importance.csv',index=False)
    dl=load_json(output/'dl_selected_config.json')
    names=list(dict.fromkeys(dl['selected_models']+['dl_raw_partial','dl_pcd_partial']))
    records=[]
    for name in names:
        model,c,_=load_model(output,name,dev);branch=c['branch']
        x,y,_,_=image_views(root,val,branch,dl['size'],0,dl['seed'],dl.get('preprocessing'));z=embeddings(model,x,dev).numpy()
        weights=model.head[1].weight.detach().cpu().numpy();bias=model.head[1].bias.detach().cpu().numpy()
        logits=z@weights.T+bias;truth=y.numpy();base=fast_f1(truth,logits.argmax(1));rows=[]
        for j in range(z.shape[1]):
            drops=[]
            for _ in range(repeats):
                shift=z[rng.permutation(len(z)),j]-z[:,j]
                pred=(logits+shift[:,None]*weights[:,j][None,:]).argmax(1)
                drops.append(base-fast_f1(truth,pred))
            rows.append({'channel':j,'mean_f1_drop':np.mean(drops),'std_f1_drop':np.std(drops)})
        pd.DataFrame(rows).sort_values('mean_f1_drop',ascending=False).to_csv(folder/f'{name}_channel_importance.csv',index=False)
        contact=[];destination=folder/name;destination.mkdir(exist_ok=True)
        for i,r in enumerate(val.to_dict('records')):
            captured={}
            def hook(_module,_inputs,out):
                captured['activation']=out;out.retain_grad()
            handle=model.backbone.features[-1].register_forward_hook(hook)
            tensor=x[i:i+1].to(dev).requires_grad_(True)
            model.zero_grad(set_to_none=True);score=model(tensor);pred=int(score.argmax(1).item())
            score[0,pred].backward();activation=captured['activation']
            grad=activation.grad.mean((2,3),keepdim=True)
            cam=torch.relu((activation*grad).sum(1))[0].detach().cpu().numpy()
            cam=cv2.resize(cam,(dl['size'],dl['size']));cam/=max(float(cam.max()),1e-8)
            rgb=load_rgb(Path(root)/r['image_path'],1024)
            if branch=='pcd':rgb=prepare(rgb,'roi',dl.get('preprocessing'))[0]
            original=letterbox(rgb,dl['size']);heat=cv2.cvtColor(cv2.applyColorMap((cam*255).astype(np.uint8),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
            overlay=(original*.6+heat*.4).astype(np.uint8)
            panel=Image.new('RGB',(2*dl['size'],dl['size']+36),'white');panel.paste(Image.fromarray(original),(0,0));panel.paste(Image.fromarray(overlay),(dl['size'],0))
            draw=ImageDraw.Draw(panel);draw.text((3,dl['size']+2),r['source_filename'],fill='black')
            from common import CLASSES
            draw.text((3,dl['size']+18),f"true={r['class_name']} predicted={CLASSES[pred]}",fill='black')
            panel.save(destination/f"{r['image_id']}.jpg")
            thumb=panel.copy();thumb.thumbnail((300,180));contact.append(thumb)
            records.append({'model':name,'image_id':r['image_id'],'source_filename':r['source_filename'],
                'class_name':r['class_name'],'predicted_label':CLASSES[pred],'activation_size':list(activation.shape[-2:])})
            handle.remove()
        canvas=Image.new('RGB',(1200,180*((len(contact)+3)//4)),'white')
        for i,tile in enumerate(contact):canvas.paste(tile,((i%4)*300,(i//4)*180))
        canvas.save(folder/f'{name}_gradcam_contact.jpg')
        del model
        print('Importance and Grad-CAM completed:',name,flush=True)
    pd.DataFrame(records).to_csv(folder/'gradcam_validation_predictions.csv',index=False)
    save_json(folder/'scope.json',{'split':'val','n':len(val),'models_refit':False,'test_used':False,'repeats':repeats,
        'caveats':['Permutation is conditional on correlated features and this tiny validation set.',
            'Channels are latent dimensions, not named physical bottle characteristics.',
            'Grad-CAM is spatially coarse and does not establish causal background reliance.']})
