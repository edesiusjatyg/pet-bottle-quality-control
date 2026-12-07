"""Check persisted checkpoints against every recorded validation prediction."""
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from common import read_split,load_json,save_json,CLASSES
from features import reference_apply
from ml import feature_table,predict_model
from deep_learning import choose_device,load_model,image_views,predict_tensor

def verify(root,output,device_request='auto'):
    output=Path(output);val=read_split(root,'val');checks=[]
    ml=load_json(output/'ml_selected_config.json')
    for name,c in ml['models'].items():
        raw=feature_table(root,val,'roi',glcm_distance=c['glcm_distance'],preprocessing=ml.get('preprocessing'))
        p=predict_model(name,joblib.load(output/c['model_path']),reference_apply(raw,c['reference']))
        expected=pd.read_csv(output/f'{name}_val_predictions.csv')
        assert expected.image_id.tolist()==val.image_id.tolist()
        assert np.array_equal(p,expected.predicted_label.to_numpy()),f'{name}: prediction mismatch'
        checks.append({'model':name,'n':len(p),'exact_match':True})
    dl=load_json(output/'dl_selected_config.json');dev=choose_device(device_request)
    for branch in ['raw','pcd']:
        x,_,_,_=image_views(root,val,branch,dl['size'],0,dl['seed'],dl.get('preprocessing'))
        for name,c in dl['models'].items():
            if c['branch']!=branch:continue
            model,_,_=load_model(output,name,dev);p=np.array(CLASSES)[predict_tensor(model,x,dev).argmax(1)]
            expected=pd.read_csv(output/f'{name}_val_predictions.csv')
            assert expected.image_id.tolist()==val.image_id.tolist()
            assert np.array_equal(p,expected.predicted_label.to_numpy()),f'{name}: prediction mismatch'
            checks.append({'model':name,'n':len(p),'exact_match':True})
    for name in ['ml','dl']:
        member=pd.read_csv(output/f'{name}_cv_membership.csv')
        for fold,g in member.groupby('fold'):
            fit=set(g[g.role=='fit'].image_id);held=set(g[g.role=='heldout'].image_id)
            assert not fit&held and len(fit|held)==len(read_split(root,'train'))
    for branch in ['raw','pcd']:
        update=load_json(output/f'backbone_update_{branch}_final.json')
        assert update['max_abs_update']>0 and update['bn_running_statistics_unchanged']
    save_json(output/'verification.json',{'checkpoints':checks,'n_validation_predictions':sum(c['n'] for c in checks),
        'cv_parent_overlap':False,'partial_backbone_updates_confirmed':True,'test_used':False})
    print('Verified all saved validation predictions:',sum(c['n'] for c in checks),flush=True)
    return checks
