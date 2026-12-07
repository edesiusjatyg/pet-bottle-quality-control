"""Train-only fitting, bounded validation search, fixed test evaluation."""
from __future__ import annotations
import json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from common import CLASSES,SEED,identity,read_split,load_rgb,metrics,save_json,load_json,report_predictions,digest
from sklearn.model_selection import StratifiedKFold
from vision import preprocessing_config
VARIANTS=['roi']
from features import extract,reference_fit,reference_apply,select_features,FEATURE_COLUMNS

def feature_table(root,frame,variant,output=None,split=None,glcm_distance=1,preprocessing=None):
    rows=[];diagnostics=[]
    for row in frame.to_dict('records'):
        f,d,_=extract(load_rgb(Path(root)/row['image_path'],1024),variant,glcm_distance,preprocessing)
        rows.append(f);diagnostics.append({'image_id':row['image_id'],'source_filename':row['source_filename'],**d})
    f=pd.DataFrame(rows)
    if output is not None:
        p=Path(output)/'features';p.mkdir(exist_ok=True,parents=True)
        pd.concat([frame[['image_id','source_filename','class_name']].reset_index(drop=True),f],axis=1).to_csv(p/f'{variant}_d{glcm_distance}_{split}_measurements.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(p/f'{variant}_d{glcm_distance}_{split}_diagnostics.csv',index=False)
    return f

def estimator(name,params):
    # Empty train columns are retained explicitly; missingness indicators are train-fitted.
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    if name=='svm':
        return Pipeline([('imputer',imputer),('scaler',StandardScaler()),
            ('classifier',SVC(class_weight='balanced',random_state=SEED,**params))])
    return Pipeline([('imputer',imputer),('classifier',XGBClassifier(objective='multi:softprob',num_class=4,
        eval_metric='mlogloss',tree_method='hist',n_jobs=2,random_state=SEED,subsample=.85,
        colsample_bytree=.85,reg_lambda=3,min_child_weight=1,verbosity=0,**params))])


def fit_model(name,model,x,frame):
    y=frame['class_name'] if name=='svm' else frame['class_id'].to_numpy()
    kw={} if name=='svm' else {'classifier__sample_weight':compute_sample_weight('balanced',y)}
    model.fit(select_features(x),y,**kw)
    return model

def predict_model(name,model,x):
    y=model.predict(select_features(x))
    return np.array(CLASSES)[np.asarray(y,dtype=int)] if name=='xgboost' else np.asarray(y)




def run_cv(root,output,glcm_distances=(1,2,4),folds=5,seed=2026,preprocessing=None):
    """Select on TRAIN-only folds; validation is a post-selection report.

    This selection CV is not an unbiased nested-CV performance estimate.
    """
    preprocessing=preprocessing_config(preprocessing)
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'models').mkdir(exist_ok=True)
    train=read_split(root,'train');splitter=StratifiedKFold(folds,shuffle=True,random_state=seed)
    splits=list(splitter.split(train,train.class_id));rows=[];prepared={}
    grid={'svm':[{'kernel':'linear','C':1.}]+[{'kernel':'rbf','C':c,'gamma':'scale'} for c in [.1,1.,10.]],
          'xgboost':[{'n_estimators':120,'max_depth':dep,'learning_rate':.05} for dep in [1,2]]}
    distances=sorted(set(glcm_distances))
    if not distances or min(distances)<1:raise ValueError('GLCM d must be positive')
    save_json(output/'ml_search_plan.json',{'selection':'mean TRAIN-only CV macro-F1; accuracy then declaration order',
        'folds':folds,'seed':seed,'glcm_distances':distances,'grids':grid,'variant':'roi','preprocessing':preprocessing,
        'normalization':'bottle ROI height 512 pixels','validation_used_for_selection':False,
        'test_used_for_selection':False,'cv_is_nested':False,'dataset':identity(root)})
    lineage=[]
    for k,(it,iv) in enumerate(splits):
        for part,ids in [('fit',it),('heldout',iv)]:
            lineage.extend({'fold':k,'role':part,'image_id':str(train.iloc[i].image_id)} for i in ids)
    pd.DataFrame(lineage).to_csv(output/'ml_cv_membership.csv',index=False)
    for d in distances:
        raw=feature_table(root,train,'roi',output,'train',d,preprocessing);prepared[d]=raw
        for name,params_list in grid.items():
            for trial,params in enumerate(params_list):
                for fold,(it,iv) in enumerate(splits):
                    tr,va=raw.iloc[it].reset_index(drop=True),raw.iloc[iv].reset_index(drop=True)
                    mt,mv=train.iloc[it].reset_index(drop=True),train.iloc[iv].reset_index(drop=True)
                    ref=reference_fit(tr,mt)
                    model=fit_model(name,estimator(name,params),reference_apply(tr,ref),mt)
                    pred=predict_model(name,model,reference_apply(va,ref));m=metrics(mv.class_name,pred)
                    rows.append({'model':name,'distance':d,'trial':trial,'fold':fold,
                        'macro_f1':m['macro_f1'],'accuracy':m['accuracy'],'parameters':json.dumps(params,sort_keys=True)})
        print(f'ML training CV completed d={d}',flush=True)
    table=pd.DataFrame(rows);table.to_csv(output/'ml_cv_trials.csv',index=False)
    summary=table.groupby(['model','distance','trial','parameters'],sort=False)[['macro_f1','accuracy']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in summary.columns]
    summary.to_csv(output/'ml_cv_summary.csv',index=False)
    config={'dataset':identity(root),'pcd_variant':'roi','preprocessing':preprocessing,'feature_columns':FEATURE_COLUMNS,'models':{},'selection':'train_only_cv'}
    # Read validation only after every TRAIN-CV candidate has been scored.
    val=read_split(root,'val')
    for name in grid:
        candidates=summary[summary.model==name].sort_values(['macro_f1_mean','accuracy_mean'],ascending=False,kind='stable')
        best=candidates.iloc[0];d=int(best.distance);params=json.loads(best.parameters)
        raw=prepared[d];ref=reference_fit(raw,train);tr=reference_apply(raw,ref)
        model=fit_model(name,estimator(name,params),tr,train)
        path=output/'models'/f'{name}.joblib';joblib.dump(model,path)
        cfg={'parameters':params,'glcm_distance':d,'reference':ref,'model_path':f'models/{name}.joblib',
            'model_sha256':digest(path),'cv_macro_f1_mean':float(best.macro_f1_mean)}
        config['models'][name]=cfg
        report_predictions(output,name,'train',train,predict_model(name,model,tr))
        va=feature_table(root,val,'roi',output,'val',d,preprocessing)
        cfg['validation']=report_predictions(output,name,'val',val,predict_model(name,model,reference_apply(va,ref)))
        # All-model single-feature and group permutation on validation only.
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import f1_score
        target=val.class_name if name=='svm' else val.class_id
        xx=reference_apply(va,ref)
        def macro_score(estimator,values,truth):
            return float(f1_score(truth,estimator.predict(values),average='macro',zero_division=0))
        pi=permutation_importance(model,xx,target,scoring=macro_score,
            n_repeats=10,random_state=seed)
        pd.DataFrame({'feature':FEATURE_COLUMNS,'mean_f1_drop':pi.importances_mean,'std_f1_drop':pi.importances_std}).sort_values('mean_f1_drop',ascending=False).to_csv(output/f'{name}_permutation_importance.csv',index=False)
        print(f'{name} selected d={d}; train-CV macroF1={best.macro_f1_mean:.3f}; validation={cfg["validation"]["macro_f1"]:.3f}',flush=True)
    save_json(output/'ml_selected_config.json',config)
    return config


def evaluate_cv_models(root,output,split='test'):
    root,output=Path(root),Path(output);cfg=load_json(output/'ml_selected_config.json');frame=read_split(root,split)
    if cfg['dataset']!=identity(root):raise ValueError('Dataset changed')
    for name,c in cfg['models'].items():
        p=output/c['model_path']
        if digest(p)!=c['model_sha256']:raise ValueError('Model checksum mismatch')
        raw=feature_table(root,frame,'roi',output,split,c['glcm_distance'],cfg.get('preprocessing'))
        model=joblib.load(p);x=reference_apply(raw,c['reference'])
        report_predictions(output,name,split,frame,predict_model(name,model,x))
