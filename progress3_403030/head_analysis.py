"""Descriptive matched comparisons and plots after selection; never refits."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_json,save_json

def main(out):
    out=Path(out);cfg=load_json(out/'selected_config.json');scores=pd.read_csv(out/'selected_cv_scores.csv')
    comparisons=[]
    for branch in ['raw','pcd']:
        base=scores[(scores.branch==branch)&(scores.family=='linear')][['seed','fold','macro_f1','accuracy']]
        for family in ['native','rbf']:
            alt=scores[(scores.branch==branch)&(scores.family==family)]
            d=alt.merge(base,on=['seed','fold'],suffixes=('_candidate','_linear'),validate='one_to_one')
            delta=d.macro_f1_candidate-d.macro_f1_linear
            comparisons.append({'family':family,'branch':branch,'paired_folds':len(d),
                'mean_macro_f1_difference':float(delta.mean()),'std_macro_f1_difference':float(delta.std()),
                'fold_wins':int((delta>1e-12).sum()),'fold_ties':int((delta.abs()<=1e-12).sum()),'fold_losses':int((delta< -1e-12).sum()),
                'scope':'descriptive overlapping selection CV; not independent hypothesis test'})
    paired=pd.DataFrame(comparisons);paired.to_csv(out/'paired_cv_differences.csv',index=False)
    # Per-seed OOF scores aggregate each original once; repeats still reuse photos.
    from common import metrics
    oof=pd.read_csv(out/'selected_oof_predictions.csv');seed_rows=[]
    for (family,branch,seed),g in oof.groupby(['family','branch','seed']):
        m=metrics(g.true_id,g.predicted_id)
        seed_rows.append({'family':family,'branch':branch,'seed':seed,'photos':len(g),'macro_f1':m['macro_f1'],'accuracy':m['accuracy']})
    pd.DataFrame(seed_rows).to_csv(out/'oof_metrics_per_seed.csv',index=False)
    # Compare final predictions. These data never feed the selection config.
    changed=[];error_summary=[]
    for split in ['val','test']:
        if not (out/f'head_linear_raw_{split}_predictions.csv').exists():continue
        for branch in ['raw','pcd']:
            base=pd.read_csv(out/f'head_linear_{branch}_{split}_predictions.csv')
            for family in ['native','rbf']:
                alt=pd.read_csv(out/f'head_{family}_{branch}_{split}_predictions.csv')
                d=base[['image_id','source_filename','class_name','predicted_label']].merge(
                    alt[['image_id','predicted_label']],on='image_id',suffixes=('_linear','_candidate'),validate='one_to_one')
                bc=d.class_name==d.predicted_label_linear;ac=d.class_name==d.predicted_label_candidate
                error_summary.append({'family':family,'branch':branch,'split':split,'n':len(d),
                    'linear_correct':int(bc.sum()),'candidate_correct':int(ac.sum()),
                    'fixed_linear_errors':int((~bc&ac).sum()),'introduced_errors':int((bc&~ac).sum()),
                    'prediction_disagreements':int((d.predicted_label_linear!=d.predicted_label_candidate).sum())})
                changed.append(d[d.predicted_label_linear!=d.predicted_label_candidate].assign(family=family,branch=branch,split=split))
    pd.concat(changed).to_csv(out/'changed_predictions.csv',index=False)
    pd.DataFrame(error_summary).to_csv(out/'paired_prediction_changes.csv',index=False)
    cv=pd.read_csv(out/'cv_summary.csv');families=['linear','native','rbf']
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for i,branch in enumerate(['raw','pcd']):
        g=cv[cv.branch==branch].set_index('family').loc[families]
        axes[0].bar(np.arange(3)+(i-.5)*.34,g.macro_f1_mean,width=.34,yerr=g.macro_f1_std,capsize=3,label=branch)
        vals=[]
        for family in families:
            p=out/f'head_{family}_{branch}_test_metrics.json'
            vals.append(load_json(p)['macro_f1'] if p.exists() else np.nan)
        bars=axes[1].bar(np.arange(3)+(i-.5)*.34,vals,width=.34,label=branch)
        axes[1].bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=3,fontsize=8)
    axes[0].set_title('Matched TRAIN selection CV: mean +/- SD')
    axes[1].set_title('Previously inspected test: exploratory macro-F1')
    for ax in axes:
        ax.set_xticks(np.arange(3),['Linear','Retained native','RBF-SVM']);ax.set_ylim(0,1);ax.set_ylabel('Macro-F1');ax.legend()
    fig.text(.5,.015,'Same frozen CNN, images, augmentation parents, and CV folds. SD across overlapping folds is not a confidence interval.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(out/'head_comparison.png',dpi=160);plt.close(fig)
    # Generate conclusions from this run; never reuse a previous run's outcome.
    observed=[]
    for row in comparisons:
        family,branch=row['family'],row['branch']
        bp=out/f'head_linear_{branch}_test_metrics.json';cp=out/f'head_{family}_{branch}_test_metrics.json'
        if bp.exists() and cp.exists():
            a,b=load_json(bp),load_json(cp)
            observed.append({'family':family,'branch':branch,'cv_macro_f1_delta':row['mean_macro_f1_difference'],
                'test_accuracy_delta':b['accuracy']-a['accuracy'],'test_macro_f1_delta':b['macro_f1']-a['macro_f1']})
    notes={'selected_family':cfg['selected_family'],'selection_not_changed_after_test':True,'models_refit':False,
        'cv_gain_is_not_proof_of_independent_improvement':True,'new_custom_mlp_trained':False,
        'observed_differences':observed,
        'interpretation':'Descriptive differences on this split only. Selection is not changed after test. No causal claim that classifier capacity is the main bottleneck.'}
    save_json(out/'analysis_scope.json',notes)
    report=out/'HEAD_COMPARISON_REPORT.md';text=report.read_text()
    marker='\n## Descriptive follow-up analysis\n'
    text=text.split(marker)[0]+marker
    text+='\n![Matched CV and exploratory test](head_comparison.png)\n\n'
    text+=f"CV-selected family remains **{cfg['selected_family']}**; no model is reselected using test. This does not establish that classifier capacity caused the prior errors.\n\n"
    for row in observed:
        text+=f"- {row['family']} / {row['branch']} versus linear: CV macro-F1 delta {row['cv_macro_f1_delta']:+.4f}; exploratory test accuracy delta {row['test_accuracy_delta']:+.4f}; test macro-F1 delta {row['test_macro_f1_delta']:+.4f}.\n"
    text+='See paired_cv_differences.csv for matched fold differences, oof_metrics_per_seed.csv for one-original-per-seed OOF summaries, and changed_predictions.csv / paired_prediction_changes.csv for errors fixed and introduced. Overlapping folds and previously tuned configurations do not provide an independent significance test.\n'
    report.write_text(text)
    print(paired.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
