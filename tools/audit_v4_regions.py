"""Audit existing ROI annotations and historical errors, without model fitting."""
from pathlib import Path
import argparse,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'progress3_403030'))
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from common import identity,load_json,load_rgb,read_split,save_json
from vision import prepare,label_region


def panel(rgb,roi,mask,title,detail):
    overlay=roi.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,200,60])*.5).astype(np.uint8)
    tile=Image.new('RGB',(900,330),'white');draw=ImageDraw.Draw(tile)
    for j,pic in enumerate([rgb,roi,overlay]):
        im=Image.fromarray(pic);im.thumbnail((290,270));tile.paste(im,(j*300+(300-im.width)//2,25))
    draw.text((5,3),title,fill='black');draw.text((5,300),detail,fill='black')
    return tile


def contacts(tiles,out,prefix):
    for start in range(0,len(tiles),4):
        subset=tiles[start:start+4];page=Image.new('RGB',(900,330*len(subset)),'white')
        for j,tile in enumerate(subset):page.paste(tile,(0,j*330))
        page.save(out/f'{prefix}_{start//4+1}.jpg')


def audit_annotations(root,out):
    development=pd.concat([read_split(root,'train'),read_split(root,'val')])
    annotations=pd.read_csv(ROOT/'progress3_403030/manual_geometry_annotations.csv')
    # Match IDs to the CURRENT split, never reuse the old split column.
    fields=['image_id','bottle_x0','bottle_y0','bottle_x1','bottle_y1']
    merged=development.merge(annotations[fields],on='image_id').dropna(subset=fields[1:])
    selected=pd.concat([g.sort_values('image_id').head(5) for _,g in merged.groupby('class_name')])
    rows=[];tiles=[]
    for r in selected.to_dict('records'):
        rgb=load_rgb(root/r['image_path'],1024)
        for clip in [0,2]:
            roi,d,body=prepare(rgb,'roi',{'clahe_edge':clip});mask,label=label_region(roi,body,d['axis_found'])
            gt=np.array([r[k] for k in fields[1:]],float);pr=np.array(d['bbox'],float)
            inter=np.maximum(0,np.minimum(gt[2:],pr[2:])-np.maximum(gt[:2],pr[:2])).prod()
            union=np.maximum(0,gt[2:]-gt[:2]).prod()+np.maximum(0,pr[2:]-pr[:2]).prod()-inter
            rows.append({'image_id':r['image_id'],'file':r['source_filename'],'split':r['split'],'class_name':r['class_name'],
                         'clahe_edge':clip,'bbox_iou':float(inter/max(union,1)),'axis_found':d['axis_found'],
                         'reason':d['reason'],'label_angle_deg':label['label_angle_relative_deg']})
            if clip==0:
                tiles.append(panel(rgb,roi,mask,r['source_filename']+' | '+r['split']+' | '+r['class_name'],
                     f"axis={d['axis_found']} reason={d['reason']} bbox IoU={inter/max(union,1):.3f}"))
    table=pd.DataFrame(rows);table.to_csv(out/'development_annotation_audit.csv',index=False)
    contacts(tiles,out,'development_roi')
    save_json(out/'development_audit_summary.json',{'images':len(selected),'split_counts':selected.split.value_counts().to_dict(),
              'source':'existing bbox annotations, not newly fabricated labels','test_used':False,
              'label_angle_ground_truth_available':False,
              'mean_bbox_iou':table.groupby('clahe_edge').bbox_iou.mean().to_dict()})


def historical_errors(root,out,models):
    cfg=load_json(models/'selected_config.json')
    if cfg['dataset']!=identity(root):raise ValueError('Historical dataset does not match')
    pred=pd.read_csv(models/'head_native_pcd_test_predictions.csv')
    frame=read_split(root,'test').merge(pred[['image_id','predicted_label','correct']],on='image_id')
    rows=[];tiles=[]
    for r in frame.to_dict('records'):
        rgb=load_rgb(root/r['image_path'],1024);roi,d,body=prepare(rgb,'roi',cfg.get('preprocessing'))
        mask,label=label_region(roi,body,d['axis_found'])
        rows.append({'image_id':r['image_id'],'file':r['source_filename'],'truth':r['class_name'],
                     'prediction':r['predicted_label'],'correct':r['correct'],'axis_found':d['axis_found'],
                     'reason':d['reason'],'label_found':label['label_found'],'label_angle_deg':label['label_angle_relative_deg']})
        if not r['correct']:
            tiles.append(panel(rgb,roi,mask,r['source_filename']+' | '+r['class_name']+' -> '+r['predicted_label'],
                         f"axis={d['axis_found']} reason={d['reason']} angle={label['label_angle_relative_deg']:.1f}"))
    table=pd.DataFrame(rows);table.to_csv(out/'historical_test_diagnostic_only.csv',index=False)
    contacts(tiles,out,'historical_errors')
    save_json(out/'historical_scope.json',{'historical_model_dir':str(models),'scope':'diagnosis of already evaluated old model only',
              'new_models_evaluated':False,'model_fitting':False,'new_experiment_selection_uses_test':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--historical-models',type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('Choose a fresh output directory')
    a.out.mkdir(parents=True);audit_annotations(a.data,a.out)
    if a.historical_models:historical_errors(a.data,a.out,a.historical_models)
    print('Saved ROI audit:',a.out)
