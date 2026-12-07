"""Measure ROI IoU and relative-label-angle MAE against manual point annotations.

Use only train/val for development. Coordinates refer to the stored prepared
image (images/), not original EXIF coordinates. Empty annotations are skipped.
"""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from common import load_rgb,save_json
from vision import prepare,label_region

def evaluate(data,annotations,out):
    rows=[];data=Path(data)
    for r in pd.read_csv(annotations).to_dict('records'):
        if r['split'] not in ['train','val']:raise ValueError('Only train/val annotations allowed for development')
        # Common loader matches inference at max side 1024; dataset images have max side 1024.
        rgb=load_rgb(data/r['image_path'],1024);crop,d,mask=prepare(rgb)
        _,label=label_region(crop,mask,d['axis_found'])
        row={'image_id':r['image_id'],'source_filename':r['source_filename'],'split':r['split'],'roi_iou':np.nan,'angle_abs_error_deg':np.nan}
        boxkeys=['bottle_x0','bottle_y0','bottle_x1','bottle_y1']
        if all(pd.notna(r.get(k)) for k in boxkeys):
            gt=np.array([r[k] for k in boxkeys],float);pr=np.array(d['bbox'],float)
            wh=np.maximum(0,np.minimum(gt[2:],pr[2:])-np.maximum(gt[:2],pr[:2]));inter=wh.prod()
            union=np.maximum(0,gt[2:]-gt[:2]).prod()+np.maximum(0,pr[2:]-pr[:2]).prod()-inter
            row['roi_iou']=float(inter/max(1,union))
        keys=['cap_x','cap_y','base_x','base_y','label_left_x','label_left_y','label_right_x','label_right_y']
        if all(pd.notna(r.get(k)) for k in keys) and label['label_angle_valid']:
            body=np.degrees(np.arctan2(r['base_y']-r['cap_y'],r['base_x']-r['cap_x']))
            edge=np.degrees(np.arctan2(r['label_right_y']-r['label_left_y'],r['label_right_x']-r['label_left_x']))
            truth=(edge-body+180)%180-90
            err=abs((label['label_angle_relative_deg']-truth+90)%180-90)
            row['angle_abs_error_deg']=float(err)
        rows.append(row)
    table=pd.DataFrame(rows);Path(out).mkdir(parents=True,exist_ok=True);table.to_csv(Path(out)/'annotation_errors.csv',index=False)
    summary={'roi_annotations_scored':int(table.roi_iou.notna().sum()),'angle_annotations_scored':int(table.angle_abs_error_deg.notna().sum()),
        'mean_roi_iou':table.roi_iou.mean(),'angle_mae_deg':table.angle_abs_error_deg.mean(),
        'note':'No manual annotations are assumed or fabricated. Zero scored means evaluation is pending.'}
    save_json(Path(out)/'annotation_metrics.json',summary);print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--annotations',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();evaluate(a.data,a.annotations,a.out)
