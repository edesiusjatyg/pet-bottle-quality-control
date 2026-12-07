"""Generate semantic overlays before classifier training; use train/val only."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
from common import load_rgb,read_split,save_json
from vision import prepare,label_region

def audit(root,output,split='train',preprocessing=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    f=read_split(root,split);rows=[];tiles=[]
    for rec in f.to_dict('records'):
        rgb=load_rgb(Path(root)/rec['image_path'],1024)
        roi,d,body=prepare(rgb,'roi',preprocessing);mask,label=label_region(roi,body,d['axis_found'])
        rows.append({'image_id':rec['image_id'],'source_filename':rec['source_filename'],
            'class_name':rec['class_name'],**{k:v for k,v in d.items() if k not in ['affine_original_to_crop']},**label})
        overlay=roi.copy();overlay[mask]=(overlay[mask]*.6+np.array([0,180,0])*.4).astype(np.uint8)
        im=Image.fromarray(overlay);im.thumbnail((150,230));tile=Image.new('RGB',(200,280),'white')
        tile.paste(im,((200-im.width)//2,0));draw=ImageDraw.Draw(tile)
        draw.text((2,232),rec['source_filename'],fill='black')
        draw.text((2,249),f"ROI {d['roi_found']} label {int(label['label_found'])}",fill='black')
        a=label['label_angle_relative_deg']
        draw.text((2,263),f"angle {a:.1f}" if np.isfinite(a) else 'angle missing',fill='black')
        tiles.append(tile)
        Image.fromarray(overlay).save(output/f"{rec['image_id']}.jpg")
    pd.DataFrame(rows).to_csv(output/f'{split}_vision_audit.csv',index=False)
    for start in range(0,len(tiles),20):
        subset=tiles[start:start+20];canvas=Image.new('RGB',(1000,280*((len(subset)+4)//5)),'white')
        for j,tile in enumerate(subset):canvas.paste(tile,((j%5)*200,(j//5)*280))
        canvas.save(output/f'{split}_overlays_{start}.jpg')
    table=pd.DataFrame(rows)
    agg=table.groupby('class_name')[['roi_found','axis_found','label_found','label_angle_valid']].mean()
    save_json(output/f'{split}_summary.json',agg.to_dict('index'))
    print(agg.to_string(),flush=True)
    return table

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--split',choices=['train','val'],default='train');a=p.parse_args()
    audit(a.data,a.out,a.split)
