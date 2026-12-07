"""Rebuild all demo example photos from 12 traceable training originals."""
from pathlib import Path
import json, shutil
import pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
data = ROOT/'data/comvis_dataset_v4'
out = ROOT/'demo/frontend/img'
frame = pd.read_csv(data/'splits/train.csv')
rows = []
for cls, prefix in [('normal','normal'),('penyok','penyok'),('label_miring','labelmiring'),('label_hilang','labelhilang')]:
    for i, row in enumerate(frame[frame.class_name==cls].sort_values('image_id').head(3).to_dict('records'), 1):
        name=f'{prefix}-{i}.jpg';source=data/row['image_path']
        out.mkdir(parents=True,exist_ok=True);shutil.copy2(source,out/name)
        for folder, side in [('s',360),('m',675)]:
            (out/folder).mkdir(exist_ok=True)
            im=Image.open(source).convert('RGB');im.thumbnail((side,side));im.save(out/folder/name,quality=88)
        rows.append({'demo_file':name,'image_id':row['image_id'],'source_filename':row['source_filename'],
                     'dataset_path':row['image_path'],'split':'train','class_name':cls})
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Prepared 12 examples and 24 thumbnails, all from train')
