"""Create a new stratified 40:30:30 photo split, preserving prepared image bytes."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split

def build(source,destination,seed=2026):
    source,destination=Path(source),Path(destination)
    if (destination/'metadata.csv').exists():raise ValueError('Destination dataset already exists; do not overwrite a split')
    destination.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(source/'metadata.csv',dtype={'bottle_id':str,'photo_number':str})
    frame['prior_split']=frame['split']
    fit,hold=train_test_split(np.arange(len(frame)),train_size=.4,random_state=seed,stratify=frame.class_id)
    valid,test=train_test_split(hold,test_size=.5,random_state=seed,stratify=frame.iloc[hold].class_id)
    for split,ids in [('train',fit),('val',valid),('test',test)]:frame.loc[ids,'split']=split
    for i,row in frame.iterrows():
        for key in ['image_path','dl224_path']:
            old=source/row[key];parts=Path(row[key]).parts
            new=Path(parts[0])/row['split']/row.class_name/parts[-1]
            (destination/new).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,destination/new)
            frame.at[i,key]=str(new)
        frame.at[i,'original_path']=str(Path('originals')/row['split']/row.class_name/row.source_filename)
    frame=frame.sort_values(['split','class_id','source_filename'],key=lambda c:c.str.lower() if c.dtype==object else c).reset_index(drop=True)
    frame.to_csv(destination/'metadata.csv',index=False)
    (destination/'splits').mkdir(exist_ok=True)
    for split in ['train','val','test']:frame[frame.split==split].to_csv(destination/'splits'/f'{split}.csv',index=False)
    for name in ['class_names.json','class_mapping.json']:
        if (source/name).exists():shutil.copyfile(source/name,destination/name)
    transitions=pd.crosstab(frame.prior_split,frame.split);transitions.to_csv(destination/'prior_to_new_split_counts.csv')
    counts=frame.groupby(['split','class_name']).size().unstack(fill_value=0)
    counts.to_csv(destination/'class_counts.csv')
    summary={'version':'v3.3_split40_30_30','seed':seed,'split_method':'stratified_random_per_photo',
        'requested_ratios':{'train':.4,'val':.3,'test':.3},'counts':frame.split.value_counts().to_dict(),
        'source_metadata_sha256':hashlib.sha256((source/'metadata.csv').read_bytes()).hexdigest(),
        'physical_bottle_ids_known':False,'pixel_bytes_changed':False,'augmentation_in_dataset_files':False,
        'test_independent_of_all_prior_experiments':False,
        'scope':'New split of the same previously used 102 photos; exploratory resplit, not an unseen test.'}
    (destination/'dataset_revision.json').write_text(json.dumps(summary,indent=2)+'\n')
    assert not frame.image_id.duplicated().any() and not frame.pixel_sha256.duplicated().any()
    for row in frame.to_dict('records'):
        assert hashlib.sha256((destination/row['image_path']).read_bytes()).hexdigest()==row['prepared_sha256']
    print(counts.to_string());print(transitions.to_string());return frame

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=2026);a=p.parse_args();build(a.source,a.out,a.seed)
