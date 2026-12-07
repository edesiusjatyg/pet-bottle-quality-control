from pathlib import Path
import os,sys,unittest
import numpy as np,pandas as pd,torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import read_split,load_rgb,load_json
from deep_learning import image_views,MEAN,STD
from vision import letterbox

ROOT=Path(os.environ.get('AQUVIVA_DATASET_ROOT',Path(__file__).resolve().parents[1]/'data/comvis_dataset_403030'))

@unittest.skipUnless((ROOT/'metadata.csv').exists(),'Prepared dataset required')
class AugmentationTests(unittest.TestCase):
    def test_split_counts_disjoint_and_all_classes(self):
        frames={s:read_split(ROOT,s) for s in ['train','val','test']}
        revision=load_json(ROOT/'dataset_revision.json')
        self.assertEqual({s:len(f) for s,f in frames.items()},revision['counts'])
        ids=[]
        for f in frames.values():self.assertEqual(len(f.class_id.unique()),4);ids+=f.image_id.tolist()
        self.assertEqual(len(set(ids)),sum(revision['counts'].values()))
    def test_augments_are_reproducible_and_paired(self):
        frame=read_split(ROOT,'train').iloc[:4].reset_index(drop=True)
        a,y,p,la=image_views(ROOT,frame,'raw',224,5,2026)
        b,yb,pb,lb=image_views(ROOT,frame,'raw',224,5,2026)
        _,_,_,lp=image_views(ROOT,frame,'pcd',224,5,2026)
        self.assertTrue(torch.equal(a,b));pd.testing.assert_frame_equal(la,lb);pd.testing.assert_frame_equal(la,lp)
        self.assertEqual(len(a),24)
        self.assertTrue((la.noise_std_0_255>0).any());self.assertTrue((la.blur_radius_px>0).any())
        self.assertTrue((la.noise_std_0_255<=6).all());self.assertTrue((la.blur_radius_px<=.7).all())
    def test_original_views_and_holdouts_have_no_noise_or_blur(self):
        for split in ['val','test']:
            frame=read_split(ROOT,split).iloc[:2].reset_index(drop=True)
            x,_,_,plan=image_views(ROOT,frame,'raw',224,0,2026)
            self.assertTrue((plan.augmentation_index==0).all());self.assertTrue((plan.noise_std_0_255==0).all())
            self.assertTrue((plan.blur_radius_px==0).all())
            expected=letterbox(load_rgb(ROOT/frame.iloc[0].image_path,1024),224)
            restored=np.rint(((x[:1]*STD+MEAN)*255).permute(0,2,3,1).numpy()[0]).astype(np.uint8)
            np.testing.assert_array_equal(restored,expected)

if __name__=='__main__':unittest.main()
