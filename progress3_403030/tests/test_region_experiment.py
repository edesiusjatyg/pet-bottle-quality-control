"""Input ablation must preserve legacy controls, label tilt and parent lineage."""
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
import numpy as np,pandas as pd,torch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import region_experiment as re
from deep_learning import image_views as legacy_views


class RegionTests(unittest.TestCase):
    def test_unknown_axis_uses_full_photo_in_guarded_variants(self):
        rgb=np.full((120,80,3),80,np.uint8);bad=np.full((512,900,3),220,np.uint8)
        with patch('region_experiment.prepare',return_value=(bad,{'axis_found':0,'fallback':0},None)):
            for region in ['guarded_bottle','label_context']:
                out,info=re.region_input(rgb,region)
                np.testing.assert_array_equal(out,rgb)
                self.assertTrue(info['region_fallback'])
            out,_=re.region_input(rgb,'bottle');np.testing.assert_array_equal(out,bad)

    def test_label_crop_preserves_full_width_and_local_geometry(self):
        rgb=np.random.default_rng(9).integers(0,255,(512,160,3),dtype=np.uint8)
        with patch('region_experiment.prepare',return_value=(rgb,{'axis_found':1,'fallback':0},None)):
            out,info=re.region_input(rgb,'label_context')
            x0,y0,x1,y1=info['context_box']
            self.assertEqual((x0,x1),(0,160))
            np.testing.assert_array_equal(out,rgb[y0:y1])
            self.assertGreater(out.shape[0],512*.5)

    def test_legacy_bottle_augmentation_pixels_are_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rgb=np.random.default_rng(3).integers(0,255,(120,80,3),dtype=np.uint8)
            Image.fromarray(rgb).save(root/'a.png')
            frame=pd.DataFrame([{'image_id':'a','source_filename':'a.png','image_path':'a.png','class_id':0,'class_name':'label_hilang'}])
            a,y,parents,lineage=legacy_views(root,frame,'pcd',224,5,2026,{'clahe_edge':0})
            b,yb,pb,lb,_=re.image_views(root,frame,'bottle',224,5,2026,{'clahe_edge':0})
            self.assertTrue(torch.equal(a,b));np.testing.assert_array_equal(y,yb)
            np.testing.assert_array_equal(parents,pb);pd.testing.assert_frame_equal(lineage,lb)

    def test_same_resolution_regions_have_paired_augmentation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);Image.new('RGB',(80,120),'white').save(root/'a.png')
            frame=pd.DataFrame([{'image_id':'a','source_filename':'a.png','image_path':'a.png','class_id':0,'class_name':'label_hilang'}])
            plans=[]
            for region in re.REGIONS:
                _,_,parents,lineage,_=re.image_views(root,frame,region,224,5,2026,{})
                np.testing.assert_array_equal(parents,[0]*6);plans.append(lineage)
            for plan in plans[1:]:pd.testing.assert_frame_equal(plans[0],plan)

    def test_development_loader_never_requests_test(self):
        frames={}
        for split in ['train','val']:
            frames[split]=pd.DataFrame({'image_id':[split+str(i) for i in range(4)],
                'pixel_sha256':[split+str(i) for i in range(4)],'image_path':[split+str(i) for i in range(4)],
                'prepared_sha256':['ok']*4})
        def read(root,split):
            self.assertIn(split,frames);return frames[split]
        with patch('region_experiment.read_split',side_effect=read) as reader,patch('region_experiment.digest',return_value='ok'):
            train,val=re.check_train_val(Path('/unused'))
            self.assertEqual([c.args[1] for c in reader.call_args_list],['train','val'])


if __name__=='__main__':unittest.main()
