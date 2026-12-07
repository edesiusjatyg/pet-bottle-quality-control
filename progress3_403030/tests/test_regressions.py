"""Numerical, data-lineage, and real-image semantic regression checks."""
from pathlib import Path
import os,sys,unittest
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from features import glcm,reference_fit,reference_apply,WIDTH,FEATURE_COLUMNS,extract
from vision import prepare,label_region
from common import load_rgb,read_split
from deep_learning import BottleModel,configure_partial,finetune

ROOT=Path(os.environ.get('AQUVIVA_DATASET_ROOT',Path(__file__).resolve().parents[1]/'data/comvis_dataset_403030'))

class NumericalTests(unittest.TestCase):
    def test_glcm_probability_definitions(self):
        gray=np.full((10,10),120,np.uint8);d=glcm(gray,np.ones((10,10),bool),2)
        for direction in ['h','v']:
            self.assertEqual(d[f'glcm_energy_{direction}'],1.)
            self.assertEqual(d[f'glcm_asm_{direction}'],1.)
            self.assertEqual(d[f'glcm_contrast_{direction}'],0.)
        with self.assertRaises(ValueError):glcm(gray,np.ones_like(gray,bool),0)
    def test_distance_changes_spatial_measurement(self):
        gray=np.tile(np.array([0,255]*10,np.uint8),(20,1));mask=np.ones_like(gray,bool)
        self.assertGreater(glcm(gray,mask,1)['glcm_contrast_h'],.99)
        self.assertEqual(glcm(gray,mask,2)['glcm_contrast_h'],0.)
    def test_missing_deviation_is_not_normal(self):
        raw=pd.DataFrame({c:[np.nan] for c in WIDTH})
        d=reference_apply(raw,{c:.2 for c in WIDTH})
        self.assertTrue(np.isnan(d.profile_dev_fraction_over_03.iloc[0]))
    def test_reference_uses_only_normal_fit_rows(self):
        f=pd.DataFrame({c:[.2,.25,4.] for c in WIDTH});meta=pd.DataFrame({'class_name':['normal','normal','penyok']})
        r=reference_fit(f,meta)
        self.assertAlmostEqual(r[WIDTH[0]],.225)
    def test_background_not_label(self):
        rgb=np.full((512,180,3),210,np.uint8)
        _,d=label_region(rgb,np.ones((512,180),bool),True)
        self.assertEqual(d['label_found'],0)
        self.assertTrue(np.isnan(d['label_angle_relative_deg']))
    def test_only_requested_backbone_blocks_unfrozen(self):
        m=BottleModel();configure_partial(m,2)
        self.assertFalse(any(p.requires_grad for p in m.backbone.features[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in m.backbone.features[-1].parameters()))
        self.assertTrue(all(p.requires_grad for p in m.head.parameters()))
    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'models/backbone_imagenet_v2.pt').exists(),'Bundled pretrained weights needed')
    def test_real_backbone_update_keeps_early_blocks_frozen(self):
        torch.set_num_threads(2)
        state=torch.load(Path(__file__).resolve().parents[1]/'models/backbone_imagenet_v2.pt',map_location='cpu',weights_only=True)
        m=BottleModel(state);before=m.backbone.features[0][0].weight.detach().clone()
        x=torch.randn(4,3,96,96);y=torch.arange(4)
        after,_,audit=finetune(m,x,y,torch.device('cpu'),epochs=1,batch=4)
        self.assertTrue(torch.equal(before,after.backbone.features[0][0].weight))
        self.assertGreater(audit['max_abs_update'],0)
        self.assertTrue(audit['bn_running_statistics_unchanged'])

@unittest.skipUnless((ROOT/'metadata.csv').exists(),'Set AQUVIVA_DATASET_ROOT to run real-image regression tests')
class DatasetTests(unittest.TestCase):
    def test_known_unlabeled_reflection_is_not_print(self):
        train=read_split(ROOT,'train')
        for name in ['labelhilang4824.JPG','labelhilang4825.JPG','labelhilang4826.JPG']:
            if not (train.source_filename==name).any():continue
            r=train[train.source_filename==name].iloc[0]
            rgb=load_rgb(ROOT/r.image_path,1024);f,_,_=extract(rgb,'roi',1)
            self.assertEqual(f['label_found'],0.,name)
    def test_real_label_measurement_is_available(self):
        train=read_split(ROOT,'train')
        for name in ['labelmiring4831.JPG','normal4808.JPG']:
            if not (train.source_filename==name).any():continue
            r=train[train.source_filename==name].iloc[0]
            f,info,_=extract(load_rgb(ROOT/r.image_path,1024),'roi',1)
            self.assertEqual(f['label_found'],1.,name)
            self.assertEqual(f['label_angle_valid'],1.,name)
            self.assertTrue(np.isfinite(f['label_angle_relative_deg']))
            self.assertTrue(set(FEATURE_COLUMNS)-set(f)==set(c for c in FEATURE_COLUMNS if c.startswith('normal_width_deviation_') or c.startswith('profile_dev_')))
    def test_rotation_preserves_bottle_coverage(self):
        train=read_split(ROOT,'train')
        if not (train.source_filename=='normal4808.JPG').any():self.skipTest('Known regression photo is outside the new train split')
        r=train[train.source_filename=='normal4808.JPG'].iloc[0]
        rgb=load_rgb(ROOT/r.image_path,1024);crop,info,_=prepare(rgb)
        self.assertEqual(info['roi_found'],1)
        self.assertEqual(crop.shape[0],512)
        self.assertGreater(crop.shape[0]/crop.shape[1],1.8)

if __name__=='__main__':unittest.main()
