"""No-new-MLP architecture, matched parent CV, and checkpoint invariants."""
from pathlib import Path
import sys,unittest
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from head_comparison import FrozenHeadNet,load_projection,cv_splits,view_indices,new_svm,train_small_output
from deep_learning import BottleModel

class HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_parent_views_never_enter_heldout(self):
        parents=np.repeat(np.arange(8),4);aug=np.tile(np.arange(4),8)
        fit=np.array([0,1,2,3]);held=np.array([4,5,6,7])
        ti,vi=view_indices(parents,aug,fit,held)
        self.assertEqual(len(ti),16);self.assertEqual(len(vi),4)
        self.assertTrue(np.all(aug[vi]==0));self.assertFalse(set(parents[ti])&set(parents[vi]))
    def test_identical_cv_covers_originals_once_per_seed(self):
        frame=pd.DataFrame({'class_id':np.repeat(np.arange(4),5)})
        seen={seed:[] for seed in [2026,42]}
        for seed,fold,fit,held in cv_splits(frame,5,[2026,42]):
            self.assertFalse(set(fit)&set(held));seen[seed].extend(held)
        for v in seen.values():self.assertEqual(sorted(v),list(range(20)))
    def test_native_has_only_5124_trainable_output_parameters(self):
        # Synthetic weights test architecture only, not the production source.
        projection=torch.nn.Sequential(torch.nn.Linear(960,1280),torch.nn.Hardswish())
        m=FrozenHeadNet(BottleModel().backbone.state_dict(),'native',projection)
        m.train()
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),5124)
        self.assertFalse(m.backbone.training);self.assertFalse(m.projection.training);self.assertTrue(m.head.training)
    def test_linear_has_only_3844_trainable_parameters(self):
        m=FrozenHeadNet(BottleModel().backbone.state_dict(),'linear')
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),3844)
        self.assertEqual(len(m.head),2)
    def test_rbf_scores_match_prediction_and_scaler_is_fit_only_on_fit(self):
        rng=np.random.default_rng(6);x=rng.normal(size=(20,6));y=np.repeat(np.arange(4),5)
        m=new_svm({'C':1.,'gamma':'scale'});m.fit(x,y)
        np.testing.assert_allclose(m['standardscaler'].mean_,x.mean(0))
        xx=rng.normal(size=(40,6))*5
        np.testing.assert_array_equal(m.predict(xx),m.classes_[m.decision_function(xx).argmax(1)])
    def test_head_fit_is_reproducible(self):
        rng=np.random.default_rng(2);z=rng.normal(size=(16,12)).astype('float32');y=np.repeat(np.arange(4),4)
        a,_=train_small_output(z,y,.003,2,8,2026,torch.device('cpu'))
        b,_=train_small_output(z,y,.003,2,8,2026,torch.device('cpu'))
        self.assertTrue(all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items()))
    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'results_head_comparison/models/native_projection.pt').exists(),'Real native projection not bundled')
    def test_bundled_projection_is_frozen_with_expected_dimensions(self):
        path=Path(__file__).resolve().parents[1]/'results_head_comparison/models/native_projection.pt'
        projection=load_projection(path)
        self.assertEqual(tuple(projection(torch.zeros(2,960)).shape),(2,1280))
        self.assertFalse(any(p.requires_grad for p in projection.parameters()))

if __name__=='__main__':unittest.main()
