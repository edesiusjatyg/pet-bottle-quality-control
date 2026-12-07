"""Guard against accidental test reselection and deployment head drift."""
from pathlib import Path
import json, sys, tempfile, unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import digest
import dino_test
from dino_linear import LinearHead


class FinalProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        models = {}
        for branch in ['raw', 'pcd']:
            path = self.out/f'{branch}.joblib'
            path.write_bytes(branch.encode())
            models[branch] = {'feature_set':'cls','classifier':'logreg','branch':branch,
                              'model_path':path.name,'sha256':digest(path)}
        self.cfg = {'dataset':{'version':'toy'},'primary':['cls','logreg'],
                    'models':models,'weights_sha256':'toy'}
        (self.out/'selected_config.json').write_text(json.dumps(self.cfg))
        self.identity = patch('dino_test.identity',return_value=self.cfg['dataset'])
        self.identity.start();self.addCleanup(self.identity.stop)

    def test_locked_primary_configuration_is_stable(self):
        dino_test.lock(self.out,self.out)
        self.assertEqual(len(dino_test.check_lock(self.out,self.out)['primary_models']),2)

    def test_changed_checkpoint_is_rejected(self):
        dino_test.lock(self.out,self.out)
        (self.out/'raw.joblib').write_bytes(b'changed')
        with self.assertRaises(ValueError):dino_test.check_lock(self.out,self.out)

    def test_changed_configuration_is_rejected(self):
        dino_test.lock(self.out,self.out)
        self.cfg['size']=320
        (self.out/'selected_config.json').write_text(json.dumps(self.cfg))
        with self.assertRaises(ValueError):dino_test.check_lock(self.out,self.out)

    def test_repeat_evaluation_stops_before_backbone_or_test_access(self):
        dino_test.lock(self.out,self.out);(self.out/'final_test').mkdir()
        with patch('dino_test.load_backbone') as model,patch('dino_test.read_split') as read:
            with self.assertRaises(FileExistsError):dino_test.evaluate_test(self.out,self.out)
            model.assert_not_called();read.assert_not_called()

    def test_lock_cannot_be_silently_replaced(self):
        dino_test.lock(self.out,self.out)
        with self.assertRaises(FileExistsError):dino_test.lock(self.out,self.out)

    def test_portable_head_preserves_class_mapping_and_softmax(self):
        head=LinearHead({'mean':[0,0],'scale':[1,2],'coef':[[1,0],[-1,0]],
                         'intercept':[0,0],'coef_dtype':'float32','classes':[3,1]})
        x=np.array([[3,0],[-3,0]],dtype=np.float32)
        np.testing.assert_array_equal(head.predict(x),[3,1])
        np.testing.assert_allclose(head.predict_proba(x).sum(1),1)


if __name__=='__main__':unittest.main()
