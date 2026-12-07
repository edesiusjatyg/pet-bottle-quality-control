"""Protect saved preprocessing, parent lineage, and legacy compatibility."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deep_learning import image_views
from run import resolve_preprocessing
from vision import preprocessing_config, prepare


class PreprocessingTests(unittest.TestCase):
    def test_invalid_saved_settings_fail(self):
        for config in [{'clahe_edge': -1}, {'clahe_edge': float('nan')},
                       {'tile': 0}, {'tile': 2.5}, {'tile': True}, {'unexpected': 1}]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                preprocessing_config(config)

    def test_continuing_run_inherits_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {'preprocessing': {'clahe_edge': 2, 'tile': 8}}
            (root/'ml_selected_config.json').write_text(json.dumps(cfg))
            self.assertEqual(resolve_preprocessing(root)['clahe_edge'], 2)
            with self.assertRaises(ValueError):
                resolve_preprocessing(root, clahe_edge=0)
            (root/'dl_selected_config.json').write_text('{}')
            with self.assertRaises(ValueError):
                resolve_preprocessing(root)

    def test_legacy_and_explicit_default_are_identical(self):
        rgb = np.random.default_rng(1).integers(0, 255, (96, 64, 3), dtype=np.uint8)
        a, info_a, mask_a = prepare(rgb)
        b, info_b, mask_b = prepare(rgb, preprocessing=preprocessing_config())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(mask_a, mask_b)
        self.assertEqual(info_a, info_b)

    def test_clahe_does_not_change_raw_input_or_augmentation_lineage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rgb = np.random.default_rng(2).integers(0, 255, (100, 80, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(root/'photo.png')
            frame = pd.DataFrame([{'image_path': 'photo.png', 'class_id': 0, 'image_id': 'a'}])
            a, y, parents, lineage = image_views(root, frame, 'raw', 64, 2)
            b, _, _, other = image_views(root, frame, 'raw', 64, 2, preprocessing={'clahe_edge': 2})
            self.assertTrue(torch.equal(a, b))
            pd.testing.assert_frame_equal(lineage, other)
            self.assertEqual(parents.tolist(), [0, 0, 0])
            self.assertEqual(y.tolist(), [0, 0, 0])
            with patch('deep_learning.prepare', wraps=prepare) as crop:
                _, _, _, pcd_lineage = image_views(root, frame, 'pcd', 64, 2, preprocessing={'clahe_edge': 2})
                self.assertEqual(crop.call_args.args[2], {'clahe_edge': 2})
            pd.testing.assert_frame_equal(lineage, pcd_lineage)


if __name__ == '__main__':
    unittest.main()
