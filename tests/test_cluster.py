"""Synthetic regression tests for the restored Cluster workflow.

The temporary test encoder is not AE_CRC and is never used by the application.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from TCAMIL.Cluster import local_clustering
from TCAMIL.Cluster import Clustering


class TestClusterIntegration(unittest.TestCase):
    def test_shared_kernel_and_small_slide_rule(self):
        self.assertIs(local_clustering.calc_num_clusters, Clustering.calc_num_clusters)
        self.assertIs(local_clustering._anchor_spectral_clustering, Clustering._anchor_spectral_clustering)
        self.assertEqual(Clustering.calc_num_clusters(10000), 25)
        np.testing.assert_array_equal(local_clustering.cluster_features(np.ones((3, 6)), 4), np.zeros(3))

    @unittest.skipUnless(importlib.util.find_spec('torchvision') and importlib.util.find_spec('seaborn'), 'Install the optional cluster dependencies')
    def test_legacy_cpu_workflow(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            enc = d / 'wrappers/Encoders'
            enc.mkdir(parents=True)
            (enc / '__init__.py').write_text('')
            (enc / 'AECRCEncoder.py').write_text('''import torch
from torchvision.transforms import ToTensor
class AECRCEncoder:
    def __init__(self, config, actual_gpu_id=None):
        self.device = torch.device('cpu')
        self.transform = ToTensor()
        self.feature_dim = 6
        self.model = torch.nn.Identity()
    def extract_features(self, x):
        return torch.cat((x.mean((2, 3)), x.std((2, 3))), 1).numpy()
''')
            slide = d / 'tiles/slide-001'
            slide.mkdir(parents=True)
            rng = np.random.default_rng(42)
            for j in range(64):
                pixels = rng.integers(0, 200, (16, 16, 3), dtype=np.uint8)
                pixels[:, :, 0] = j * 3
                Image.fromarray(pixels).save(slide / f'x{j*256}_y0.png')
            cmd = [sys.executable, '-m', 'TCAMIL.Cluster.run_clustering',
                   '--input_path', str(d / 'tiles'), '--output_path', str(d / 'out'),
                   '--encoder_root', str(enc.parent), '--device', 'cpu',
                   '--dim_reduce', '4', '--batch_size', '16', '--store_plots', 'true',
                   '--store_clusters', 'true', '--store_samples', 'true']
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            result = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + '\n' + result.stderr)
            f = pd.read_csv(d / 'out/features/slide-001/features.csv')
            a = pd.read_csv(d / 'out/features/slide-001/cluster_assignments.csv')
            summary = pd.read_csv(d / 'out/Summary.csv')
            self.assertEqual(len(f), 64)
            self.assertEqual(len(a), 64)
            self.assertEqual(len(summary), 1)
            pd.testing.assert_series_equal(f.File_Path, a.File_Path)
            np.testing.assert_array_equal(a.Cluster, local_clustering.cluster_features(f.drop(columns='File_Path').to_numpy(np.float32), 4, 42))
            self.assertTrue(list((d / 'out/plots/slide-001').glob('*')))
            self.assertEqual(len(list((d / 'out/clusters/slide-001').rglob('*.png'))), 64)
            self.assertTrue(list((d / 'out/samples/slide-001').rglob('*.png')))


if __name__ == '__main__':
    unittest.main()
