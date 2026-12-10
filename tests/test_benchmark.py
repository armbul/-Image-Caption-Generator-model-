import tempfile
import unittest
from pathlib import Path

from captioning.benchmark import benchmark_checkpoint
from captioning.dataset import load_dataset
from captioning.spatial import SpatialCaptionRNN


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(__file__).resolve().parents[1]
        self.manifest = root / 'examples/rgb_dataset/manifest.json'
        self.checkpoint = Path(self.tmp.name) / 'spatial.npz'
        SpatialCaptionRNN(seed=9).save(self.checkpoint)

    def test_balanced_samples_and_equivalence(self):
        ticks = iter(range(0, 10_000_000_000, 1_000_000))
        report = benchmark_checkpoint(self.checkpoint, self.manifest,
                                      repeats=3, warmups=1, max_new_tokens=2,
                                      clock=lambda: next(ticks))
        self.assertEqual(len(report['samples']['cached']), 3)
        self.assertEqual(len(report['samples']['uncached']), 3)
        self.assertTrue(report['predictions_equivalent'])
        self.assertEqual(report['records'], 3)

    def test_rejects_invalid_repeat_controls(self):
        with self.assertRaises(ValueError):
            benchmark_checkpoint(self.checkpoint, self.manifest, repeats=0)
        with self.assertRaises(ValueError):
            benchmark_checkpoint(self.checkpoint, self.manifest, warmups=-1)
