import tempfile
import unittest
from pathlib import Path

from captioning.dataset import load_dataset
from captioning.in_memory_benchmark import benchmark_loaded, _widths
from captioning.model import CaptionRNN
from captioning.spatial import SpatialCaptionRNN


class InMemoryBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.dataset = load_dataset(root / 'examples/rgb_dataset/manifest.json')

    def test_width_matrix_is_balanced_and_equivalent(self):
        ticks = iter(range(0, 100_000_000_000, 1_000_000))
        report = benchmark_loaded(SpatialCaptionRNN(seed=4), self.dataset,
                                  beam_sizes=(1, 3), repeats=3, warmups=1,
                                  max_new_tokens=2, clock=lambda: next(ticks))
        self.assertEqual(report['beam_sizes'], [1, 3])
        for row in report['widths'].values():
            self.assertEqual(len(row['samples']['cached']), 3)
            self.assertEqual(len(row['samples']['uncached']), 3)
            self.assertTrue(row['predictions_equivalent'])

    def test_model_width_and_clock_controls_are_validated(self):
        with self.assertRaisesRegex(ValueError, 'spatial'):
            benchmark_loaded(CaptionRNN(), self.dataset)
        for widths in ((), (1, 1), (0, 2), [1, 2]):
            with self.assertRaises(ValueError):
                benchmark_loaded(SpatialCaptionRNN(), self.dataset, beam_sizes=widths)
        self.assertEqual(_widths('1,3,5'), (1, 3, 5))
