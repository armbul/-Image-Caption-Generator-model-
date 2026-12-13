import unittest
import numpy as np

from captioning.cache_pressure import byte_pressure_probe
from captioning.spatial import SpatialCaptionRNN


class CacheByteBudgetTests(unittest.TestCase):
    def test_byte_budget_bounds_retained_state_arrays(self):
        model=SpatialCaptionRNN(seed=5);image=np.zeros((8,8,3))
        report=byte_pressure_probe(model,image,byte_budgets=(128,1024,8192),length=6)
        self.assertTrue(report['outputs_equivalent'])
        for budget,row in zip(report['byte_budgets'],report['results'].values()):
            self.assertLessEqual(row['peak_bytes'],budget)
            self.assertEqual(row['current_bytes'],row['peak_entries']*row['state_bytes'])
        self.assertGreater(report['results']['128']['evictions'],0)
        self.assertEqual(report['results']['8192']['evictions'],0)

    def test_decoder_rejects_invalid_byte_budget_and_collector(self):
        model=SpatialCaptionRNN();image=np.zeros((8,8,3))
        for budget in (0,-1,True,1.5):
            with self.assertRaisesRegex(ValueError,'max_bytes'):
                model.cached_decoder(image,max_bytes=budget)
        with self.assertRaisesRegex(ValueError,'empty'):
            model.cached_decoder(image,stats={'old':1})
