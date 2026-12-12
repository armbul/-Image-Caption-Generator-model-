import unittest
import numpy as np

from captioning.cache_pressure import branching_schedule, pressure_probe
from captioning.spatial import SpatialCaptionRNN


class CachePressureTests(unittest.TestCase):
    def test_observable_cache_stays_bounded_under_branches(self):
        model=SpatialCaptionRNN(seed=3); image=np.zeros((8,8,3))
        report=pressure_probe(model,image,capacities=(1,64),length=6)
        self.assertTrue(report['outputs_equivalent'])
        self.assertEqual(report['results']['1']['peak_entries'],1)
        self.assertGreater(report['results']['1']['evictions'],0)
        self.assertEqual(report['results']['64']['evictions'],0)
        self.assertGreater(report['results']['64']['exact_hits'],0)

    def test_schedule_and_capacity_validation(self):
        with self.assertRaises(ValueError):branching_schedule(1)
        for values in ((),(1,1),(0,2),[1,2]):
            with self.assertRaises(ValueError):
                pressure_probe(SpatialCaptionRNN(),np.zeros((8,8,3)),capacities=values)
