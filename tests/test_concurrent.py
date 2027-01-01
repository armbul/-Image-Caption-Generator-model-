import unittest
import numpy as np

from captioning.concurrent import check_concurrency, decode_many, iter_decode
from captioning.model import CaptionRNN
from captioning.spatial import SpatialCaptionRNN


class ConcurrentDecodeTests(unittest.TestCase):
    @unittest.skipUnless(__import__('sys').platform == 'linux', 'Linux RSS units')
    def test_repeat_probe_reports_fresh_process_samples(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from captioning.stream_memory import compare_windows
        manifest = Path(__file__).resolve().parents[1] / 'examples/rgb_dataset/manifest.json'
        with TemporaryDirectory() as folder:
            checkpoint = str(Path(folder) / 'model.npz')
            self.model.save(checkpoint)
            matrix = compare_windows(Namespace(checkpoint=checkpoint, manifest=str(manifest),
                                               requests=3, workers=1, repetitions=2,
                                               fixture_offset=1, fixture_rows=1), [1, 4])
        self.assertEqual(list(matrix['windows']), ['1', '4'])
        self.assertEqual(matrix['execution_order'], [1, 4, 4, 1])
        report = matrix['windows']['4']
        self.assertTrue(all(run['max_pending'] == 4 for run in report['runs']))
        self.assertTrue(all(run['fixture_offset'] == 1 and run['fixture_rows_used'] == 1
                            for run in report['runs']))
        self.assertEqual(len(report['runs']), 2)
        peaks = [run['peak_after_kib'] for run in report['runs']]
        self.assertEqual(report['peak_range_kib'], [min(peaks), max(peaks)])
        times = [run['elapsed_ms'] for run in report['runs']]
        self.assertGreater(min(times), 0)
        self.assertEqual(report['elapsed_range_ms'], [min(times), max(times)])
        self.assertAlmostEqual(report['median_elapsed_ms'], sum(times) / 2)
        rates = [run['requests_per_second'] for run in report['runs']]
        self.assertEqual(report['throughput_range_rps'], [min(rates), max(rates)])
        for run in report['runs']:
            self.assertAlmostEqual(run['requests_per_second'] * run['elapsed_ms'] / 1000,
                                   run['requests'])
        p95 = [run['p95_request_ms'] for run in report['runs']]
        self.assertEqual(report['request_p95_range_ms'], [min(p95), max(p95)])
        self.assertAlmostEqual(report['median_request_p95_ms'], sum(p95) / 2)
        decode = [run['median_decode_ms'] for run in report['runs']]
        self.assertEqual(report['decode_median_range_ms'], [min(decode), max(decode)])
        self.assertAlmostEqual(report['median_decode_ms'], sum(decode) / 2)

    @unittest.skipUnless(__import__('sys').platform == 'linux', 'Linux RSS units')
    def test_memory_probe_preserves_digest_across_windows(self):
        from captioning.stream_memory import probe
        serial = probe(self.model, self.rows, requests=6, workers=1, max_pending=1)
        parallel = probe(self.model, self.rows, requests=6, workers=2, max_pending=4)
        self.assertEqual(serial['result_digest'], parallel['result_digest'])
        self.assertEqual(serial['fixture_digest'], parallel['fixture_digest'])
        other = probe(self.model, self.rows[::-1], requests=6, workers=1, max_pending=1)
        self.assertNotEqual(serial['fixture_digest'], other['fixture_digest'])
        self.assertGreaterEqual(parallel['peak_after_kib'], parallel['peak_before_kib'])
        self.assertEqual(parallel['requests'], 6)
        self.assertEqual(parallel['fixture_rows_used'], min(6, len(self.rows)))
        self.assertGreater(parallel['median_request_ms'], 0)
        self.assertGreater(parallel['median_decode_ms'], 0)
        self.assertLessEqual(parallel['median_decode_ms'], parallel['median_request_ms'])
        self.assertGreaterEqual(parallel['p95_request_ms'], parallel['median_request_ms'])

    def test_reused_input_buffer_preserves_each_rows_pixels(self):
        from unittest.mock import patch
        def source():
            buffer = self.rows[0].copy()
            for row in self.rows:
                buffer[:] = row
                yield buffer
        with patch('captioning.concurrent.decode_one', side_effect=lambda model, row: row) as decode:
            outputs = list(iter_decode(self.model, source(), workers=2, max_pending=3))
        self.assertEqual(decode.call_count, len(self.rows))
        np.testing.assert_array_equal(outputs, self.rows)

    def test_stream_only_pulls_a_bounded_window(self):
        seen = []
        def source():
            for index, row in enumerate(self.rows):
                seen.append(index)
                yield row
        with self.subTest('ordered lazy results'):
            stream = iter_decode(self.model, source(), workers=4, max_pending=2)
            self.addCleanup(stream.close)
            first = next(stream)
            self.assertEqual(seen, [0, 1])
            self.assertEqual([first, *stream], decode_many(self.model, self.rows, workers=1))
        with self.assertRaisesRegex(ValueError, 'max_pending'):
            list(iter_decode(self.model, self.rows, max_pending=True))
    def setUp(self):
        rng = np.random.default_rng(17)
        self.rows = rng.random((12, 192))
        self.model = SpatialCaptionRNN(seed=11)

    def test_concurrent_predictions_equal_serial_and_caches_are_isolated(self):
        report = check_concurrency(self.model, self.rows, workers=4,
                                   beam_size=3, max_new_tokens=5, max_bytes=512)
        self.assertTrue(report['predictions_equivalent'])
        self.assertEqual(report['requests'], 12)
        self.assertEqual(report['cache']['image_encodes'], 12)
        self.assertLessEqual(report['cache']['max_peak_bytes'], 512)

    def test_results_keep_input_order(self):
        concurrent = decode_many(self.model, self.rows, workers=3, max_new_tokens=4)
        serial = decode_many(self.model, self.rows, workers=1, max_new_tokens=4)
        self.assertEqual([(r['greedy']['token_ids'], r['beam']['token_ids']) for r in concurrent],
                         [(r['greedy']['token_ids'], r['beam']['token_ids']) for r in serial])
        self.assertEqual(len({id(r['cache']) for r in concurrent}), len(concurrent))

    def test_invalid_model_workers_and_empty_input_fail_before_work(self):
        with self.assertRaisesRegex(ValueError, 'spatial model'):
            decode_many(CaptionRNN(), self.rows)
        for workers in (0, -1, True):
            with self.assertRaisesRegex(ValueError, 'workers'):
                decode_many(self.model, self.rows, workers=workers)
        with self.assertRaisesRegex(ValueError, 'feature row'):
            decode_many(self.model, [], workers=2)


if __name__ == '__main__': unittest.main()
