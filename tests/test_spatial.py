import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from captioning.dataset import load_dataset, train_dataset
from captioning.model import CaptionRNN, VOCABULARY
from captioning.search import SearchConfig, greedy_search, beam_search
from captioning.spatial import SpatialCaptionRNN, patch_features
from captioning.train_demo import synthetic_squares

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'examples/rgb_dataset/manifest.json'


class SpatialTests(unittest.TestCase):
    def test_cache_matches_replay_with_eviction_and_branching(self):
        row = synthetic_squares((0.85,))[0][0]
        for mode in ('learned', 'uniform'):
            m = SpatialCaptionRNN(attention_mode=mode)
            cached = m.cached_decoder(row, max_entries=1)
            for prefix in [(0, 2, 5), (0, 3), (0,), (0, 2, 5), (0, 2, 5)]:
                np.testing.assert_array_equal(cached(prefix), m.next_log_probs(row, prefix))
            with self.assertRaises(ValueError):
                cached((0, 1))

    def test_cache_reuses_regions_and_recurrent_steps(self):
        row = synthetic_squares((0.85,))[0][0]
        model = SpatialCaptionRNN()
        config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=4)
        for search in (greedy_search, beam_search):
            with patch.object(model, '_regions', wraps=model._regions) as regions, patch.object(
                    model, '_step', wraps=model._step) as step:
                expected = search(lambda p: model.next_log_probs(row, p), config)
                baseline = step.call_count
                regions.reset_mock()
                step.reset_mock()
                actual = search(model.cached_decoder(row), config)
                self.assertEqual(actual, expected)
                self.assertEqual(regions.call_count, 1)
                self.assertLessEqual(step.call_count, baseline)
                if search is beam_search:
                    self.assertLess(step.call_count, baseline)

    def test_patch_geometry_and_range_validation(self):
        image = np.zeros((8, 8, 3))
        image[:2, :2, 0] = 1
        patches = patch_features(image.ravel())
        self.assertEqual(patches.shape, (16, 5))
        np.testing.assert_array_equal(patches[0], [1, 0, 0, -1, -1])
        np.testing.assert_array_equal(patches[-1], [0, 0, 0, 1, 1])
        self.assertEqual(patches[:, 0].sum(), 1)
        for bad in [np.zeros(191), np.full(192, np.nan), np.full(192, 2)]:
            with self.assertRaises(ValueError):
                patch_features(bad)

    def test_directional_gradients_all_tensors_both_modes(self):
        rng = np.random.default_rng(19)
        x = rng.uniform(size=(2, 192))
        y = [(0, 2, 5, 1), (0, 3, 1)]
        for mode in ('learned', 'uniform'):
            model = SpatialCaptionRNN(hidden_dim=4, embedding_dim=3, attention_mode=mode)
            _, grads = model.loss_and_gradients(x, y)
            for name, value in model.params.items():
                with self.subTest(mode=mode, parameter=name):
                    direction = rng.normal(size=value.shape)
                    direction /= np.linalg.norm(direction)
                    original = value.copy()
                    value[:] = original + 1e-5 * direction
                    plus = model.loss_and_gradients(x, y)[0]
                    value[:] = original - 1e-5 * direction
                    minus = model.loss_and_gradients(x, y)[0]
                    value[:] = original
                    self.assertAlmostEqual((plus - minus) / 2e-5, np.sum(grads[name] * direction), places=7)

    def test_uniform_zero_query_equivalence_and_matched_initialization(self):
        a, b = SpatialCaptionRNN(), SpatialCaptionRNN(attention_mode='uniform')
        for name in a.params:
            np.testing.assert_array_equal(a.params[name], b.params[name])
        a.params['query_weight'][:] = 0
        x, _ = synthetic_squares((0.8,))
        np.testing.assert_allclose(a.next_log_probs(x[0], (0, 2)), b.next_log_probs(x[0], (0, 2)), atol=1e-14)
        np.testing.assert_allclose(a.attention_for_prefix(x[0], (0, 2)), 1/16)

    def test_attention_is_normalized_and_prefix_conditioned(self):
        x, _ = synthetic_squares((0.8,))
        model = SpatialCaptionRNN()
        a = model.attention_for_prefix(x[0], (0, 2, 5))
        self.assertEqual(a.shape, (3, 16))
        np.testing.assert_allclose(a.sum(axis=1), 1)
        self.assertTrue((a > 0).all())
        self.assertGreater(np.max(np.abs(a[0] - a[1])), 1e-5)
        # Different consumed color tokens affect the next attention query.
        self.assertGreater(np.max(np.abs(a[2] - model.attention_for_prefix(x[0], (0, 3, 5))[2])), 1e-5)

    def test_teacher_forced_loss_matches_inference(self):
        x, y = synthetic_squares((0.8,))
        model = SpatialCaptionRNN()
        expected = -sum(model.next_log_probs(row, ids[:i])[ids[i]]
                        for row, ids in zip(x, y) for i in range(1, len(ids))) / 9
        self.assertAlmostEqual(model.loss_and_gradients(x, y)[0], expected)

    def test_learning_search_and_checkpoint_parity(self):
        x, y = synthetic_squares((0.7, 1.0))
        model = SpatialCaptionRNN()
        before = model.loss_and_gradients(x, y)[0]
        model.fit(x, y, epochs=200)
        self.assertLess(model.loss_and_gradients(x, y)[0], before / 20)
        checks, targets = synthetic_squares((0.85,))
        config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spatial.npz'
            model.save(path)
            restored = SpatialCaptionRNN.load(path)
            for name in model.params:
                np.testing.assert_array_equal(model.params[name], restored.params[name])
            for row, ids in zip(checks, targets):
                for prefix in [(0,), (0, 2), (0, 2, 5)]:
                    np.testing.assert_array_equal(model.next_log_probs(row, prefix), restored.next_log_probs(row, prefix))
                    np.testing.assert_array_equal(model.attention_for_prefix(row, prefix), restored.attention_for_prefix(row, prefix))
                callback = lambda prefix: restored.next_log_probs(row, prefix)
                self.assertEqual(greedy_search(callback, config).token_ids, ids[1:])
                self.assertEqual(beam_search(callback, config)[0].token_ids, ids[1:])

    def test_checkpoint_validation_and_legacy_separation(self):
        model = SpatialCaptionRNN(attention_mode='uniform')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'm.npz'
            model.save(path)
            restored = SpatialCaptionRNN.load(path)
            self.assertEqual(restored.config['attention_mode'], 'uniform')
            with np.load(path, allow_pickle=False) as archive:
                payload = {k: archive[k] for k in archive.files}
            for name, bad in [('query_weight', np.zeros((2, 2))), ('region_bias', np.full(16, np.nan))]:
                np.savez(path, **{**payload, name: bad})
                with self.assertRaises(ValueError):
                    SpatialCaptionRNN.load(path)
            metadata = json.loads(str(payload['metadata']))
            for change in [{'architecture': 'wrong'}, {'vocabulary': ['wrong']}, {'format': 9}]:
                np.savez(path, **{**payload, 'metadata': np.array(json.dumps({**metadata, **change}))})
                with self.assertRaises(ValueError):
                    SpatialCaptionRNN.load(path)
            CaptionRNN().save(path)
            with self.assertRaises(ValueError):
                SpatialCaptionRNN.load(path)
            self.assertEqual(CaptionRNN.load(path).config['image_dim'], 192)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            SpatialCaptionRNN(attention_mode='unknown')
        model = SpatialCaptionRNN()
        for x, y in [(np.zeros((1, 191)), [(0, 2, 1)]), (np.zeros((1, 192)), []),
                     (np.full((1, 192), np.nan), [(0, 2, 1)]), (np.zeros((1, 192)), [(0, 2)])]:
            with self.assertRaises(ValueError):
                model.loss_and_gradients(x, y)
        with self.assertRaises(ValueError):
            model.next_log_probs(np.zeros(192), (0, 1))

    def test_dataset_training_only_and_repeatable_updates(self):
        dataset = load_dataset(MANIFEST)
        x, y = dataset.partition('train')
        expected = SpatialCaptionRNN()
        expected.fit(x, y, epochs=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'run'
            report = train_dataset(MANIFEST, path, epochs=2, architecture='spatial')
            restored = SpatialCaptionRNN.load(path / 'model.npz')
            for name in expected.params:
                np.testing.assert_array_equal(expected.params[name], restored.params[name])
            self.assertEqual(report['architecture'], 'spatial')
            self.assertEqual(report['splits']['train']['caption_records'], 6)

    def test_comparison_cli_and_output_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'comparison'
            cmd = [sys.executable, '-m', 'captioning.spatial_demo', '--manifest', str(MANIFEST),
                   '--output', str(output), '--epochs', '2']
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertTrue(report['matched_initial_parameters'])
            self.assertEqual(report['models']['uniform']['provenance'], report['models']['spatial']['provenance'])
            self.assertEqual(report, json.loads((output / 'comparison.json').read_text()))
            self.assertEqual(np.array(report['attention_trace']['weights']).shape, (3, 4, 4))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
