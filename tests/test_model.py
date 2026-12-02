import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from captioning.model import CaptionRNN, image_features, VOCABULARY
from captioning.train_demo import synthetic_squares
from captioning.search import SearchConfig, greedy_search, beam_search


class ModelTests(unittest.TestCase):
    def test_directional_gradients_for_every_parameter(self):
        model = CaptionRNN(image_dim=3, hidden_dim=4, embedding_dim=3)
        x = np.array([[0.2, 0.4, 0.7], [0.8, 0.1, 0.3]])
        y = [(0, 2, 5, 1), (0, 3, 1)]
        _, grads = model.loss_and_gradients(x, y)
        rng = np.random.default_rng(17)
        for name, value in model.params.items():
            with self.subTest(parameter=name):
                direction = rng.normal(size=value.shape)
                direction /= np.linalg.norm(direction)
                original = value.copy()
                epsilon = 1e-5
                value[:] = original + epsilon * direction
                plus = model.loss_and_gradients(x, y)[0]
                value[:] = original - epsilon * direction
                minus = model.loss_and_gradients(x, y)[0]
                value[:] = original
                self.assertAlmostEqual((plus - minus) / (2 * epsilon), np.sum(grads[name] * direction), places=7)

    def test_inference_matches_teacher_forcing_loss(self):
        model = CaptionRNN(image_dim=2)
        x = np.array([[0.3, 0.9]])
        ids = (0, 2, 5, 1)
        expected = -sum(model.next_log_probs(x[0], ids[:i])[ids[i]] for i in range(1, len(ids))) / 3
        self.assertAlmostEqual(model.loss_and_gradients(x, [ids])[0], expected)
        self.assertAlmostEqual(np.exp(model.next_log_probs(x[0], (0,))).sum(), 1)

    def test_training_image_conditioning_and_search(self):
        x, y = synthetic_squares((0.7, 1.0))
        model = CaptionRNN()
        initial = model.loss_and_gradients(x, y)[0]
        model.fit(x, y, epochs=200)
        self.assertLess(model.loss_and_gradients(x, y)[0], initial / 20)
        checks, expected = synthetic_squares((0.85,))
        for features, ids in zip(checks, expected):
            callback = lambda prefix: model.next_log_probs(features, prefix)
            config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=4)
            self.assertEqual(greedy_search(callback, config).token_ids, ids[1:])
            self.assertEqual(beam_search(callback, config)[0].token_ids, ids[1:])

    def test_repeatable_initialization_and_updates(self):
        x, y = synthetic_squares((0.7,))
        a, b = CaptionRNN(), CaptionRNN()
        self.assertEqual(a.fit(x, y, epochs=3), b.fit(x, y, epochs=3))
        for name in a.params:
            np.testing.assert_array_equal(a.params[name], b.params[name])

    def test_checkpoint_preserves_all_parameters_and_scores(self):
        model = CaptionRNN(image_dim=2)
        x = np.array([[0.2, 0.8]])
        model.fit(x, [(0, 2, 1)], epochs=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            model.save(path)
            restored = CaptionRNN.load(path)
            for name in model.params:
                np.testing.assert_array_equal(model.params[name], restored.params[name])
            for prefix in [(0,), (0, 2), (0, 2, 5)]:
                np.testing.assert_array_equal(model.next_log_probs(x[0], prefix), restored.next_log_probs(x[0], prefix))

    def test_checkpoint_rejects_bad_shapes_values_format_and_names(self):
        model = CaptionRNN()
        metadata = dict(format=1, config=model.config, vocabulary=list(VOCABULARY))
        variants = [dict(model.params, image_bias=np.zeros(2)),
                    dict(model.params, image_bias=np.full(16, np.nan)),
                    dict(model.params, extra=np.zeros(1))]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.npz'
            for parameters in variants:
                np.savez(path, metadata=np.array(json.dumps(metadata)), **parameters)
                with self.assertRaises(ValueError):
                    CaptionRNN.load(path)
            for field, value in [('format', 99), ('vocabulary', ['wrong'])]:
                changed = {**metadata, field: value}
                np.savez(path, metadata=np.array(json.dumps(changed)), **model.params)
                with self.assertRaises(ValueError):
                    CaptionRNN.load(path)

    def test_input_validation(self):
        model = CaptionRNN(image_dim=2)
        for x, ids in [([1], (0,)), ([np.nan, 0], (0,)), ([0, 0], ()),
                       ([0, 0], (2,)), ([0, 0], (0, 1)), ([0, 0], (0, 99)), ([0, 0], (0, True))]:
            with self.subTest(x=x, ids=ids), self.assertRaises(ValueError):
                model.next_log_probs(x, ids)
        for captions in [[], [(0, 2)], [(0, 1, 2, 1)], [(0, 0, 1)]]:
            with self.assertRaises(ValueError):
                model.loss_and_gradients([[0, 0]], captions)
        for kwargs in [dict(epochs=0), dict(learning_rate=float('nan')), dict(clip_norm=0)]:
            with self.assertRaises(ValueError):
                model.fit([[0, 0]], [(0, 2, 1)], **kwargs)

    def test_image_features_are_validated_and_copied(self):
        image = np.zeros((8, 8, 3))
        flat = image_features(image)
        image[:] = 1
        self.assertEqual(flat.sum(), 0)
        for bad in [np.zeros((8, 8)), np.full((8, 8, 3), np.nan), np.full((8, 8, 3), 255)]:
            with self.assertRaises(ValueError):
                image_features(bad)

    def test_working_training_cli_and_existing_output_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'smoke'
            command = [sys.executable, '-m', 'captioning.train_demo', '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report['greedy_exact_matches'], 3)
            self.assertTrue(report['checkpoint_log_probs_identical'])
            self.assertEqual(report, json.loads((output / 'report.json').read_text()))
            original = (output / 'model.npz').read_bytes()
            again = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(original, (output / 'model.npz').read_bytes())


if __name__ == '__main__':
    unittest.main()
