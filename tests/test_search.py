from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from captioning import SearchConfig, beam_search, greedy_search
from captioning.demo import run_demo, synthetic_log_probs


def logs(probabilities):
    return tuple(math.log(p) if p else -math.inf for p in probabilities)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.config = SearchConfig(5, 0, 1, max_new_tokens=3)

    def test_greedy_and_beam_known_probability(self):
        greedy = greedy_search(synthetic_log_probs, self.config)
        beam = beam_search(synthetic_log_probs, self.config, beam_size=2)
        self.assertEqual(greedy.token_ids, (2, 3, 1))
        self.assertEqual(beam[0].token_ids, (3, 1))
        self.assertAlmostEqual(math.exp(greedy.log_probability), 0.3)
        self.assertAlmostEqual(math.exp(beam[0].log_probability), 0.4)

    def test_wide_beam_matches_independent_exhaustive_enumeration(self):
        config = SearchConfig(4, 0, 1, max_new_tokens=3, length_penalty=0.7)

        def model(prefix):
            return logs((0, 0.2, 0.5, 0.3) if prefix[-1] == 2 else (0, 0.4, 0.2, 0.4))

        expected = []
        for size in range(1, config.max_new_tokens + 1):
            for ids in itertools.product((1, 2, 3), repeat=size):
                if 1 in ids[:-1] or (ids[-1] != 1 and size != config.max_new_tokens):
                    continue
                logp = sum(model((0,) + ids[:i])[token] for i, token in enumerate(ids))
                expected.append((ids, logp, logp / ((5 + size) / 6) ** 0.7))
        expected.sort(key=lambda row: (-row[2], row[0]))
        actual = beam_search(model, config, beam_size=100)
        self.assertEqual([h.token_ids for h in actual], [row[0] for row in expected])
        for hypothesis, row in zip(actual, expected):
            self.assertAlmostEqual(hypothesis.log_probability, row[1])
            self.assertAlmostEqual(hypothesis.score, row[2])

    def test_eos_never_expanded(self):
        prefixes = []

        def model(prefix):
            self.assertNotIn(1, prefix)
            prefixes.append(prefix)
            return logs((0, 0.8, 0.2, 0, 0))

        greedy = greedy_search(model, self.config)
        self.assertTrue(greedy.ended)
        self.assertEqual(greedy.token_ids, (1,))
        self.assertEqual(prefixes, [(0,)])
        beam = beam_search(model, self.config)
        self.assertEqual(beam[0].token_ids, (1,))

    def test_token_cap_retains_unfinished(self):
        model = lambda prefix: logs((0, 0, 1, 0, 0))
        for result in (greedy_search(model, self.config), beam_search(model, self.config)[0]):
            self.assertEqual(result.token_ids, (2, 2, 2))
            self.assertFalse(result.ended)

    def test_minimum_length_and_bos_constraint_preserve_original_scores(self):
        config = replace(self.config, min_tokens=1)
        model = lambda prefix: logs((0.3, 0.6, 0.1, 0, 0))
        result = greedy_search(model, config)
        self.assertEqual(result.token_ids, (2, 1))
        self.assertAlmostEqual(result.log_probability, math.log(0.1 * 0.6))

    def test_forbidden_tokens_and_input_freeze(self):
        forbidden = [2]
        config = replace(self.config, forbidden_ids=forbidden)
        forbidden.clear()
        result = greedy_search(synthetic_log_probs, config)
        self.assertEqual(result.token_ids, (3, 1))
        self.assertEqual(config.forbidden_ids, (2,))

    def test_deterministic_ties(self):
        config = replace(self.config, max_new_tokens=1)
        model = lambda prefix: logs((0, 0, 0.5, 0.5, 0))
        self.assertEqual(greedy_search(model, config).token_ids, (2,))
        self.assertEqual([h.token_ids for h in beam_search(model, config)], [(2,), (3,)])

    def test_length_penalty_can_change_ranking(self):
        model = lambda prefix: logs((0, 0.4, 0.6, 0, 0)) if len(prefix) == 1 else logs((0, 0.6, 0.4, 0, 0))
        config = replace(self.config, max_new_tokens=2)
        self.assertEqual(beam_search(model, config)[0].token_ids, (1,))
        normalized = beam_search(model, replace(config, length_penalty=1.0))
        self.assertEqual(normalized[0].token_ids, (2, 1))
        self.assertAlmostEqual(normalized[0].log_probability, math.log(0.36))

    def test_log_space_does_not_multiply_tiny_probabilities(self):
        config = replace(self.config, forbidden_ids=(3,), min_tokens=3)
        model = lambda prefix: (-math.inf, -math.inf, -1000.0, 0.0, -math.inf)
        result = greedy_search(model, config)
        self.assertEqual(result.log_probability, -3000.0)
        self.assertTrue(math.isfinite(result.score))

    def test_dead_prefixes_are_dropped_without_hiding_finished_paths(self):
        def model(prefix):
            return logs((0, 0.5, 0.5, 0, 0)) if len(prefix) == 1 else logs((1, 0, 0, 0, 0))
        self.assertEqual(beam_search(model, self.config)[0].token_ids, (1,))

    def test_no_allowed_path_is_explicit_error(self):
        model = lambda prefix: logs((1, 0, 0, 0, 0))
        for decoder in (greedy_search, beam_search):
            with self.assertRaisesRegex(ValueError, "No allowed finite"):
                decoder(model, self.config)

    def test_invalid_config(self):
        cases = ({"vocab_size": 0}, {"vocab_size": True}, {"bos_id": 1},
                 {"eos_id": 5}, {"bos_id": -1}, {"max_new_tokens": 0},
                 {"min_tokens": -1}, {"min_tokens": 4}, {"min_tokens": True},
                 {"length_penalty": float("nan")}, {"length_penalty": -1},
                 {"length_penalty": float("inf")}, {"length_penalty": True},
                 {"forbidden_ids": (1,)}, {"forbidden_ids": (5,)})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(self.config, **kwargs)

    def test_invalid_beam_size(self):
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                beam_search(synthetic_log_probs, self.config, beam_size=size)

    def test_invalid_model_scores(self):
        cases = ((0,), (0, 0, 0, 0, 0), (-math.inf,) * 5,
                 (float("nan"), 0, 0, 0, 0), (math.inf, 0, 0, 0, 0),
                 (True, 0, 0, 0, 0), ("0", 0, 0, 0, 0))
        for values in cases:
            for decoder in (greedy_search, beam_search):
                with self.subTest(values=values, decoder=decoder), self.assertRaises(ValueError):
                    decoder(lambda prefix: values, self.config)

    def test_callback_failure_propagates(self):
        def broken(prefix):
            raise RuntimeError("model failed")
        for decoder in (greedy_search, beam_search):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                decoder(broken, self.config)

    def test_extreme_length_penalty_does_not_overflow(self):
        result = greedy_search(synthetic_log_probs, replace(self.config, length_penalty=1e308))
        self.assertTrue(math.isfinite(result.score))
        self.assertEqual(result.token_ids, (2, 3, 1))

    def test_accumulated_log_probability_overflow_is_explicit(self):
        model = lambda prefix: (-math.inf, -math.inf, -1e308, 0, -math.inf)
        config = replace(self.config, forbidden_ids=(3,))
        with self.assertRaisesRegex(ValueError, "floating-point range"):
            greedy_search(model, config)

    def test_live_beam_bounds_callback_calls(self):
        calls = []
        def model(prefix):
            calls.append(prefix)
            return logs((0, 0, 0.4, 0.3, 0.3))
        result = beam_search(model, self.config, beam_size=2)
        self.assertEqual(len(calls), 1 + 2 * (self.config.max_new_tokens - 1))
        self.assertEqual(len(result), 2)

    def test_width_one_is_not_claimed_to_equal_greedy(self):
        def model(prefix):
            return logs((0, 0.4, 0.6, 0, 0)) if len(prefix) == 1 else logs((0, 0.5, 0.5, 0, 0))
        self.assertEqual(greedy_search(model, self.config).token_ids, (2, 1))
        self.assertEqual(beam_search(model, self.config, beam_size=1)[0].token_ids, (1,))

    def test_cli_is_reproducible_valid_json(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-m", "captioning.demo"], cwd=root,
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), json.loads(json.dumps(run_demo())))
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
