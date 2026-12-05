import unittest
import numpy as np
from captioning.evaluation import repetition,compare
from captioning.dataset import load_dataset
from captioning.model import CaptionRNN
from captioning.demo import synthetic_log_probs
from pathlib import Path

class EvaluationTests(unittest.TestCase):
    def test_repetition_counts_exclude_eos(self):
        self.assertEqual(repetition((2,2,2,1)),{'content_tokens':3,'repeated_unigrams':2,'repeated_bigrams':1})
        self.assertEqual(repetition((1,))['content_tokens'],0)
    def test_known_greedy_beam_case_and_calls(self):
        class Tiny:
            provenance={}
            def partition(self,split):return [None],[(0,3,1)]
        class Oracle:
            def next_log_probs(self,features,prefix):return synthetic_log_probs(prefix)+(float("-inf"),)
        r=compare(Oracle(),Tiny(),max_new_tokens=3,beam_size=2)
        self.assertEqual(r['changed_predictions'],1)
        self.assertEqual(r['metrics']['greedy']['exact_matches'],0)
        self.assertEqual(r['metrics']['beam']['exact_matches'],1)
        self.assertEqual(r['metrics']['greedy']['model_calls'],3)
    def test_cap_reports_truncation_without_changing_weights(self):
        d=load_dataset(Path(__file__).resolve().parents[1]/'examples/rgb_dataset/manifest.json')
        m=CaptionRNN();before={k:v.copy() for k,v in m.params.items()}
        r=compare(m,d,max_new_tokens=1)
        self.assertEqual(r['metrics']['greedy']['records'],3)
        for mode in ('greedy','beam'):
            self.assertEqual(r['metrics'][mode]['completed']+r['metrics'][mode]['truncated'],3)
        for k in before:np.testing.assert_array_equal(before[k],m.params[k])
