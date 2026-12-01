"""Authored synthetic scores, not predictions from a trained captioning model."""
from dataclasses import asdict
import json
import math

from .search import SearchConfig, beam_search, greedy_search

VOCABULARY = ("<bos>", "<eos>", "a", "dog", "cat")


def synthetic_log_probs(prefix):
    # Greedy selects 'a', then an uncertain continuation. Beam retains 'dog'.
    if len(prefix) == 1:
        probabilities = (0.0, 0.0, 0.6, 0.4, 0.0)
    elif prefix[-1] == 2:
        probabilities = (0.0, 0.05, 0.0, 0.5, 0.45)
    else:
        probabilities = (0.0, 1.0, 0.0, 0.0, 0.0)
    return tuple(math.log(p) if p else -math.inf for p in probabilities)


def run_demo():
    config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=3)

    def record(hypothesis):
        return {**asdict(hypothesis), "caption": " ".join(
            VOCABULARY[i] for i in hypothesis.token_ids if i != config.eos_id)}

    return {"data": "authored synthetic conditional probabilities; no images or trained model",
            "greedy": record(greedy_search(synthetic_log_probs, config)),
            "beam": [record(h) for h in beam_search(synthetic_log_probs, config, beam_size=2)]}


def main():
    print(json.dumps(run_demo(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
