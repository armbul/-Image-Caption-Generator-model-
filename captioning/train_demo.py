"""CPU smoke training on authored synthetic RGB squares, not a benchmark."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import numpy as np

from .model import CaptionRNN, VOCABULARY, image_features
from .search import SearchConfig, greedy_search, beam_search


def synthetic_squares(intensities):
    images, captions = [], []
    for color in range(3):
        for intensity in intensities:
            image = np.zeros((8, 8, 3))
            image[2:6, 2:6, color] = intensity
            images.append(image_features(image))
            captions.append((0, color + 2, 5, 1))
    return np.array(images), captions


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train_x, train_y = synthetic_squares((0.7, 1.0))
    check_x, check_y = synthetic_squares((0.85,))
    model = CaptionRNN(seed=7)
    initial_loss = model.loss_and_gradients(train_x, train_y)[0]
    model.fit(train_x, train_y)
    final_loss = model.loss_and_gradients(train_x, train_y)[0]
    model.save(output / 'model.npz')
    restored = CaptionRNN.load(output / 'model.npz')
    config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=4)
    examples = []
    exact = 0
    parity = True
    for features, expected in zip(check_x, check_y):
        callback = lambda prefix: restored.next_log_probs(features, prefix)
        greedy = greedy_search(callback, config)
        beam = beam_search(callback, config, beam_size=3)[0]
        exact += greedy.token_ids == expected[1:]
        parity = parity and np.array_equal(model.next_log_probs(features, (0,)), callback((0,)))
        examples.append({'expected_ids': expected[1:], 'greedy': asdict(greedy), 'beam': asdict(beam),
                         'caption': ' '.join(VOCABULARY[i] for i in greedy.token_ids if i != 1)})
    report = {'data': 'authored synthetic 8x8 RGB squares; MIT; no external data',
              'seed': 7, 'epochs': 300, 'learning_rate': 0.02,
              'training_records': 6, 'check_records': 3,
              'train_intensities': [0.7, 1.0], 'check_intensity': 0.85,
              'initial_training_token_nll': initial_loss, 'final_training_token_nll': final_loss,
              'greedy_exact_matches': int(exact), 'checkpoint_log_probs_identical': bool(parity),
              'examples': examples,
              'scope': 'Deterministic interpolation smoke check, not an independent caption benchmark'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New output directory; existing paths are rejected')
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
