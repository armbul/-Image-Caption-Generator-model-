"""Paired spatial-attention smoke comparison on an explicit local dataset."""
import argparse
import json
from pathlib import Path
import numpy as np

from .dataset import load_dataset, train_dataset
from .spatial import SpatialCaptionRNN


def run(manifest, output, *, epochs=300, seed=7):
    dataset = load_dataset(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reports = {mode: train_dataset(manifest, output / mode, epochs=epochs, seed=seed, architecture=mode)
               for mode in ('uniform', 'spatial')}
    if any(r['provenance'] != dataset.provenance for r in reports.values()):
        raise ValueError('Dataset provenance changed during comparison')
    initial = [SpatialCaptionRNN(seed=seed, attention_mode=mode) for mode in ('uniform', 'learned')]
    matched = all(np.array_equal(initial[0].params[k], initial[1].params[k]) for k in initial[0].params)
    learned = SpatialCaptionRNN.load(output / 'spatial' / 'model.npz')
    x, y = dataset.partition('test')
    # Teacher-forced trace: row 0 predicts the color, row 1 square, row 2 EOS.
    trace = learned.attention_for_prefix(x[0], y[0][:-1]).reshape(-1, 4, 4)
    report = {'scope': 'One-seed paired smoke comparison; inspect declared provenance; no benchmark or generalization claim',
              'provenance': dataset.provenance, 'seed': seed, 'epochs': epochs,
              'matched_initial_parameters': matched, 'models': reports,
              'attention_trace': {'test_record_index': 0, 'consumed_prefix': y[0][:-1],
                                  'teacher_forced': True, 'weights': trace.tolist()}}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output, epochs=args.epochs, seed=args.seed), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
