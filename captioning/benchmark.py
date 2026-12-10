"""Repeated, order-balanced timing for the spatial prefix cache."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .dataset import load_dataset
from .evaluation import evaluate_checkpoint


def _predictions(report):
    return [[row[mode][field] for field in ('token_ids', 'score', 'ended')]
            for row in report['records'] for mode in ('greedy', 'beam')]


def benchmark_checkpoint(checkpoint, manifest, *, repeats=7, warmups=2,
                         beam_size=3, max_new_tokens=8, clock=perf_counter_ns):
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    if type(warmups) is not int or warmups < 0:
        raise ValueError('warmups must be nonnegative')
    checkpoint, manifest = Path(checkpoint), Path(manifest)
    kwargs = dict(beam_size=beam_size, max_new_tokens=max_new_tokens)

    def timed(cache):
        start = clock()
        report = evaluate_checkpoint(checkpoint, manifest, cache_spatial=cache, **kwargs)
        return report, clock() - start

    for warm in range(warmups):
        for cache in ((False, True) if warm % 2 == 0 else (True, False)):
            timed(cache)
    samples = {'uncached': [], 'cached': []}
    references = {}
    for lap in range(repeats):
        for cache in ((False, True) if lap % 2 == 0 else (True, False)):
            report, elapsed = timed(cache)
            label = 'cached' if cache else 'uncached'
            samples[label].append(elapsed / 1_000_000)
            references[label] = report
    same = _predictions(references['uncached']) == _predictions(references['cached'])
    if not same:
        raise AssertionError('Cached and uncached predictions differ')
    uncached, cached = median(samples['uncached']), median(samples['cached'])
    return {
        'repeats': repeats, 'warmups': warmups, 'beam_size': beam_size,
        'max_new_tokens': max_new_tokens, 'unit': 'milliseconds',
        'samples': samples,
        'median': {'uncached': uncached, 'cached': cached},
        'median_speedup': uncached / cached if cached else None,
        'predictions_equivalent': same,
        'records': len(references['cached']['records']),
        'checkpoint_sha256': references['cached']['checkpoint_sha256'],
        'scope': 'Wall-clock smoke measurement on one process and a synthetic fixture; not a service benchmark',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--beam-size', type=int, default=3)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(benchmark_checkpoint(args.checkpoint, args.manifest,
          repeats=args.repeats, warmups=args.warmups, beam_size=args.beam_size,
          max_new_tokens=args.max_new_tokens), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
