"""Time cached spatial decoding after checkpoint and dataset loading."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .dataset import load_dataset
from .evaluation import compare
from .spatial import SpatialCaptionRNN


def _prediction_receipt(report):
    return tuple((mode, tuple(row[mode]['token_ids']), row[mode]['score'], row[mode]['ended'])
                 for row in report['records'] for mode in ('greedy', 'beam'))


def benchmark_loaded(model, dataset, *, beam_sizes=(1, 3, 5), repeats=9,
                     warmups=2, max_new_tokens=8, clock=perf_counter_ns):
    if not isinstance(model, SpatialCaptionRNN):
        raise ValueError('In-memory cache timing requires a spatial model')
    if (type(beam_sizes) is not tuple or not beam_sizes
            or any(type(width) is not int or width < 1 for width in beam_sizes)
            or len(set(beam_sizes)) != len(beam_sizes)):
        raise ValueError('beam_sizes must be unique positive integers')
    if type(repeats) is not int or repeats < 1: raise ValueError('repeats must be positive')
    if type(warmups) is not int or warmups < 0: raise ValueError('warmups must be nonnegative')

    widths = {}
    for width in beam_sizes:
        def timed(cache):
            started = clock()
            report = compare(model, dataset, beam_size=width,
                             max_new_tokens=max_new_tokens, cache_spatial=cache)
            return report, (clock() - started) / 1_000_000

        for warm in range(warmups):
            for cache in ((False, True) if warm % 2 == 0 else (True, False)):
                timed(cache)
        samples = {'uncached': [], 'cached': []}
        receipts = {}
        for lap in range(repeats):
            # The little timing seesaw keeps either mode from owning first place.
            for cache in ((False, True) if lap % 2 == 0 else (True, False)):
                report, elapsed = timed(cache)
                label = 'cached' if cache else 'uncached'
                samples[label].append(elapsed)
                receipts[label] = _prediction_receipt(report)
        if receipts['uncached'] != receipts['cached']:
            raise AssertionError(f'Predictions differ at beam width {width}')
        old, new = median(samples['uncached']), median(samples['cached'])
        widths[str(width)] = {'samples': samples,
                              'median': {'uncached': old, 'cached': new},
                              'median_speedup': old / new if new else None,
                              'predictions_equivalent': True}
    return {'repeats': repeats, 'warmups': warmups, 'beam_sizes': list(beam_sizes),
            'max_new_tokens': max_new_tokens, 'unit': 'milliseconds',
            'records': len(dataset.partition('test')[0]), 'widths': widths,
            'scope': 'Warm in-process synthetic timing; not a production service benchmark'}


def benchmark_checkpoint(checkpoint, manifest, **kwargs):
    checkpoint = Path(checkpoint)
    raw = checkpoint.read_bytes()
    report = benchmark_loaded(SpatialCaptionRNN.load(checkpoint), load_dataset(manifest), **kwargs)
    return {**report, 'checkpoint_sha256': hashlib.sha256(raw).hexdigest()}


def _widths(value):
    try: parsed = tuple(int(item) for item in value.split(','))
    except ValueError as error: raise argparse.ArgumentTypeError('use comma-separated integers') from error
    if not parsed or any(width < 1 for width in parsed) or len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError('beam widths must be unique positive integers')
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True); parser.add_argument('--manifest', required=True)
    parser.add_argument('--beam-sizes', type=_widths, default=(1, 3, 5))
    parser.add_argument('--repeats', type=int, default=9); parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(benchmark_checkpoint(args.checkpoint, args.manifest,
          beam_sizes=args.beam_sizes, repeats=args.repeats, warmups=args.warmups,
          max_new_tokens=args.max_new_tokens), indent=2, allow_nan=False))


if __name__ == '__main__': main()
