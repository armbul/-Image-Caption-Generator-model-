"""Concurrent spatial decoding with one bounded prefix cache per request."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from itertools import islice
from time import perf_counter_ns
import numpy as np

from .dataset import load_dataset
from .model import VOCABULARY
from .search import SearchConfig, beam_search, greedy_search
from .spatial import SpatialCaptionRNN


def decode_one(model, features, *, beam_size=3, max_new_tokens=8,
               max_entries=128, max_bytes=None):
    """Decode one image. The cache closure and its counters never leave this call."""
    if not isinstance(model, SpatialCaptionRNN):
        raise ValueError('Concurrent decoding requires a spatial model')
    stats = {}
    decoder = model.cached_decoder(features, max_entries=max_entries,
                                   max_bytes=max_bytes, stats=stats)
    config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=max_new_tokens)
    greedy = greedy_search(decoder, config)
    beam = beam_search(decoder, config, beam_size=beam_size)[0]
    return {'greedy': asdict(greedy), 'beam': asdict(beam), 'cache': stats}


def iter_decode(model, feature_rows, *, workers=4, max_pending=None, on_latency_ns=None,
                on_decode_ns=None, **decode_options):
    """Yield ordered predictions with a bounded window of submitted requests."""
    if not isinstance(model, SpatialCaptionRNN):
        raise ValueError('Concurrent decoding requires a spatial model')
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if max_pending is None:
        max_pending = workers
    if type(max_pending) is not int or max_pending < 1:
        raise ValueError('max_pending must be a positive integer')
    rows = iter(feature_rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def timed_decode(features):
            started = perf_counter_ns()
            result = decode_one(model, features, **decode_options)
            return result, perf_counter_ns() - started

        def submit(row):
            # Some input streams refill the same NumPy buffer on every pull.
            started = perf_counter_ns() if on_latency_ns is not None else 0
            features = np.array(row, copy=True)
            future = (pool.submit(timed_decode, features) if on_decode_ns is not None
                      else pool.submit(decode_one, model, features, **decode_options))
            return future, started
        pending = deque()
        try:
            for row in islice(rows, max_pending):
                pending.append(submit(row))
            while pending:
                future, started = pending.popleft()
                result = future.result()
                if on_latency_ns is not None:
                    on_latency_ns(perf_counter_ns() - started)
                if on_decode_ns is not None:
                    result, elapsed = result
                    on_decode_ns(elapsed)
                yield result
                for row in islice(rows, 1):
                    pending.append(submit(row))
        finally:
            for future, _ in pending:
                future.cancel()


def decode_many(model, feature_rows, *, workers=4, **decode_options):
    results = list(iter_decode(model, feature_rows, workers=workers, **decode_options))
    if not results:
        raise ValueError('At least one feature row is required')
    return results


def _receipt(rows):
    return tuple((mode, tuple(row[mode]['token_ids']), row[mode]['score'], row[mode]['ended'])
                 for row in rows for mode in ('greedy', 'beam'))


def check_concurrency(model, feature_rows, *, workers=4, **decode_options):
    rows = tuple(feature_rows)
    started = perf_counter_ns()
    serial = decode_many(model, rows, workers=1, **decode_options)
    serial_ms = (perf_counter_ns() - started) / 1_000_000
    started = perf_counter_ns()
    concurrent = decode_many(model, rows, workers=workers, **decode_options)
    concurrent_ms = (perf_counter_ns() - started) / 1_000_000
    if _receipt(serial) != _receipt(concurrent):
        raise AssertionError('Concurrent predictions differ from serial predictions')
    return {'requests': len(rows), 'workers': workers, 'predictions_equivalent': True,
            'serial_ms': serial_ms, 'concurrent_ms': concurrent_ms,
            'cache': {'max_peak_entries': max(r['cache']['peak_entries'] for r in concurrent),
                      'max_peak_bytes': max(r['cache']['peak_bytes'] for r in concurrent),
                      'image_encodes': sum(r['cache']['image_encodes'] for r in concurrent)},
            'scope': 'One local synthetic run; timings are not a throughput benchmark'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--requests', type=int, default=24)
    parser.add_argument('--beam-size', type=int, default=3)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--max-entries', type=int, default=128)
    parser.add_argument('--max-bytes', type=int)
    args = parser.parse_args()
    if args.requests < 1: parser.error('--requests must be positive')
    checkpoint = Path(args.checkpoint)
    model = SpatialCaptionRNN.load(checkpoint)
    test, _ = load_dataset(args.manifest).partition('test')
    rows = [test[index % len(test)] for index in range(args.requests)]
    report = check_concurrency(model, rows, workers=args.workers,
                               beam_size=args.beam_size,
                               max_new_tokens=args.max_new_tokens,
                               max_entries=args.max_entries, max_bytes=args.max_bytes)
    report['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__': main()
