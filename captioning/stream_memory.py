"""Measure peak process RSS while consuming synthetic caption requests on Linux."""
import argparse
import numpy as np
from copy import copy
import hashlib
import json
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

from .concurrent import iter_decode
from .dataset import load_dataset
from .spatial import SpatialCaptionRNN


def probe(model, features, *, requests, workers, max_pending):
    if type(requests) is not int or requests < 1 or len(features) == 0:
        raise ValueError('Provide a positive request count and at least one feature row')
    if sys.platform != 'linux':
        raise RuntimeError('This RSS probe reports Linux ru_maxrss in KiB')
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = hashlib.sha256()
    rows = (features[index % len(features)] for index in range(requests))
    started = perf_counter_ns()
    latencies = []
    decode_times = []
    for result in iter_decode(model, rows, workers=workers, max_pending=max_pending,
                              on_latency_ns=latencies.append, on_decode_ns=decode_times.append):
        receipt.update(json.dumps(result, sort_keys=True).encode() + b'\n')
    elapsed = (perf_counter_ns() - started) / 1_000_000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    fixture_receipt = hashlib.sha256()
    for index in range(min(requests, len(features))):
        row = np.asarray(features[index], dtype='<f8')
        fixture_receipt.update(str(row.shape).encode('ascii') + b':' + row.tobytes())
    latencies.sort()
    return {'requests': requests, 'workers': workers, 'max_pending': max_pending,
            'fixture_rows_used': min(requests, len(features)),
            'elapsed_ms': elapsed,
            'requests_per_second': requests * 1000 / elapsed,
            'median_request_ms': median(latencies) / 1_000_000,
            'median_decode_ms': median(decode_times) / 1_000_000,
            'p95_request_ms': latencies[(95 * len(latencies) + 99) // 100 - 1] / 1_000_000,
            'peak_before_kib': before,
            'peak_after_kib': peak,
            'fixture_digest': fixture_receipt.hexdigest(),
            'result_digest': receipt.hexdigest()}


def run_probe_process(args):
    command = [sys.executable, '-m', 'captioning.stream_memory',
               '--checkpoint', args.checkpoint, '--manifest', args.manifest,
               '--requests', str(args.requests), '--workers', str(args.workers),
               '--max-pending', str(args.max_pending)]
    if getattr(args, 'fixture_rows', None) is not None:
        command.extend(['--fixture-rows', str(args.fixture_rows)])
    if getattr(args, 'fixture_offset', 0):
        command.extend(['--fixture-offset', str(args.fixture_offset)])
    return json.loads(subprocess.check_output(command, text=True))


def repeat_probe(args):
    return summarize([run_probe_process(args) for _ in range(args.repetitions)])


def summarize(runs):
    if len({run['fixture_digest'] for run in runs}) != 1:
        raise RuntimeError('Fresh process runs used different fixtures')
    if len({run['result_digest'] for run in runs}) != 1:
        raise RuntimeError('Fresh process runs produced different result digests')
    peaks = [run['peak_after_kib'] for run in runs]
    times = [run['elapsed_ms'] for run in runs]
    rates = [run['requests_per_second'] for run in runs]
    request_p95 = [run['p95_request_ms'] for run in runs]
    decode_medians = [run['median_decode_ms'] for run in runs]
    return {'runs': runs, 'peak_range_kib': [min(peaks), max(peaks)],
            'throughput_range_rps': [min(rates), max(rates)],
            'median_throughput_rps': median(rates),
            'request_p95_range_ms': [min(request_p95), max(request_p95)],
            'median_request_p95_ms': median(request_p95),
            'median_decode_ms': median(decode_medians),
            'decode_median_range_ms': [min(decode_medians), max(decode_medians)],
            'elapsed_range_ms': [min(times), max(times)], 'median_elapsed_ms': median(times),
            'median_peak_kib': median(peaks)}


def compare_windows(args, windows, *, setting_name='max_pending'):
    settings = {}
    for size in windows:
        setting = copy(args)
        setattr(setting, setting_name, size)
        settings[str(size)] = setting
    samples = {key: [] for key in settings}
    keys = list(settings)
    order = []
    for index in range(args.repetitions):
        # Alternate which depth goes first when there are two settings.
        round_keys = keys[index % len(keys):] + keys[:index % len(keys)]
        for key in round_keys:
            samples[key].append(run_probe_process(settings[key]))
            order.append(int(key))
    reports = {key: summarize(runs) for key, runs in samples.items()}
    digests = {report['runs'][0]['result_digest'] for report in reports.values()}
    if len({report['runs'][0]['fixture_digest'] for report in reports.values()}) != 1:
        raise RuntimeError('Benchmark settings used different fixtures')
    if len(digests) != 1:
        raise RuntimeError('Benchmark settings produced different result digests')
    return {'result_digest': digests.pop(), 'execution_order': order, 'windows': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--requests', type=int, default=1000)
    parser.add_argument('--fixture-rows', type=int)
    parser.add_argument('--fixture-offset', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-pending', type=int, default=4)
    parser.add_argument('--repetitions', type=int, default=1)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare-windows', type=int, nargs='+')
    comparison.add_argument('--compare-workers', type=int, nargs='+')
    args = parser.parse_args()
    if args.fixture_offset < 0:
        parser.error('--fixture-offset must be nonnegative')
    if args.fixture_rows is not None and args.fixture_rows < 1:
        parser.error('--fixture-rows must be positive')
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    sizes = args.compare_windows or args.compare_workers
    if sizes:
        if min(sizes) < 1 or len(set(sizes)) != len(sizes):
            parser.error('Comparison requires positive, distinct settings')
        setting = 'workers' if args.compare_workers else 'max_pending'
        report = compare_windows(args, sizes, setting_name=setting)
        if args.compare_workers:
            report['worker_counts'] = report.pop('windows')
        print(json.dumps(report, indent=2))
        return
    if args.repetitions > 1:
        print(json.dumps(repeat_probe(args), indent=2))
        return
    features, _ = load_dataset(args.manifest).partition('test')
    if args.fixture_offset >= len(features):
        parser.error('--fixture-offset is outside the test split')
    features = features[args.fixture_offset:]
    if args.fixture_rows is not None:
        if args.fixture_rows > len(features):
            parser.error('--fixture-rows exceeds the test split')
        features = features[:args.fixture_rows]
    report = probe(SpatialCaptionRNN.load(args.checkpoint), features,
                   requests=args.requests, workers=args.workers, max_pending=args.max_pending)
    report['fixture_offset'] = args.fixture_offset
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
