"""Measure peak process RSS while consuming synthetic caption requests on Linux."""
import argparse
import hashlib
import json
import resource
import sys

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
    for result in iter_decode(model, rows, workers=workers, max_pending=max_pending):
        receipt.update(json.dumps(result, sort_keys=True).encode() + b'\n')
    return {'requests': requests, 'workers': workers, 'max_pending': max_pending,
            'peak_before_kib': before,
            'peak_after_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'result_digest': receipt.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--requests', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-pending', type=int, default=4)
    args = parser.parse_args()
    features, _ = load_dataset(args.manifest).partition('test')
    report = probe(SpatialCaptionRNN.load(args.checkpoint), features,
                   requests=args.requests, workers=args.workers, max_pending=args.max_pending)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
