"""Exercise bounded prefix caches with long, branching synthetic schedules."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .dataset import load_dataset
from .spatial import SpatialCaptionRNN


def branching_schedule(length=12):
    if type(length) is not int or length < 2: raise ValueError('length must be at least two')
    red = (0,) + tuple(2 if i % 2 == 0 else 5 for i in range(length))
    green = (0,) + tuple(3 if i % 2 == 0 else 5 for i in range(length))
    prefixes = []
    for size in range(1, len(red) + 1):
        prefixes.extend((red[:size], green[:size]))
    return tuple(prefixes + [red, green, red[:6], green[:6]])


def pressure_probe(model, features, *, capacities=(1, 8, 64), length=12):
    if not isinstance(model, SpatialCaptionRNN): raise ValueError('Expected a spatial model')
    if (type(capacities) is not tuple or not capacities
            or any(type(n) is not int or n < 1 for n in capacities)
            or len(set(capacities)) != len(capacities)):
        raise ValueError('capacities must be unique positive integers')
    schedule = branching_schedule(length)
    rows = {}
    for capacity in capacities:
        stats = {}
        decoder = model.cached_decoder(features, max_entries=capacity, stats=stats)
        for prefix in schedule:
            np.testing.assert_array_equal(decoder(prefix), model.next_log_probs(features, prefix))
        rows[str(capacity)] = stats
    return {'prefix_length': length + 1, 'requests': len(schedule),
            'capacities': list(capacities), 'results': rows,
            'outputs_equivalent': True,
            'scope': 'Deterministic synthetic prefix pressure; not production traffic'}


def byte_pressure_probe(model, features, *, byte_budgets=(128, 1024, 8192), length=12):
    if not isinstance(model, SpatialCaptionRNN): raise ValueError('Expected a spatial model')
    if (type(byte_budgets) is not tuple or not byte_budgets
            or any(type(n) is not int or n < 1 for n in byte_budgets)
            or len(set(byte_budgets)) != len(byte_budgets)):
        raise ValueError('byte_budgets must be unique positive integers')
    schedule=branching_schedule(length);rows={}
    for budget in byte_budgets:
        stats={};decoder=model.cached_decoder(features,max_entries=100000,max_bytes=budget,stats=stats)
        for prefix in schedule:
            np.testing.assert_array_equal(decoder(prefix),model.next_log_probs(features,prefix))
        rows[str(budget)]=stats
    return {'prefix_length':length+1,'requests':len(schedule),'byte_budgets':list(byte_budgets),
            'results':rows,'outputs_equivalent':True,
            'scope':'Synthetic state-byte pressure; excludes Python container overhead'}


def probe_checkpoint(checkpoint, manifest, **kwargs):
    checkpoint = Path(checkpoint); raw = checkpoint.read_bytes()
    model = SpatialCaptionRNN.load(checkpoint)
    features = load_dataset(manifest).partition('test')[0][0]
    return {**pressure_probe(model, features, **kwargs),
            'checkpoint_sha256': hashlib.sha256(raw).hexdigest()}


def probe_checkpoint_bytes(checkpoint, manifest, **kwargs):
    checkpoint=Path(checkpoint);raw=checkpoint.read_bytes();model=SpatialCaptionRNN.load(checkpoint)
    features=load_dataset(manifest).partition('test')[0][0]
    return {**byte_pressure_probe(model,features,**kwargs),
            'checkpoint_sha256':hashlib.sha256(raw).hexdigest()}


def _capacities(value):
    try: parsed = tuple(int(item) for item in value.split(','))
    except ValueError as error: raise argparse.ArgumentTypeError('use comma-separated integers') from error
    if not parsed or any(n < 1 for n in parsed) or len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError('capacities must be unique positive integers')
    return parsed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--manifest',required=True)
    parser.add_argument('--capacities',type=_capacities,default=(1,8,64));parser.add_argument('--length',type=int,default=12)
    parser.add_argument('--byte-budgets',type=_capacities)
    args=parser.parse_args()
    report=(probe_checkpoint_bytes(args.checkpoint,args.manifest,byte_budgets=args.byte_budgets,length=args.length)
            if args.byte_budgets else probe_checkpoint(args.checkpoint,args.manifest,capacities=args.capacities,length=args.length))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
