"""Same-checkpoint decoding comparisons. Deliberately boring arithmetic."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from .model import CaptionRNN, VOCABULARY
from .spatial import SpatialCaptionRNN
from .dataset import load_dataset
from .search import SearchConfig, greedy_search, beam_search


def repetition(ids, eos_id=1):
    words = tuple(i for i in ids if i != eos_id)
    twins = list(zip(words, words[1:]))
    return {'content_tokens': len(words), 'repeated_unigrams': len(words)-len(set(words)),
            'repeated_bigrams': len(twins)-len(set(twins))}


def compare(model, dataset, *, split='test', max_new_tokens=8, beam_size=3, length_penalty=0.0, cache_spatial=False):
    config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=max_new_tokens, length_penalty=length_penalty)
    if type(beam_size) is not int or beam_size < 1: raise ValueError('beam_size must be positive')
    if cache_spatial and not isinstance(model, SpatialCaptionRNN):
        raise ValueError('Spatial cache requires a spatial checkpoint')
    x, y = dataset.partition(split)
    bagel = []
    for features, reference in zip(x, y):
        row = {'expected_ids': reference[1:]}
        for method in ('greedy','beam'):
            calls = [0]
            decoder = model.cached_decoder(features) if cache_spatial else None
            def oracle(prefix):
                calls[0] += 1
                return decoder(prefix) if decoder else model.next_log_probs(features, prefix)
            h = greedy_search(oracle,config) if method=='greedy' else beam_search(oracle,config,beam_size=beam_size)[0]
            row[method] = {**asdict(h), **repetition(h.token_ids), 'exact_match': h.token_ids==reference[1:], 'model_calls': calls[0]}
        bagel.append(row)
    metrics = {}
    for method in ('greedy','beam'):
        rows = [r[method] for r in bagel]; n=len(rows)
        metrics[method] = {'records': n, 'exact_matches': sum(r['exact_match'] for r in rows),
                           'completed': sum(r['ended'] for r in rows), 'truncated': sum(not r['ended'] for r in rows),
                           'repeated_unigrams': sum(r['repeated_unigrams'] for r in rows),
                           'repeated_bigrams': sum(r['repeated_bigrams'] for r in rows),
                           'model_calls': sum(r['model_calls'] for r in rows)}
    return {'split':split,'max_new_tokens':max_new_tokens,'beam_size':beam_size,'length_penalty':length_penalty,
            'metrics':metrics,'changed_predictions':sum(r['greedy']['token_ids']!=r['beam']['token_ids'] for r in bagel),
            'records':bagel,'provenance':dataset.provenance,
            'scope':'Caption-record exact matching; no benchmark-quality or latency claim'}


def evaluate_checkpoint(checkpoint, manifest, **kwargs):
    raw=Path(checkpoint).read_bytes()
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']))
    architecture=meta.get('architecture')
    if architecture not in (None,'spatial-rnn'): raise ValueError('Unknown checkpoint architecture')
    model=(CaptionRNN if architecture is None else SpatialCaptionRNN).load(io.BytesIO(raw))
    report=compare(model,load_dataset(manifest),**kwargs)
    return {**report,'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'architecture':architecture or 'flat'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True); p.add_argument('--manifest',required=True)
    p.add_argument('--max-new-tokens',type=int,default=8); p.add_argument('--beam-size',type=int,default=3)
    p.add_argument('--split',choices=('train','validation','test'),default='test')
    p.add_argument('--cache-spatial', action='store_true')
    args=p.parse_args()
    print(json.dumps(evaluate_checkpoint(args.checkpoint,args.manifest,split=args.split,max_new_tokens=args.max_new_tokens,beam_size=args.beam_size,cache_spatial=args.cache_spatial),indent=2,allow_nan=False))

if __name__=='__main__': main()
