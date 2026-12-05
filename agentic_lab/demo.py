"""Plan -> execute -> critique -> repair -> verify, with an intentionally short first decode."""
import argparse
import json
from pathlib import Path
import tempfile
import os
from .runtime import Runtime, Step, Tool
from captioning.dataset import load_dataset
from captioning.model import CaptionRNN
from captioning.evaluation import evaluate_checkpoint


def run(manifest, output, *, slice_calls=None):
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=True)
    manifest=Path(manifest).resolve(); dataset=load_dataset(manifest)
    def train(args, inputs, key):
        model=CaptionRNN(seed=7);x,y=dataset.partition('train');model.fit(x,y,epochs=100)
        fd,tmp=tempfile.mkstemp(dir=root,suffix='.npz');os.close(fd)
        try: model.save(tmp);os.replace(tmp,root/'model.npz')
        finally:
            if Path(tmp).exists():Path(tmp).unlink()
        import hashlib
        return {'checkpoint_sha256':hashlib.sha256((root/'model.npz').read_bytes()).hexdigest()}
    def evaluate(args, inputs, key):
        report=evaluate_checkpoint(root/'model.npz',manifest,max_new_tokens=args['cap'])
        expected=inputs['train']['checkpoint_sha256']
        if report['checkpoint_sha256']!=expected:raise ValueError('Checkpoint changed')
        if report['provenance']!=dataset.provenance:raise ValueError('Dataset changed')
        return {'checkpoint_sha256':expected,'metrics':report['metrics'],'cap':args['cap']}
    def critic(args, inputs, key):
        noodles=inputs['short']['metrics']
        return {'needs_repair':any(m['truncated'] for m in noodles.values()),'reason':'Expand cap if either decoder is truncated'}
    def final(args, inputs, key):
        result=inputs['repair'] if inputs['repair'] is not None else inputs['short']
        if any(m['truncated'] for m in result['metrics'].values()):raise ValueError('Incomplete evaluation')
        return {'verified_complete':True,'metrics':result['metrics'],'checkpoint_sha256':result['checkpoint_sha256']}
    steps=[Step('train','train',args={'manifest':str(manifest),'provenance':dataset.provenance,'output':str(root)}),
           Step('short','evaluate',('train',),{'cap':2}),Step('critic','critic',('short',)),
           Step('repair','evaluate',('train','critic'),{'cap':8},when=('critic','needs_repair')),
           Step('final','final',('short','repair'))]
    registry={'train':Tool(train),'evaluate':Tool(evaluate),'critic':Tool(critic),'final':Tool(final)}
    result=Runtime(root/'run.sqlite',steps,registry,budget=8).advance(max_calls=slice_calls)
    (root/'status.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--slice-calls',type=int)
    a=p.parse_args();print(json.dumps(run(a.manifest,a.output,slice_calls=a.slice_calls),indent=2,allow_nan=False))
if __name__=='__main__':main()
