# Comparing decoders on one checkpoint

The evaluation command loads a saved flat or spatial model, checks the declared
local dataset, and evaluates greedy and beam search without fitting any weights.
Both see identical records and model parameters. Checkpoint bytes are read once,
hashed and loaded from the same in-memory buffer, avoiding a hash/load mismatch.
Architecture metadata selects the appropriate validated reader.

```bash
python -m agentic_lab.demo --manifest examples/rgb_dataset/manifest.json --output artifacts/agent-run
python -m captioning.evaluation --checkpoint artifacts/agent-run/model.npz --manifest examples/rgb_dataset/manifest.json
```

The first command creates an explicitly synthetic 100-update flat-model checkpoint
as part of the agent example. The second independently compares its decoders.
Python 3.10+, NumPy and the existing optional training setup are required. The
comparison command also accepts `--split`, `--beam-size` and `--max-new-tokens`.
It prints JSON, writes no checkpoint and never updates model parameters.

For each caption record it returns target IDs, generated IDs, original model log
probability, length-adjusted score, EOS completion, content-token count, repeated
unigram/bigram occurrences and model callback count. Aggregate metrics sum these
counts and report changed greedy-versus-beam predictions. EOS is excluded from
content/repetition counts. Repetition means occurrences beyond the first of each
unique token or adjacent pair; overlapping pairs count. For `red red red EOS`,
repeated unigrams are two and repeated bigrams one. These are diagnostics, not
semantic caption quality metrics.

In the recorded three-record synthetic test comparison, greedy and beam each
completed and exactly matched 3/3 captions with zero repetitions and no changed
predictions. Greedy made nine callbacks; width-three beam made 66 at token cap 8.
Beam continues exploring surviving prefixes until the cap under its existing
search policy, even after finding a strong completed caption. Callback counts
are not latency measurements or measures of FLOPs. This example shows no caption
quality benefit from beam search. The agent's initial cap-two comparison truncated
all three records for both methods; raising the cap repaired completion without
changing the checkpoint. See [the report](reports/decoding_comparison.json).

Three new tests check repetition arithmetic, a constructed sequence where beam
finds a different higher-probability path, model call counts, completion accounting,
and unchanged weights. The complete Python suite now has 63 tests, including the
nine runtime tests linked from [Agentic ML Lab](agentic_lab/README.md).

Limitations: exact matching weights each caption record independently rather than
using a standard multiple-reference metric. The vocabulary remains fixed, data
is a tiny generated fixture, and there is no real-image benchmark or measured
latency. There is no statistical test, quality-based beam-width tuning, retraining,
or inference cache in this feature. Keep these diagnostics seperate from actual
caption correctness on representative data. Next add cached spatial prefix states
and benchmark their equivalence before making efficiency claims.
