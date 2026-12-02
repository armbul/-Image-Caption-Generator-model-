# Caption decoding explained

## The problem and current behavior

An autoregressive model assigns a probability to each possible next token given
an image and the tokens already generated. Choosing the highest-probability token
at each step can miss a sequence with a higher overall probability. This package
implements greedy search and a bounded beam search independently of a model.

The implementation consumes a callback, not an image file. A future encoder and
trainable decoder must turn image features and a prefix into the required scores.
The original search demo includes only a synthetic callback. An optional small
trainable RNN now implements this interface for generated RGB squares; see
[the training guide](TRAINING_EXPLAINED.md). Neither example establishes real-image
caption quality.

## Setup and reproduction

Use Python 3.10 or newer from the repository root:

```bash
python -m unittest discover -s tests -p test_search.py -v
python -m captioning.demo
```

Both commands run offline with the standard library. Optional package installation
and the console entry point are documented in the README. There are no weights to
download or data credentials to configure.

## Model interface and data flow

```python
from captioning import SearchConfig, beam_search, greedy_search
from captioning.demo import synthetic_log_probs

config = SearchConfig(
    vocab_size=5, bos_id=0, eos_id=1, max_new_tokens=3,
    min_tokens=0, length_penalty=0.0, forbidden_ids=(),
)
greedy = greedy_search(synthetic_log_probs, config)
alternatives = beam_search(synthetic_log_probs, config, beam_size=2)
print(greedy.token_ids)           # (2, 3, 1)
print(alternatives[0].token_ids)  # (3, 1)
```

The callback receives a tuple of IDs, beginning with BOS. It returns one normalized
natural-log probability per vocabulary ID. For the initial prefix `(0,)`, the demo
returns `(-inf, -inf, log(0.6), log(0.4), -inf)`. Its vocabulary is
`("<bos>", "<eos>", "a", "dog", "cat")`.

Each live prefix becomes a callback call. Scores are validated before constraints
remove BOS, explicitly forbidden IDs, and EOS while the minimum length has not
been met. Each allowed finite score creates a candidate. The decoder accumulates
scores in log space, ranks candidates, and stops expanding a path at EOS.

`Hypothesis` is immutable and has these fields:

| Field | Meaning |
| --- | --- |
| `token_ids` | Generated IDs, excluding BOS and including EOS when present |
| `log_probability` | Sum of the model's original conditional log probabilities |
| `score` | Length-adjusted ranking score |
| `ended` | True exactly when EOS was generated |

`max_new_tokens` counts all generated tokens, including EOS. `min_tokens` is the
minimum number of non-EOS tokens required before EOS can be generated. It can
equal the token cap, in which case a result will be unfinished. A future caller
must check `ended` rather than treating every returned result as a full caption.

## Example output and actual results

The JSON demo includes these values; its full output also includes token IDs and
the synthetic-data disclosure:

| Search | Caption | Sequence probability | Log probability | Ended |
| --- | --- | --- | --- | --- |
| Greedy | `a dog` | 0.30 | -1.203972804325936 | true |
| Beam, width 2, first result | `dog` | 0.40 | -0.916290731874155 | true |
| Beam, width 2, second result | `a dog` | 0.30 | -1.203972804325936 | true |

Greedy takes `a` with probability 0.6, then `dog` with probability 0.5, then
EOS with probability 1.0. The product is 0.3. Beam search also retains the
initial `dog` path with probability 0.4, followed by EOS with probability 1.0.
These figures were reproduced locally on 2026-12-02. They do not establish that
`dog` describes an image better than `a dog`, or that either is an accurate caption.

## Ranking and search decisions

For generated length L and nonnegative exponent alpha, the ranking score is:

```text
score = log_probability / (((5 + L) / 6) ** alpha)
```

L includes EOS and excludes BOS. The default alpha is zero, so ranking uses the
unaltered log probability. Positive alpha can favor longer sequences. The code
calculates the inverse penalty through an exponential with a nonpositive argument
to avoid overflow with large exponents. Extreme exponents can round distinct
ranking scores to zero; use moderate values and inspect original log probabilities.

Constraints do not renormalize scores. For example, suppressing a high-probability
BOS token does not increase the probability of another token. This preserves the
model's original sequence score across different constraints. Input normalization
is checked before filtering using log-sum-exp with absolute tolerance 1e-6.

Greedy search selects one most probable allowed token per step. Since all immediate
candidates have the same length, the length penalty cannot change its token choice.
Exact ties use lexicographic token-ID order, independently of iteration history.

Beam search retains up to B live prefixes and up to B finished sequences, where B
is `beam_size`. Finished sequences are never passed back to the callback. The
implementation continues until no live paths remain or the token cap is reached.
It does not use a probability-only early stopping rule that could be invalid with
length normalization. The returned tuple contains up to B ranked results from
the union of finished and surviving unfinished paths. An unfinished path can rank
above a finished path; the `ended` field makes that distinction explicit.

Keeping finished paths separately means width-one beam search is not necessarily
the same as greedy search. A low-probability EOS option can be retained by beam
search while the live greedy continuation accumulates more negative scores.
Both behaviors are covered by tests. A future API that requires only finished
captions should add an explicit completion policy rather than silently discard
or relabel unfinished results.

## Tests and validation

The local suite passed all 20 tests on 2026-12-02. Coverage includes:

- Hand-calculated greedy and beam scores for the synthetic demo.
- An independent exhaustive enumeration of every valid sequence over a tiny
  vocabulary, compared with a sufficiently wide beam under length normalization.
- EOS termination, token limits, minimum length, forbidden tokens, immutable
  configuration, deterministic ties, and unchanged original probability scores.
- A case where length normalization changes the top-ranked result.
- Log-space accumulation of scores as small as -3000 without multiplying tiny
  probabilities, large penalty exponents, and explicit accumulation overflow errors.
- Invalid IDs, dimensions, normalization, NaN, positive infinity, invalid beam
  widths, dead prefixes, and propagation of callback failures.
- A bound on callback count with a fixed live beam, the width-one distinction,
  and a subprocess check of the runnable JSON demo.

The workflow runs the same suite and example on Python 3.10 and 3.12. CI outcome
must be checked on each commit; this document records local execution rather than
predicting a future workflow result. No timing or throughput benchmark was run.

## Failure cases and limitations

Malformed numeric model outputs and invalid configurations raise `ValueError`.
Negative infinity is allowed for impossible tokens; an entirely impossible model
distribution is rejected. A dead beam prefix is dropped. If all paths are dead
and no finished sequence exists, search raises `ValueError`. Greedy search fails
when its single path has no allowed continuation. Callback exceptions propagate;
they are not converted into plausible captions. A callback with the wrong Python
interface, such as returning a non-iterable value, can raise a normal `TypeError`.

Beam search is approximate at a finite width. It may discard a prefix whose
later continuation would have been best, and increasing beam width does not prove
better caption quality. The wide-beam exhaustive test is a correctness check for
a tiny search space, not a global-optimality claim for arbitrary models.

The implementation materializes and sorts up to B times V candidates per step,
where V is vocabulary size. Candidate ID tuples also store prefix tokens. Across
T steps, callback count is at most 1 + B * (T - 1), excluding any model-internal
work. This is a simple CPU reference, not a tensorized or cached decoder. There
is no image batching, attention cache, repeated-phrase penalty, tokenizer, unknown
token policy, multilingual evaluation, model calibration, or quality metric.

Only authored synthetic scores are used. There is no external dataset, license
ambiguity, private image, paid artifact, or invented benchmark result in this run.

## Next steps

The small trainable decoder and checkpoint smoke check are now available in
[the training guide](TRAINING_EXPLAINED.md). After a reviewed licensed dataset is
available, add split-isolated
training and caption metrics, compare greedy and beam decoding on the same model,
and report failure examples before making any quality claims.
