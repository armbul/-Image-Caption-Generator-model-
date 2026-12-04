# Spatial attention for the caption decoder

## Problem and current behavior

The original model compresses all pixels into an initial recurrent state. The
new optional `SpatialCaptionRNN` keeps sixteen encoded regions and computes a
new weighted image context at every token step. It uses the same vocabulary,
caption loss, Adam implementation, dataset validation and search interface.

This is a small trainable patch encoder with a recurrent attention decoder. It
is not a CNN, transformer, pretrained visual-language model or competitive image
captioner. The only recorded data remains twelve authored RGB-square fixtures.
The original flat model, default commands, checkpoint format and old reports
remain available.

## Setup, commands and output

Use Python 3.10 or newer from the repository root:

```bash
python -m pip install -e ".[training]"
python -m unittest discover -s tests -v
python -m captioning.spatial_demo --manifest examples/rgb_dataset/manifest.json --output artifacts/spatial-comparison
```

Training needs only NumPy and runs on CPU without downloads, paid APIs or GPU.
Installation may download dependencies. Choose a new output directory each time.
The comparison writes `uniform/model.npz`, `uniform/report.json`,
`spatial/model.npz`, `spatial/report.json`, and `comparison.json`. The last file
is also printed as JSON. Checkpoints stay out of Git. The recorded comparison
is [reports/spatial_comparison.json](reports/spatial_comparison.json).

To train just the attention model:

```bash
python -m captioning.dataset --manifest examples/rgb_dataset/manifest.json --output artifacts/spatial-only --architecture spatial
```

`--architecture uniform` selects the averaging control; omitted architecture
selects the original `flat` model. The comparison command accepts `--epochs` and
`--seed`, defaulting to 300 and 7. It does not select either against validation
or test scores. The optional installed entry point is `caption-spatial-demo`.

## Image representation and learned encoder

Inputs are the same finite 192-value vectors representing 8x8 RGB values in
[0, 1]. Reshape to 8x8x3, divide into a 4x4 grid of nonoverlapping 2x2 patches,
and average each patch's RGB channels. Append fixed row and column coordinates
from -1 to 1, giving a 16x5 matrix P in row-major order.

A shared learned projection encodes each patch:

```text
R = tanh(P @ region_weight + region_bias)  # 16 x hidden_dim
h0 = mean(R, axis=0)
```

The RGB averaging and coordinates are fixed operations. The shared projection
and bias are trained through the caption loss. Coordinates provide absolute
position; they do not create translation invariance. Averaging removes all
within-patch arrangement, so small visual details can disappear before training.

## Attention and recurrence

At each consumed input token, form a query from the previous hidden state:

```text
q = previous_hidden @ query_weight
scores = R @ q / sqrt(hidden_dim)
alpha = softmax(scores)
context = alpha @ R
h = tanh(embedding[input_token] @ input_weight
         + previous_hidden @ recurrent_weight
         + context @ context_weight + hidden_bias)
log_probs = log_softmax(h @ output_weight + output_bias)
```

The first consumed token is BOS; its output predicts the color. The next
consumed color token predicts `square`, then the consumed `square` predicts EOS.
The query uses the previous recurrent state, so the current token affects the
following step's attention through the updated hidden state. This is recurrent
cross-attention over image regions, not self-attention between image patches.

All sixteen regions are valid; there is no padding mask because the input grid
is fixed. Softmax is stabilized by subtracting the maximum. Context is a convex
combination of encoded regions. The uniform control uses alpha = 1/16 everywhere
at every step and skips query gradients.

## Parameters, loss and gradients

The default spatial model has 1,158 stored scalar parameters in ten tensors:

| Tensor | Shape |
| --- | --- |
| embedding | 6 x 8 |
| input_weight | 8 x 16 |
| recurrent_weight | 16 x 16 |
| hidden_bias | 16 |
| output_weight | 16 x 6 |
| output_bias | 6 |
| region_weight | 5 x 16 |
| region_bias | 16 |
| query_weight | 16 x 16 |
| context_weight | 16 x 16 |

The uniform control stores the same tensors, but its 256 query values have no
forward effect and receive zero gradients, leaving 902 effective parameters.
The original flat model stores 3,638 values; this run does not compare it with
the new models or claim that parameter count establishes better performance.

Teacher forcing and token-normalized NLL match the flat model. Every target
including EOS contributes equally. Backpropagation includes the context sum,
softmax score derivative, query matrix, previous hidden state, shared region
projection, and the initial mean-region state. In particular, regions receive
gradients both as values and as attention keys; dropping either path would give
incorrect derivatives. Repeated token embeddings accumulate gradients as before.

The inherited optimizer uses full-batch Adam, learning rate 0.02, betas 0.9 and
0.999, epsilon 1e-8, bias correction, and global gradient-norm clipping at 5.0.
Each fit call resets its optimizer moments. Computation uses float64 NumPy.
There is no dropout, scheduler, early stopping, or attention supervision.

## Paired comparison and data isolation

The demonstration fits uniform averaging and learned attention with the same
seed, initial tensor values, sorted training records, epochs, optimizer and
caption targets. Their forward outputs initially differ because the attention
rule differs. The report explicitly checks that initial parameter arrays match
and that both runs' provenance matches the dataset loaded before comparison.

Both use the existing hash-pinned manifest and exact-pixel split checks. Only
the six training images are passed to `fit`; validation and test records are
evaluated after checkpoint reload. The fixture has three colors with train
brightness 0.6/1.0, validation brightness 0.8, and test brightness 0.9. Labels,
position and shape are shared across these tiny partitions. Different pixel
hashes do not make them independent real-world samples. No external images,
pretrained artifacts or private data are included. Code and authored fixtures
remain MIT licensed, with AI-assisted development recorded in the log.

## Actual results

The local seed-7 run on 2026-12-05 used 300 updates and NumPy 2.3.5:

| Metric | Uniform averaging | Learned attention |
| --- | --- | --- |
| Initial training token NLL | 1.6566016196602362 | 1.6542406575591537 |
| Final training token NLL | 0.00030478645901349413 | 0.0002738562088074377 |
| Validation token NLL | 0.0002613969034059593 | 0.00024184300428310365 |
| Test token NLL | 0.0002437228275714926 | 0.00023009547378397726 |
| Greedy test exact captions | 3 / 3 | 3 / 3 |

Both also matched all six training and all three validation targets. Attention
has slightly lower NLL in this single synthetic run. Exact-caption accuracy is
tied. No claim of superiority, statistical significance, real-image quality,
calibrated confidence or improved throughput follows from these figures.
Neither the original model's report nor its fixture was changed to obtain them.

## Using and inspecting a checkpoint

Spatial checkpoints carry format 1 plus architecture tag `spatial-rnn`, dimensions,
attention mode and vocabulary. Use the spatial reader for both new modes:

```python
from captioning.dataset import load_dataset
from captioning.spatial import SpatialCaptionRNN
from captioning import SearchConfig, greedy_search

model = SpatialCaptionRNN.load("artifacts/spatial-comparison/spatial/model.npz")
x, y = load_dataset("examples/rgb_dataset/manifest.json").partition("test")
result = greedy_search(lambda prefix: model.next_log_probs(x[0], prefix),
                       SearchConfig(6, 0, 1, max_new_tokens=8))
print(result.token_ids)  # (4, 5, 1), the first hash-sorted test record
weights = model.attention_for_prefix(x[0], y[0][:-1]).reshape(3, 4, 4)
```

The recorded result is `blue square` followed by EOS. The attention trace is
teacher-forced: its rows correspond to consumed BOS, reference `blue`, and
reference `square`. Each 4x4 matrix sums to one. The first matrix's upper-left
weight is 0.04880147718516204 in the recorded run. Inspect the complete trace
rather than rounding it into an asserted localization result.

Attention weights are internal mixing coefficients, not explanations proven
faithful to the model's decision or validated object locations. Later weights
can favor background. There are no localization labels or grounding metrics.
Keep visual inspection seperate from evidence of task quality. Prefix inference
recomputes region features and the full history on every call; it is not cached
or tensorized beam inference.

The loader uses `allow_pickle=False`, verifies architecture/version/vocabulary,
checks exact tensor names, shapes, floating dtype and finite values, and restores
independent float64 arrays. Optimizer moments are not saved. Use `CaptionRNN.load`
for original flat checkpoints; there is no automatic checkpoint conversion.

## Tests, failures and remaining work

All 51 local tests passed: the existing 41 plus ten spatial tests. New checks cover
patch geometry and value ranges; finite differences for all ten tensors in both
modes; matching initial arrays; zero-query/uniform equivalence; normalized and
prefix-conditioned weights; teacher-forced/inference loss parity; loss reduction;
greedy/beam results; checkpoint parameter, multi-prefix score and attention parity;
invalid checkpoints and inputs; unchanged legacy checkpoint loading; standalone
training-only fit equivalence; and a working comparison CLI with output protection.
The first manual gradient check's maximum absolute directional error was below
2e-11. Test assertions use tolerances suitable for floating-point execution.
CI runs all tests and the full comparison on Python 3.10 and 3.12.

Malformed inputs, unsupported modes and spatial checkpoint mismatches are rejected.
Output directories must be new. Training or write failures can leave partial
output, and comparison provenance checks do not provide a transactional snapshot
of files modified concurrently. Dataset source declarations are caller-supplied,
exact-pixel grouping misses near-duplicates, and the fixed vocabulary still has
no unknown-word support. The model has no convolutional encoder, dynamic image
sizes, multilingual evaluation, uncertainty calibration or real-image benchmark.

Next compare greedy and beam decoding on the same fixed checkpoint with explicit
truncation and repetition counts. Keep named public-data rights review and a
representative evaluation set open before making caption-quality claims.
