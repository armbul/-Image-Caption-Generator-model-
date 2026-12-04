# Training an image-conditioned caption decoder

## What this feature solves

Search previously accepted only caller-supplied scores. The new `CaptionRNN`
learns those scores from image features and caption tokens. It provides an
end-to-end CPU example: generate images, train a model, save it, reload it, and
produce captions through the existing greedy and beam implementations.

This is a small recurrent reference model with explicit gradients, not VGG16,
an LSTM, or a pretrained visual-language model. Its only demonstrated task is
naming the color of a centered square in a tiny synthetic fixture.

## Inputs, targets, and data provenance

`synthetic_squares` creates black 8x8 RGB arrays with a colored 4x4 square at
rows and columns 2 through 5. Only one channel is active: red, green, or blue.
Training uses brightness 0.7 and 1.0 for each color, making six images. The smoke
check uses brightness 0.85 for each color, making three more images.

The fixed vocabulary is `<bos>`, `<eos>`, `red`, `green`, `blue`, `square`, with
IDs 0 through 5. A red image has the target sequence `(0, 2, 5, 1)`. The decoder
learns to predict `red`, then `square`, then EOS, each conditioned on the preceding
correct token during training. BOS is an input token and never a target.

These arrays are generated locally from original code under the repository's
MIT terms. There is no external source, pretrained weight, private image, or
human annotation. The three check images interpolate a training variable while
preserving location, shape and labels. They are deliberately easy smoke inputs,
not a representative validation or test set. No tuning claim or independent
estimate of generalization is made from them.

## Architecture and data flow

`image_features` validates a finite 8x8x3 RGB array in [0, 1] and returns a copied
192-value vector in row-major order. It does not normalize arbitrary image sizes,
read image files, infer a color space, or learn visual features. A learned dense
projection maps the pixels to a 16-value initial hidden state through tanh.

For each input token, the model looks up an 8-value embedding, combines it with
the previous hidden state, applies tanh, and projects the resulting hidden state
to six vocabulary logits. Stable log-softmax produces normalized log probabilities.

```text
h0 = tanh(image @ image_weight + image_bias)
ht = tanh(embedding[input_token] @ input_weight
          + previous_hidden @ recurrent_weight + hidden_bias)
log_probs = log_softmax(ht @ output_weight + output_bias)
```

The default model has 3,638 trainable scalar parameters:

| Tensor | Shape |
| --- | --- |
| embedding | 6 x 8 |
| image_weight | 192 x 16 |
| image_bias | 16 |
| input_weight | 8 x 16 |
| recurrent_weight | 16 x 16 |
| hidden_bias | 16 |
| output_weight | 16 x 6 |
| output_bias | 6 |

The public model can accept other finite feature-vector dimensions through
`image_dim`. The image conversion helper and synthetic example specifically use
192. The vocabulary is fixed in this version and is validated on checkpoint load.

## Training and design choices

The loss is the sum of target negative log probabilities divided by the total
number of predicted tokens across all captions. This gives each target token
equal weight, including EOS. Variable-length captions are processed separately;
there is no padding or hidden contribution from a padding token.

Backpropagation runs through every recurrent step and the image projection.
The implementation accumulates gradients for repeated embedding IDs, all biases,
input/recurrent matrices and the output projection. All eight tensors are checked
against directional central finite differences in the test suite.

The example uses float64 NumPy operations, seed 7, 300 full-batch Adam updates,
learning rate 0.02, betas 0.9 and 0.999, epsilon 1e-8, and global gradient-norm
clipping at 5.0 before Adam. Adam includes bias correction. There is no dropout,
weight decay, scheduler, early stopping, or hyperparameter search. Each `fit`
call starts fresh optimizer moments; it is not exact optimizer-state resumption.
The returned loss history records values before each update, so the report
explicitly recomputes the final loss after the last update.

An RNN and a flattened-image projection keep gradient checking and CPU execution
simple. The tradeoff is poor spatial inductive bias and limited memory compared
with a convolutional encoder and an attention decoder. This implementation is
small enough to inspect rather than a competitive captioning architecture.

## Reproduction and model interface

Install the optional training dependency and run from the repository root:

```bash
python -m pip install -e ".[training]"
python -m unittest discover -s tests -v
python -m captioning.train_demo --output artifacts/synthetic-run
```

Use a new directory if the example has already run. No data downloads occur.
The output contains a local `model.npz` and a JSON report. The report is printed
as well. A filesystem or training failure can leave a partial directory; outputs
are not atomic. Existing directories are never overwritten by the demo.

To connect a trained or restored model to search:

```python
from captioning.model import CaptionRNN, VOCABULARY
from captioning.train_demo import synthetic_squares
from captioning import SearchConfig, greedy_search

model = CaptionRNN.load("artifacts/synthetic-run/model.npz")
features, _ = synthetic_squares((0.85,))
callback = lambda prefix: model.next_log_probs(features[0], prefix)
result = greedy_search(callback, SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=4))
print(result.token_ids)  # (2, 5, 1) for the documented seed-7 run
```

`next_log_probs` requires a nonempty BOS-prefixed sequence with valid integer
IDs and no EOS. It replays the prefix from the image-conditioned initial state.
Search owns EOS termination and truncation behavior. Replaying avoids hidden
mutable state between beam paths but repeats work; this is not cached inference.
The NumPy dependency is imported only by model/training modules. Core search
and its original synthetic-score demo still run with the standard library.

## Checkpoint format

Format 1 is a compressed NumPy archive with eight named floating-point parameter
arrays and a JSON metadata string containing dimensions, vocabulary and version.
Loading uses `allow_pickle=False` and checks the format, vocabulary, exact tensor
names, expected shapes, floating dtype, and finite values. Arrays are restored
as independent float64 copies. The checkpoint stores model weights, not Adam
moments or training data. The `save` method can replace an explicitly supplied
file; the demonstration protects its output by creating a new directory first.

## Actual results and tests

The recorded CPU run on 2026-12-03 used NumPy 2.3.5:

| Measurement | Result |
| --- | --- |
| Initial training token NLL | 1.7213854817361174 |
| Final training token NLL | 0.0003863467694144629 |
| Greedy exact captions on three brightness checks | 3 of 3 |
| Top beam caption matches on those inputs | 3 of 3 |
| Reloaded first-token log probabilities | Array-identical on all three checks |

Outputs were `red square`, `green square`, and `blue square`, each ending with
EOS. See [the full report](reports/synthetic_training.json) for token IDs, scores,
configuration and scope. Small floating-point differences can occur on other
NumPy/platform combinations; captions and behavioral checks are tested rather
than requiring all report decimals to match a stored file.

All 29 local tests passed: 20 existing search tests and nine new model tests.
New coverage includes directional finite differences for all eight tensors,
inference/teacher-forcing loss equivalence, loss reduction, image-conditioned
captions through both search methods, repeatable seeded updates, checkpoint
parameter and multi-prefix score parity, malformed checkpoints and inputs,
image-array copying, a working CLI subprocess, and existing-output protection.
CI runs the suite, the original search demo and the training example on Python
3.10 and 3.12 with the optional training dependency installed. CI outcome is
verified separately for each published commit.

## Failure cases, limits and next work

Shape errors, nonfinite feature vectors, invalid token sequences and malformed
checkpoint tensors are rejected. Image arrays must already have the required
shape and range; 0-to-255 pixel values are not silently rescaled. Training
rejects nonfinite loss/gradient norms. It does not recover automatically from
bad optimization settings, and a failed run can leave partial output.

The original flat model sees color, position and brightness through raw pixels. It has no
translation invariance, object detector, visual attention, multilingual tokenizer,
unknown-token support, calibrated uncertainty, or evidence of robustness outside
the synthetic fixture. Near-zero training loss only shows that it fits six easy
examples. Greedy and beam agree here; no improvement in caption quality from
beam search is claimed. No BLEU, CIDEr, speed, or real-image benchmark was run.

The [offline dataset interface](DATASET_EXPLAINED.md) now adds caller declarations,
hash pins and exact-pixel split isolation. A named public dataset adapter and
independent source review remain pending. An optional [spatial attention model](SPATIAL_ATTENTION.md)
is now available without changing the original flat model or its checkpoints.
Keep real evaluation separate from these deterministic smoke checks and report
failure examples as well as metrics.
