# Development log

## 2026-12-02: tested caption search

Inspected the live repository, its branch head and complete tree before editing.
It contained only a README describing VGG16/LSTM code, with no implementation or
AGENTS.md. The incident-classifier roadmap and log show batch JSONL inference was
already completed on 2026-11-23 and identify this repository as the next portfolio
priority. No incident-project files were changed in this run.

Added a standard-library caption decoder accepting normalized next-token log
probabilities from a model callback. Greedy search and bounded beam search expose
generated IDs, original log probability, length-adjusted score and EOS state.
The implementation validates scores and configuration, preserves model scores
under token constraints, keeps finished paths separate from live paths, breaks
ties by token IDs and returns explicitly unfinished paths at the token cap.
Added an offline JSON demo, Python 3.10/3.12 CI, packaging metadata, an MIT license,
a practical guide linked from the rewritten README, and a development roadmap.

Verification: all 20 local unit tests passed. A wide-beam result matched independent
exhaustive enumeration of valid tiny-vocabulary sequences with length normalization.
The working example returned greedy `a dog` with log probability -1.203972804325936
(sequence probability 0.30), and beam-width-two `dog` with log probability
-0.916290731874155 (probability 0.40). The example uses authored synthetic scores,
not model predictions on images. The JSON CLI was checked through a subprocess.

Limitations: there is no trained model, encoder, image dataset, caption-quality
evaluation, tensorized inference or checkpoint. Finite beam width is approximate.
Finished and unfinished sequences can both appear in results, and extreme length
penalties can erase score differences through floating-point rounding. No speed
or accuracy gain on a real task is claimed. Development and documentation were
AI-assisted; no manual-only authorship or personal experiment history is implied.

Next priority: a trainable image-conditioned decoder with CPU smoke training and
checkpoint tests, followed by licensed-data evaluation and spatial attention.

## 2026-12-03: trainable image-conditioned caption decoder

Read the live captioning implementation, README, roadmap and log, and refreshed
incident-classifier code and planning records before editing. Neither repository
contained an applicable AGENTS.md. Batch JSONL inference is already published;
this run follows the captioning roadmap. No incident-project files changed.

Added a NumPy tanh RNN with a learned image projection, token embeddings, explicit
teacher-forced BPTT, globally clipped gradients, and Adam. Added normalized
next-token scores compatible with the existing search API, validated format-1
checkpoint save/reload without pickle, a generated RGB-square training example,
optional training dependencies, CI execution, a recorded report and a detailed
training guide linked from the updated README. Development was AI-assisted.

Verification: 29 tests passed, including nine new model tests. Directional finite
differences matched every one of eight parameter tensors. The seed-7, 300-update
CPU example on six synthetic images reduced training token NLL from
1.7213854817361174 to 0.0003863467694144629. Greedy and top beam captions matched
all three synthetic brightness-interpolation checks. Checkpoint reload preserved
first-token log probabilities exactly on those checks; tests additionally cover
multiple prefixes and every parameter. The CLI example and existing-output
protection ran through subprocess tests.

Limits: the image representation is flattened 8x8 RGB, not a pretrained encoder.
The three checks closely resemble training inputs and are not an independent
caption benchmark. There is no real-data performance, multilingual capability,
attention, or throughput measurement. Optimizer state is not saved, and the demo
can leave partial output after a failure. No external images or artifacts were
used or published. Next priority: a reviewed licensed-data interface with clear
provenance and split isolation, followed by spatial attention and honest evaluation.
