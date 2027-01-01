I'm Rebecca and I'm a PM literally you can text me at rebeccambula2017@gmail.com (just lmk you got my email from here). I'm coding this and this is my project. So just to be clear, I am writing documents using chatgpt to explain my workings and logic and also using chatgpt to write comment and clean up my code. So if you see a perfect document don't worry ha. There were many many many typos when I drafted it. And tbh my technical writing is low-key sloppy so.

# Image caption generation: a reproducible implementation

This repository now has a small trainable image-conditioned caption decoder and
model-independent greedy and beam search. The NumPy model learns from generated
8x8 RGB squares, saves a checkpoint, reloads it, and generates color captions.
It is a CPU smoke example, with no claim of real-image caption quality.

The earlier VGG16/LSTM description was a plan without implementation files.
The original tanh RNN projects flattened pixels. An optional spatial model now
encodes a 4x4 patch grid and attends to its regions at each decoding step. There
is no pretrained encoder, real-image dataset, or external benchmark.

## Run search without dependencies

Python 3.10 or newer, from the repository root:

```bash
python -m unittest discover -s tests -p test_search.py -v
python -m captioning.demo
```

The original search demo uses authored conditional scores, with no images or
trained model. It returns greedy `a dog` with probability 0.30 and beam `dog`
with probability 0.40. Those numbers are arithmetic checks.

## Train and run the image-conditioned example

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[training]"
python -m unittest discover -s tests -v
python -m captioning.train_demo --output artifacts/synthetic-run
```

On Windows, activate with `.venv\Scripts\activate`. Training requires NumPy
1.24 or newer, below 3. Installation may download dependencies; running the
example uses no network, model downloads, paid APIs, or GPU. If NumPy is already
installed, the module commands run directly without installing this package.

Choose a new output directory for every run. The command writes `model.npz` and
`report.json`, prints the report, and rejects existing output directories.
Generated checkpoints are ignored by Git. The recorded example report is
[reports/synthetic_training.json](reports/synthetic_training.json).

The seed-7 run reduced training token NLL from 1.721385 to 0.000386. It generated
`red square`, `green square`, and `blue square` for three interpolated synthetic
inputs, with identical next-token scores after checkpoint reload. These checks
use six training images and three closely related brightness variants. They do
not establish generalization to real images or an independent benchmark score.

## Train from local dataset files

The dataset command validates a source/license manifest, pinned JSONL records and
8x8 RGB JSON images, rejects exact-pixel duplicates across splits, and fits only
the declared training partition:

```bash
python -m captioning.dataset --manifest examples/rgb_dataset/manifest.json --output artifacts/dataset-run
```

The bundled 12-image fixture is synthetic and MIT licensed. Source declarations
are supplied by the caller, not independently verified by the loader. This is a
local model-compatible interface, not a downloader or an external dataset adapter.
See [the dataset guide](DATASET_EXPLAINED.md) for the schema, output examples,
provenance, split checks, failure cases, measured results and limitations.

## Train spatial attention

```bash
python -m captioning.spatial_demo --manifest examples/rgb_dataset/manifest.json --output artifacts/spatial-comparison
```

This fits learned attention and uniform patch averaging from matching initial
parameters. Both matched all three synthetic test captions in the recorded run.
Read [the spatial attention guide](SPATIAL_ATTENTION.md) for the architecture,
gradient checks, attention traces, results, reproduction and limits. Existing
training commands still default to the original flat model.

## Practical explanations

- [Training explained](TRAINING_EXPLAINED.md): image inputs, architecture, explicit
  gradients, training choices, checkpoint format, reproduction, results and limits.
- [Decoding explained](DECODING_EXPLAINED.md): callback interface, search ranking,
  constraints, EOS handling, examples and failure cases.
- [Roadmap](ROADMAP.md) and [development log](DEVELOPMENT_LOG.md): planned work and
  records of actual execution.

Search remains seperate from the optional NumPy models. Both flat and spatial
decoders use the same tested next-token interface.

## Data and provenance

All bundled scores and image examples are authored synthetic data distributed
with the MIT-licensed code. No private records, external images, pretrained weights
or paid artifacts are included. Results reflect the commands actually run.

## Agentic ML Lab

[The dedicated Agentic ML Lab](https://github.com/armbul/Agentic-ML-Lab) is the ongoing project. The [incubation snapshot](agentic_lab/README.md) in this repository adds persisted plans,
allowlisted tools, retries, call budgets, a critic and conditional repair. It
runs real local caption-model tools with a deterministic policy, not an LLM
planner. See [the decoding evaluation guide](DECODING_EVALUATION.md) for the
same-checkpoint comparison used by its tools.

Read the [spatial inference cache guide](SPATIAL_CACHE.md).
Read the [cache timing benchmark](CACHE_BENCHMARK.md) for the measured command,
raw samples, equivalence guard, in-memory beam-width matrix and limits.
Read [bounded cache pressure](CACHE_PRESSURE.md) for observable occupancy,
evictions, ancestor reuse and exact replay checks under long branching prefixes.
The same guide now covers a tested hidden-state byte budget as well as entry count.
Read [concurrent cached inference](CONCURRENT_INFERENCE.md) for request-local cache
ownership, ordered thread-pool decoding, equivalence checks and measured limits.

See [bounded request submission](CONCURRENT_INFERENCE.md) for the latest behaviour and reproduction steps.

See [snapshot streamed caption inputs](CONCURRENT_INFERENCE.md) for the behaviour and reproduction steps.

See [measure peak rss during streamed decoding](CONCURRENT_INFERENCE.md) for reproduction steps.

See [repeat streaming rss probes in fresh processes](CONCURRENT_INFERENCE.md) for reproduction steps.

See [compare queue depths in fresh processes](CONCURRENT_INFERENCE.md) for reproduction steps.

See [report elapsed time alongside peak memory](CONCURRENT_INFERENCE.md) for reproduction steps.

See [interleave queue depths in memory benchmarks](CONCURRENT_INFERENCE.md) for reproduction steps.

See [measure ordered request delivery latency](CONCURRENT_INFERENCE.md) for reproduction steps.

See [summarize tail latency across benchmark runs](CONCURRENT_INFERENCE.md) for reproduction steps.

See [measure decode time inside each worker](CONCURRENT_INFERENCE.md) for reproduction steps.

See [compare decoder worker counts at fixed queue depth](CONCURRENT_INFERENCE.md) for reproduction steps.

See [report decode timing variation across repetitions](CONCURRENT_INFERENCE.md) for reproduction steps.

See [report stream throughput across request counts](CONCURRENT_INFERENCE.md) for reproduction steps.

See [control fixture rows in streaming benchmarks](CONCURRENT_INFERENCE.md) for reproduction steps.

See [select a test fixture starting row](CONCURRENT_INFERENCE.md) for reproduction steps.

See [verify fixture identity across benchmark runs](CONCURRENT_INFERENCE.md) for reproduction steps.

