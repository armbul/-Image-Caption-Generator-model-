# Image caption generation: building a reproducible implementation

This project is being developed in small, tested steps. The working component
is an autoregressive caption decoder with greedy and beam search. It accepts
next-token log probabilities from a caller-supplied model, ranks sequences, and
reports whether each sequence reached its end token.

The previous README described a VGG16/LSTM implementation, but the repository
contained no implementation files when inspected on 2026-12-02. That architecture
remains an idea, not an available trained model. There is currently no image
encoder, training pipeline, dataset download, checkpoint, or image-caption metric.

## Run the working component

Python 3.10 or newer is sufficient. The decoder and tests use only the standard
library. From the repository root:

```bash
python -m unittest discover -s tests -v
python -m captioning.demo
```

The offline demo uses explicitly authored synthetic scores. Greedy search returns
`a dog` with sequence probability 0.30; beam search of width two returns `dog`
with probability 0.40. These are arithmetic checks, not caption-quality results.
No image is supplied to the demo.

For optional installation into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
caption-search-demo
```

The source commands above require no package installation or network connection.
Editable installation may fetch the setuptools build dependency. On Windows,
activate with `.venv\Scripts\activate` instead of the `source` command.

## Understand and extend the implementation

Read [Caption decoding explained](DECODING_EXPLAINED.md) for the model interface,
example inputs and outputs, score calculation, data flow, search choices,
failure cases, reproduction steps, tests, measured results, and limitations.
The [roadmap](ROADMAP.md) describes the next trainable component and evaluation
work. The [development log](DEVELOPMENT_LOG.md) records what actually ran.

Code lives in `captioning/search.py`. The synthetic callback and JSON example
live in `captioning/demo.py`. Search is kept seperate from model training so a
future image-conditioned decoder can use the same tested interface.

## Scope and provenance

No real images, captions, private data, pretrained weights, or paid services are
included. The synthetic probability table is original example data distributed
with the MIT-licensed implementation. Development is AI-assisted, with executable
checks and their actual results recorded in the log. No benchmark performance or
human-only authorship is claimed.
