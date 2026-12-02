# Development roadmap

Complete one useful, tested feature per run and record actual outcomes. Keep
claims aligned with executable code and identify all synthetic examples.

1. Completed 2026-12-02: model-independent greedy and beam caption decoding,
   explicit EOS/truncation state, constraints, log-space scoring, length penalty,
   offline synthetic demo, tests, and detailed explanation.
2. Completed 2026-12-03: NumPy image-conditioned tanh RNN, explicit BPTT and Adam,
   generated RGB-square CPU smoke training, greedy/beam integration, validated
   checkpoint reload, gradient checks, and detailed training guide.
3. Next: add a reviewed public image-caption dataset interface with documented terms,
   attribution, source hashes, and train/validation/test isolation. Do not commit
   external images until redistribution rights have been established.
4. Add an actual image encoder and attention over spatial image features.
   Any pretrained weights must have compatible terms and a reproducible source.
5. Compare greedy and beam decoding on the same fixed model, then measure caption
   quality, repetition, truncation, and inference cost. Keep test data out of tuning.
6. Add uncertainty or multilingual evaluation only with appropriate reviewed
   labels and enough examples to make the reported measurements meaningful.

Only synthetic smoke results exist. See [the training guide](TRAINING_EXPLAINED.md)
and [the decoding guide](DECODING_EXPLAINED.md) for current behavior and limitations.
