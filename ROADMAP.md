# Development roadmap

Complete one useful, tested feature per run and record actual outcomes. Keep
claims aligned with executable code and identify all synthetic examples.

1. Completed 2026-12-02: model-independent greedy and beam caption decoding,
   explicit EOS/truncation state, constraints, log-space scoring, length penalty,
   offline synthetic demo, tests, and detailed explanation.
2. Completed 2026-12-03: NumPy image-conditioned tanh RNN, explicit BPTT and Adam,
   generated RGB-square CPU smoke training, greedy/beam integration, validated
   checkpoint reload, gradient checks, and detailed training guide.
3. Completed 2026-12-04: offline RGB JSON/JSONL dataset interface with caller-declared
   rights/privacy review, source attribution, hash pins, exact-pixel split isolation,
   training-only fitting and per-split reports. See DATASET_EXPLAINED.md.
   A named public dataset adapter and independent rights review remain pending;
   no external images have been downloaded or committed.
4. Completed 2026-12-05: shared patch encoder and decoder-conditioned spatial
   attention, explicit gradients, spatial checkpoints, same-initialization uniform
   comparison and teacher-forced attention traces. See SPATIAL_ATTENTION.md.
   A pretrained/convolutional encoder and representative real-data evaluation
   remain pending. Any future weights need compatible terms and a reproducible source.
5. Completed 2026-12-05: same-checkpoint greedy/beam diagnostics for completion,
   exact matching, repetition and model callback counts. See DECODING_EVALUATION.md.
   Cached spatial prefix states, exact equivalence tests and an order-balanced
   synthetic wall-clock benchmark are now complete. The recorded medians were
   13.881 ms uncached and 6.324 ms cached. Real caption-quality and service-level
   latency evaluation remain pending. In-memory beam widths 1, 3 and 5 are now
   measured with exact equivalence checks. Long-prefix pressure diagnostics now
   expose occupancy, evictions and recurrent reconstruction. Hidden-state byte
   budgets are now enforced. Next: process memory and concurrency observation.
   Request-local caches and ordered concurrent decoding are now tested. A 24-request
   four-worker run matched serial predictions and bounded each cache to 1,024 state
   bytes. Next: observe resident memory and queue pressure under sustained load.
6. Add uncertainty or multilingual evaluation only with appropriate reviewed
   labels and enough examples to make the reported measurements meaningful.

Only synthetic smoke results exist. See [the training guide](TRAINING_EXPLAINED.md)
and [the decoding guide](DECODING_EXPLAINED.md) for current behavior and limitations.

The independent [agentic project](agentic_lab/README.md) lives beside captioning.
Develop a bounded substantive feature in both projects on each scheduled pass.

December 9 update. Added an opt-in spatial prefix cache and exact equivalence tests. The synthetic comparison reduced recurrent steps from 336 to 75 and image encodes from 75 to 6. Both searches matched 3/3 captions. All 65 tests passed locally. Next measure wall-clock latency.

December 11 update. Added repeated order-balanced cache timing with an exact
prediction guard. Seven synthetic rounds produced 13.881 ms uncached and 6.324
ms cached medians, a 2.195x ratio. All 67 tests passed. Next isolate in-memory
decode time across several beam widths.

December 12 update. Added warm in-process timing at beam widths 1, 3 and 5.
Cached medians were 1.833, 3.146 and 4.711 ms versus 4.915, 11.664 and
17.014 ms uncached. All 69 tests passed. Next test longer prefixes and bounded
cache eviction pressure.

December 13 update. Added opt-in cache counters and a 30-request branching-prefix
probe. Capacities 1, 8 and 64 performed 218, 36 and 25 recurrent steps, with 217,
28 and 0 evictions. Every score matched uncached replay. All 71 tests passed.

December 14 update. Added `max_bytes` alongside the entry limit. Budgets of 128,
1,024 and 8,192 state-array bytes peaked at 128, 1,024 and 3,200 bytes and kept
exact replay equivalence. All 73 tests passed. Python container overhead is not
included in this budget.

December 15 update. Added bounded thread-pool decoding with one prefix cache per
request and an exact serial equivalence guard. A 24-request run with four workers
matched token IDs, scores and completion flags, with at most 1,024 retained state
bytes per request. All 76 tests passed. The observed timing is only a local smoke
measurement. Next measure full-process memory and queue behaviour.

December 16 update. Bounded request submission. See [the feature guide](CONCURRENT_INFERENCE.md) for verification and next steps.

December 17 update. Snapshot streamed caption inputs. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 18 update. Measure peak RSS during streamed decoding. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 19 update. Repeat streaming RSS probes in fresh processes. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 20 update. Compare queue depths in fresh processes. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 21 update. Report elapsed time alongside peak memory. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 22 update. Interleave queue depths in memory benchmarks. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 23 update. Measure ordered request delivery latency. See [the feature guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 24 update. Summarize tail latency across benchmark runs. See [the guide](CONCURRENT_INFERENCE.md) for results and next steps.

December 27 update. See [measure decode time inside each worker](CONCURRENT_INFERENCE.md).

December 28 update. See [compare decoder worker counts at fixed queue depth](CONCURRENT_INFERENCE.md).

December 29 update. See [report decode timing variation across repetitions](CONCURRENT_INFERENCE.md).

December 30 update. See [report stream throughput across request counts](CONCURRENT_INFERENCE.md).

December 31 update. See [control fixture rows in streaming benchmarks](CONCURRENT_INFERENCE.md).

January 1 update. See [select a test fixture starting row](CONCURRENT_INFERENCE.md).

January 2 update. See [verify fixture identity across benchmark runs](CONCURRENT_INFERENCE.md).

