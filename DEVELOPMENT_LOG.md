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
or accuracy gain on a real task is claimed.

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
training guide linked from the updated README.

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

## 2026-12-04: declared local datasets and split-isolated training

Refreshed both live repository trees, read current incident batch code and its
roadmap/log, and read the caption model, examples, roadmap and development log.
No applicable AGENTS.md was present. The connected GitHub identity was armbul.
The incident project remains unchanged; batch JSONL inference is already complete.

Added an offline dataset loader for source/license/review declarations, SHA-256
pins on JSONL and image JSON, strict schema and RGB/caption validation, exact-pixel
image grouping across splits and deterministic record ordering. Added a training
command that fits only the train partition, reloads its checkpoint and reports
per-partition NLL and greedy predictions. Added 12 original MIT synthetic RGB
fixtures, a recorded run, detailed guide linked from the README, and CI execution.
A named public dataset adapter and independent source-rights review remain pending.

Verification: all 41 tests passed, including 12 dataset tests. Held-out caption
changes left every fitted parameter identical. Same-pixel files with different
names and JSON formatting were rejected across splits. The working seed-7,
300-update example used 6 training, 3 validation and 3 test images. Training token
NLL fell from 1.7207451572816281 to 0.00038242281994824986. Validation NLL was
0.0003799911938253193 and test NLL 0.00037894085085373624; greedy exact matches were
6/6, 3/3 and 3/3 respectively. Reports retain actual byte/pixel digests and outputs.

These are brightness variants of three centered synthetic squares, not independent
real-image benchmarks. Exact-content grouping does not catch near-duplicates.
Source declarations are caller-supplied, input size is not capped, captions use
the existing fixed vocabulary, and output writes are not atomic. No external
images, private records, paid artifacts or invented benchmark results were used.
Next modelling priority: spatial image features and
attention, with explicit gradients and a controlled comparison; retain the public
corpus/terms review as a distinct pending data task.

## 2026-12-05: trainable spatial attention

Read the live incident batch code and roadmap/log, and the captioning code,
dataset interface, roadmap and log before editing. Both repository trees had no
applicable AGENTS.md. The connected identity was armbul. Incident files were not
changed; this run follows the caption model's next modelling item.

Added a shared learned projection of sixteen RGB/coordinate patches, a recurrent
query over those regions, per-token softmax attention, and a context projection
into the caption RNN. Explicit BPTT includes both region-key and region-value
paths and the initial mean-region state. Added a uniform averaging control,
validated spatial checkpoints, optional dataset architecture selection, a paired
comparison command, teacher-forced attention traces, a detailed guide, recorded
report, README/roadmap links and CI coverage. Flat training remains the default.
The original flat model, checkpoints, data and historical reports are preserved.

Verification: all 51 tests passed, including ten spatial tests. Directional
finite differences check all ten parameter tensors in learned and uniform modes;
the first manual learned-mode check had maximum absolute error below 2e-11.
Tests also exercise training-only fit equivalence, greedy/beam decoding,
checkpoint parameter/score/attention parity, invalid inputs, patch coordinates,
zero-query equivalence and comparison CLI output protection.

The working seed-7 comparison used identical initial arrays, the same six training
images and 300 Adam updates. Both models got 3/3 synthetic test captions correct.
Uniform test token NLL was 0.0002437228275714926, learned attention NLL was
0.00023009547378397726. Training NLL was 0.00030478645901349413 and
0.0002738562088074377 respectively. Both store 1,158 parameters; uniform mode
leaves 256 query parameters unused. Reports retain provenance and per-record
predictions, plus a teacher-forced 4x4 attention trace for each reference step.

These are brightness variants of centered RGB squares, not representative image
caption benchmarks. Accuracy is tied, and the one-seed NLL difference does not
establish superiority. Attention weights are not validated explanations or
localizations. Patch averaging discards within-patch details; the model has no
CNN/pretrained encoder or cached inference. No external data or paid artifacts
were used. Next: same-checkpoint greedy/beam
comparison with completion/repetition metrics; keep named public-data terms and
representative evaluation pending.

## 2026-12-05: same-checkpoint diagnostics and agentic project

Added decoding comparison with checkpoint byte hashes, automatic validated model
reader selection, EOS/truncation accounting, repeated-token/bigram counts and
model callback counts. Three new evaluation tests check hand-calculated search
disagreement, repetition arithmetic and unchanged weights. The user requested a
new complex agentic project; its first working slice and nine tests are described
in agentic_lab/DEVELOPMENT_LOG.md. Code has deliberately informal names/comments
without deliberate logic faults. The owner's README introduction remains verbatim at the beginning.

All 63 Python tests passed. A 100-update synthetic checkpoint produced 3/3 exact
and completed test captions with both decoders, zero repetitions and no changed
predictions. Greedy used 9 callbacks and beam 66. The agent detected cap-two
truncation and repaired evaluation using that same checkpoint in five tool calls.
No latency, real-image quality or LLM planning capability is claimed. Next: cached
spatial prefix inference and stronger agent tool output/artifact contracts.

## 2026-12-09

Added an opt-in spatial prefix cache and exact equivalence tests. The synthetic comparison reduced recurrent steps from 336 to 75 and image encodes from 75 to 6. Both searches matched 3/3 captions. All 65 tests passed locally. Next measure wall-clock latency.

## 2026-12-11: measured cache timing

Added a checkpoint benchmark with warm-up exclusion, alternating execution order,
raw sample retention, medians and a hard cached versus uncached prediction check.
The working 40-update spatial example used beam width 3 and three synthetic test
records. Seven rounds measured 13.881 ms uncached and 6.324 ms cached medians,
a 2.195x ratio. Token IDs, scores and completion flags were identical.

All 67 tests passed, including deterministic clock accounting and invalid repeat
controls. The timing includes checkpoint and dataset loading, uses tiny synthetic
images, and is not a service or real-image benchmark. Next measure the decoder in
memory across beam widths and longer generated prefixes.

## 2026-12-12: in-memory beam-width timing

Added a warm benchmark that loads the spatial checkpoint and dataset once, then
measures cached and uncached decoding at unique requested beam widths. Execution
order alternates, raw samples are retained, medians are reported, and each width
has an exact token, score and completion equivalence guard.

Nine measured rounds on the three synthetic test records produced cached versus
uncached medians of 1.833 versus 4.915 ms at width 1, 3.146 versus 11.664 ms at
width 3, and 4.711 versus 17.014 ms at width 5. Ratios were 2.682x, 3.708x and
3.611x. All 69 tests passed. The result is a one-process CPU smoke measurement,
not a service benchmark. Next stress longer prefixes and the bounded cache.

## 2026-12-13: bounded cache pressure diagnostics

Added optional per-session counters for requests, exact and ancestor hits, cold
starts, recurrent steps, evictions, peak entries and image encodes. A new command
drives two authored branches to 13-token prefixes and checks every cached score
array against uncached replay.

On 30 requests, capacity 1 performed 218 recurrent steps and 217 evictions,
capacity 8 performed 36 and 28, and capacity 64 performed 25 and zero. Peak entry
counts stayed at 1, 8 and 25 respectively. Outputs were exactly equivalent and
all 71 tests passed. This is deterministic synthetic pressure, not production
traffic or a byte-level memory measurement. Next add state-byte budgeting.

## 2026-12-14: hidden-state byte budgets

Added an optional positive byte limit to the spatial prefix cache. The cache now
evicts until both its entry and hidden-array byte limits are satisfied. Diagnostics
report state size plus current and peak retained bytes. Invalid Boolean, float,
zero and negative budgets are rejected.

The 16-unit float64 checkpoint uses 128 bytes per hidden array. On the existing
30-request branch schedule, budgets of 128, 1,024 and 8,192 bytes peaked at 128,
1,024 and 3,200 retained bytes, with 218, 36 and 25 recurrent steps. Every score
matched uncached replay and all 73 tests passed. Counts exclude Python container,
allocator and shared-region memory. Next observe full-process memory under
concurrent request load.

## 2026-12-15: isolated concurrent request caches

Added an ordered thread-pool helper that creates a fresh spatial prefix-cache
closure and stats collector for every request. Greedy and beam reuse within one
request, while images never share mutable cache state. The command compares a
one-worker run with the requested worker count and fails on any prediction change.

The working example repeated the three synthetic test inputs across 24 requests
with four workers and a 1,024-byte state limit. Token IDs, scores and completion
flags matched serial decoding. Every request encoded its own image once and no
cache exceeded eight entries or 1,024 retained state bytes. Observed times were
37.407 ms serial and 31.446 ms concurrent, but this is not a throughput claim.
All 76 tests passed. Next observe process memory and bounded request queues.

## 2026-12-16: Bounded request submission

Use `iter_decode(model, rows, workers=4, max_pending=2)` to consume ordered predictions as they arrive. The iterator initially pulls at most two input rows and refills one slot when the caller resumes it. `decode_many` collects the same iterator into a list. Pending futures are cancelled on early close where possible, and running work finishes before shutdown. A slow leading request can delay later results. The window bounds submitted requests, while the existing cache settings bound per-request state. The regression example observed two input pulls before the first output and matched all 12 serial results. All 77 tests passed. Next measure resident memory under sustained load.

## 2026-12-17 Snapshot streamed caption inputs

The dispatcher copies each feature row before submitting it to a worker. A generator can now refill the same NumPy array on every iteration and each worker still receives the pixels from its own input. Run `python -m unittest discover -s tests -p test_concurrent.py` to reproduce the 12-row buffer reuse check. All 78 tests passed. Each pending request holds one feature copy, so the next step is measuring resident memory under sustained load.

## 2026-12-18 Measure peak RSS during streamed decoding

On Linux, run `python -m captioning.stream_memory --checkpoint MODEL.npz --manifest examples/rgb_dataset/manifest.json --workers 4 --requests 1000 --max-pending 4`, using a spatial checkpoint from the setup above. Repeat in a fresh process with `--max-pending 128`. The probe cycles through synthetic test features, hashes each ordered result and discards it. One local comparison returned identical digests. Peak RSS went from 27,516 to 27,900 KiB with a window of 4 and from 27,520 to 28,416 KiB with a window of 128. Peak RSS includes imports, model data and allocator effects. A single comparison cannot isolate queue memory. All 79 tests passed. Next repeat across fresh processes and report the spread.

## 2026-12-19 Repeat streaming RSS probes in fresh processes

Add `--repetitions 3` to the Linux command above. A fresh Python process loads the same checkpoint and fixture for each repetition. The parent checks that all output digests agree and reports the individual samples, range and median. For 1,000 requests per run with four workers and four pending slots, the peaks were 28,648, 28,532 and 28,904 KiB. All digests matched and all 80 tests passed. Process startup, allocator behaviour and shared libraries contribute to these peaks. Next compare repeated samples across queue depths.

## 2026-12-20 Compare queue depths in fresh processes

On Linux, add `--requests 500 --repetitions 3 --compare-windows 4 128` to the probe command. The parent runs each depth in fresh processes and checks one ordered output digest across all six runs. With four workers, median peak RSS was 28,576 KiB at depth 4 (28,448 to 28,672) and 29,216 KiB at depth 128 (29,088 to 29,220). All digests matched and 80 tests passed. These are synthetic process peaks on one host. Next measure latency and memory together.

## 2026-12-21 Report elapsed time alongside peak memory

The Linux probe now times the complete stream, including queueing, decoding and hashing, after model and fixture loading. Reuse the command above with `--requests 500 --repetitions 3 --compare-windows 4 128`. The four-slot median was 805.8 ms and 28,452 KiB. The 128-slot median was 699.4 ms and 28,972 KiB. All six output digests matched and 80 tests passed. Elapsed ranges overlapped (697.5 to 825.6 ms and 683.1 to 748.2 ms), and these were whole-stream samples on one host. Next interleave queue depths and measure per-request latency.

## 2026-12-22 Interleave queue depths in memory benchmarks

The comparison rotates which depth runs first in each repetition and records the actual execution order. This reduces the chance that all samples for one depth run during the same period of host activity. With `--requests 250 --repetitions 3 --compare-windows 4 128`, the order was 4, 128, 128, 4, 4, 128. All six synthetic outputs matched. Median elapsed time and peak RSS were 629.2 ms and 28,352 KiB at depth 4, and 541.6 ms and 28,916 KiB at depth 128. All 80 tests passed. This is a small whole-stream comparison on one host. Next measure per-request latency.

## 2026-12-23 Measure ordered request delivery latency

The Linux probe measures each request from its input snapshot through ordered delivery. This includes queue time and waiting for earlier results. Run the existing probe with `--requests 250 --compare-windows 4 128`. On one synthetic run per depth, median and p95 were 4.38 and 7.19 ms at depth 4, and 132.96 and 236.48 ms at depth 128. Outputs matched and 80 tests passed. These timings include consumer pacing, and the probe stores one timing sample per request for exact quantiles. Next repeat the comparison and report the spread.

## 2026-12-24 Summarize tail latency across benchmark runs

Run the Linux probe with `--requests 150 --repetitions 3 --compare-windows 4 128`. The summary gives the median and range of the individual runs’ p95 delivery latencies. Depth 4 had a median p95 of 10.97 ms (9.67 to 13.79), and depth 128 had 180.50 ms (177.95 to 211.73). All ordered outputs matched and 80 tests passed. This is a per-run summary on one synthetic host. Next measure decode time separately from ordered delivery.

## 2026-12-27 Measure decode time inside each worker

Run the probe above with `--requests 150 --compare-windows 4 128`. The optional timing callback reports wall time inside the decoder, excluding time spent waiting for a worker or earlier output. Median decode and delivery times were 1.62 and 6.94 ms at depth 4, and 1.55 and 190.34 ms at depth 128. Outputs matched and 80 tests passed. This is a synthetic run on one host. Next repeat with different worker counts.

## 2026-12-28 Compare decoder worker counts at fixed queue depth

Run the existing Linux probe with `--requests 150 --max-pending 4 --compare-workers 1 4`. The parent keeps queue depth fixed and creates a fresh process for each worker count, checking that ordered output digests agree. In one synthetic comparison, 1 worker took 238.65 ms with 9.01 ms p95 delivery, and 4 took 367.69 ms with 24.54 ms p95 delivery. Digests matched and 80 tests passed. One sample per setting gives no general scaling estimate. Next repeat with more worker counts and report variation.

## 2026-12-29 Report decode timing variation across repetitions

Run the Linux probe with `--requests 150 --repetitions 3 --max-pending 4 --compare-workers 1 4`. The summary reports the median and range of per-run decode medians. On this synthetic host, one worker measured 1.024 ms (1.013 to 1.069), and four workers measured 1.087 ms (1.071 to 1.162). All six output digests matched and 80 tests passed. These are decoder wall times on one host. Next compare stream throughput across fixture sizes.

## 2026-12-30 Report stream throughput across request counts

Throughput divides completed requests by full stream time and reports the median and range across repetitions. Run the Linux probe with `--requests 75 --repetitions 3`, then with `--requests 300 --repetitions 3`. With four workers and four pending slots, median throughput was 709 and 861 requests per second, respectively. All 80 tests passed. Each run cycles the same synthetic fixture. This is a stream-length comparison on one host. Next vary the actual fixture size.

## 2026-12-31 Control fixture rows in streaming benchmarks

Run the Linux probe with `--requests 150 --repetitions 3 --fixture-rows 1`, then repeat with `--fixture-rows 2`. The CLI cycles the first N test rows and records how many rows were actually used. It rejects counts greater than the test split. Median throughput with four workers and four pending slots was 807.8 and 819.9 requests per second on this host. The synthetic runs verify output equality within each setting. All 80 tests passed. Next test a larger fixture.

## 2027-01-01 Select a test fixture starting row

Use `--requests 150 --fixture-rows 1 --fixture-offset 0 --repetitions 2`, then use offset 1. The offset is zero-based and reported in each child result. The loader rejects offsets outside the test split. On this synthetic host, median rates were 513.8 and 478.3 requests per second. Digests matched within repetitions and differed between the selected rows. All 80 tests passed. Next compare larger contiguous slices.

## 2027-01-02 Verify fixture identity across benchmark runs

The probe fingerprints the ordered fixture rows actually used, independently of the output digest. It hashes row shapes and canonical float64 bytes after timing, so fingerprinting stays outside the measured interval. Run with `--requests 150 --fixture-rows 2 --compare-workers 1 4`. Both synthetic settings shared fixture and output digests and measured 517 and 497 requests per second on this host. All 80 tests passed. Next record checkpoint identity alongside fixture identity.

