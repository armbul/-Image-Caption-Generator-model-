# Concurrent cached inference

## Problem and current behaviour

The spatial prefix cache is mutable. Sharing one cache callback between requests
would mix prefixes, counters and eviction pressure. `decode_many` instead creates
one `cached_decoder` closure for every image, then schedules those independent
requests on a bounded thread pool. Results retain input order even if workers
finish in another order.

Each request gets its own entry and byte limits. The model parameters are read
only during decoding. Greedy and beam search share the request-local cache because
they use the same image and weights. No cache is shared between images.

## Reproduce the working example

Train or reuse a spatial checkpoint, then run:

```bash
python -m captioning.concurrent \
  --checkpoint artifacts/spatial-cache/model.npz \
  --manifest examples/rgb_dataset/manifest.json \
  --workers 4 --requests 24 --beam-size 3 --max-bytes 1024
```

The command first decodes the same ordered inputs with one worker and then four.
It refuses to print success if token IDs, scores or completion flags differ. The
recorded local run processed 24 repeated synthetic test requests. Predictions
were equivalent, 24 request-local image encodes were recorded, and the largest
cache retained 1,024 hidden-state bytes across eight entries. Observed times were
37.407 ms serial and 31.446 ms with four workers.

Those timings are one tiny CPU run, not a throughput or scaling benchmark. Python
threads may not speed up other models, machines or request mixes. The useful result
is exact ordered equivalence plus seperate cache ownership, not the timing ratio.

## Tests, failures and tradeoffs

Tests cover 12 concurrent requests, serial equivalence, input ordering, unique
stats objects, byte-budget enforcement, bad worker counts, empty inputs and the
wrong model type. All 76 repository tests passed.

The helper is in-process and does not isolate a crashing model. It has no queue
limit, cancellation, admission control, batching or per-request deadline. Shared
model arrays must remain immutable while workers run. Full-process memory, Python
container overhead and service latency are not measured. Next work should observe
resident memory under sustained load before adding a service adapter.

## Bounded request submission

Use `iter_decode(model, rows, workers=4, max_pending=2)` to consume ordered predictions as they arrive. The iterator initially pulls at most two input rows and refills one slot when the caller resumes it. `decode_many` collects the same iterator into a list. Pending futures are cancelled on early close where possible, and running work finishes before shutdown. A slow leading request can delay later results. The window bounds submitted requests, while the existing cache settings bound per-request state. The regression example observed two input pulls before the first output and matched all 12 serial results. All 77 tests passed. Next measure resident memory under sustained load.

## Snapshot streamed caption inputs

The dispatcher copies each feature row before submitting it to a worker. A generator can now refill the same NumPy array on every iteration and each worker still receives the pixels from its own input. Run `python -m unittest discover -s tests -p test_concurrent.py` to reproduce the 12-row buffer reuse check. All 78 tests passed. Each pending request holds one feature copy, so the next step is measuring resident memory under sustained load.

## Measure peak RSS during streamed decoding

On Linux, run `python -m captioning.stream_memory --checkpoint MODEL.npz --manifest examples/rgb_dataset/manifest.json --workers 4 --requests 1000 --max-pending 4`, using a spatial checkpoint from the setup above. Repeat in a fresh process with `--max-pending 128`. The probe cycles through synthetic test features, hashes each ordered result and discards it. One local comparison returned identical digests. Peak RSS went from 27,516 to 27,900 KiB with a window of 4 and from 27,520 to 28,416 KiB with a window of 128. Peak RSS includes imports, model data and allocator effects. A single comparison cannot isolate queue memory. All 79 tests passed. Next repeat across fresh processes and report the spread.

## Repeat streaming RSS probes in fresh processes

Add `--repetitions 3` to the Linux command above. A fresh Python process loads the same checkpoint and fixture for each repetition. The parent checks that all output digests agree and reports the individual samples, range and median. For 1,000 requests per run with four workers and four pending slots, the peaks were 28,648, 28,532 and 28,904 KiB. All digests matched and all 80 tests passed. Process startup, allocator behaviour and shared libraries contribute to these peaks. Next compare repeated samples across queue depths.

## Compare queue depths in fresh processes

On Linux, add `--requests 500 --repetitions 3 --compare-windows 4 128` to the probe command. The parent runs each depth in fresh processes and checks one ordered output digest across all six runs. With four workers, median peak RSS was 28,576 KiB at depth 4 (28,448 to 28,672) and 29,216 KiB at depth 128 (29,088 to 29,220). All digests matched and 80 tests passed. These are synthetic process peaks on one host. Next measure latency and memory together.

## Report elapsed time alongside peak memory

The Linux probe now times the complete stream, including queueing, decoding and hashing, after model and fixture loading. Reuse the command above with `--requests 500 --repetitions 3 --compare-windows 4 128`. The four-slot median was 805.8 ms and 28,452 KiB. The 128-slot median was 699.4 ms and 28,972 KiB. All six output digests matched and 80 tests passed. Elapsed ranges overlapped (697.5 to 825.6 ms and 683.1 to 748.2 ms), and these were whole-stream samples on one host. Next interleave queue depths and measure per-request latency.

## Interleave queue depths in memory benchmarks

The comparison rotates which depth runs first in each repetition and records the actual execution order. This reduces the chance that all samples for one depth run during the same period of host activity. With `--requests 250 --repetitions 3 --compare-windows 4 128`, the order was 4, 128, 128, 4, 4, 128. All six synthetic outputs matched. Median elapsed time and peak RSS were 629.2 ms and 28,352 KiB at depth 4, and 541.6 ms and 28,916 KiB at depth 128. All 80 tests passed. This is a small whole-stream comparison on one host. Next measure per-request latency.

## Measure ordered request delivery latency

The Linux probe measures each request from its input snapshot through ordered delivery. This includes queue time and waiting for earlier results. Run the existing probe with `--requests 250 --compare-windows 4 128`. On one synthetic run per depth, median and p95 were 4.38 and 7.19 ms at depth 4, and 132.96 and 236.48 ms at depth 128. Outputs matched and 80 tests passed. These timings include consumer pacing, and the probe stores one timing sample per request for exact quantiles. Next repeat the comparison and report the spread.

## Summarize tail latency across benchmark runs

Run the Linux probe with `--requests 150 --repetitions 3 --compare-windows 4 128`. The summary gives the median and range of the individual runs’ p95 delivery latencies. Depth 4 had a median p95 of 10.97 ms (9.67 to 13.79), and depth 128 had 180.50 ms (177.95 to 211.73). All ordered outputs matched and 80 tests passed. This is a per-run summary on one synthetic host. Next measure decode time separately from ordered delivery.

## Measure decode time inside each worker

Run the probe above with `--requests 150 --compare-windows 4 128`. The optional timing callback reports wall time inside the decoder, excluding time spent waiting for a worker or earlier output. Median decode and delivery times were 1.62 and 6.94 ms at depth 4, and 1.55 and 190.34 ms at depth 128. Outputs matched and 80 tests passed. This is a synthetic run on one host. Next repeat with different worker counts.

## Compare decoder worker counts at fixed queue depth

Run the existing Linux probe with `--requests 150 --max-pending 4 --compare-workers 1 4`. The parent keeps queue depth fixed and creates a fresh process for each worker count, checking that ordered output digests agree. In one synthetic comparison, 1 worker took 238.65 ms with 9.01 ms p95 delivery, and 4 took 367.69 ms with 24.54 ms p95 delivery. Digests matched and 80 tests passed. One sample per setting gives no general scaling estimate. Next repeat with more worker counts and report variation.

## Report decode timing variation across repetitions

Run the Linux probe with `--requests 150 --repetitions 3 --max-pending 4 --compare-workers 1 4`. The summary reports the median and range of per-run decode medians. On this synthetic host, one worker measured 1.024 ms (1.013 to 1.069), and four workers measured 1.087 ms (1.071 to 1.162). All six output digests matched and 80 tests passed. These are decoder wall times on one host. Next compare stream throughput across fixture sizes.

## Report stream throughput across request counts

Throughput divides completed requests by full stream time and reports the median and range across repetitions. Run the Linux probe with `--requests 75 --repetitions 3`, then with `--requests 300 --repetitions 3`. With four workers and four pending slots, median throughput was 709 and 861 requests per second, respectively. All 80 tests passed. Each run cycles the same synthetic fixture. This is a stream-length comparison on one host. Next vary the actual fixture size.

## Control fixture rows in streaming benchmarks

Run the Linux probe with `--requests 150 --repetitions 3 --fixture-rows 1`, then repeat with `--fixture-rows 2`. The CLI cycles the first N test rows and records how many rows were actually used. It rejects counts greater than the test split. Median throughput with four workers and four pending slots was 807.8 and 819.9 requests per second on this host. The synthetic runs verify output equality within each setting. All 80 tests passed. Next test a larger fixture.

## Select a test fixture starting row

Use `--requests 150 --fixture-rows 1 --fixture-offset 0 --repetitions 2`, then use offset 1. The offset is zero-based and reported in each child result. The loader rejects offsets outside the test split. On this synthetic host, median rates were 513.8 and 478.3 requests per second. Digests matched within repetitions and differed between the selected rows. All 80 tests passed. Next compare larger contiguous slices.

## Verify fixture identity across benchmark runs

The probe fingerprints the ordered fixture rows actually used, independently of the output digest. It hashes row shapes and canonical float64 bytes after timing, so fingerprinting stays outside the measured interval. Run with `--requests 150 --fixture-rows 2 --compare-workers 1 4`. Both synthetic settings shared fixture and output digests and measured 517 and 497 requests per second on this host. All 80 tests passed. Next record checkpoint identity alongside fixture identity.
