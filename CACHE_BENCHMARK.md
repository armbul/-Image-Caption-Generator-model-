# Spatial cache timing benchmark

## Problem

Operation counts showed that the prefix cache does less work, but they did not
show whether the Python implementation is faster end to end. The benchmark runs
the same spatial checkpoint and test partition with cache use off and on.

## Reproduce

Train a checkpoint, then time it:

```bash
python -m captioning.dataset --architecture spatial --epochs 40 --manifest examples/rgb_dataset/manifest.json --output artifacts/cache-model
python -m captioning.benchmark --checkpoint artifacts/cache-model/model.npz --manifest examples/rgb_dataset/manifest.json --repeats 7 --warmups 2
```

Two warm-up pairs are excluded. Every measured round runs both modes, with the
order reversed on alternating rounds so one mode does not always run first.
The command compares token IDs, scores and completion flags and fails if they
differ. It reports every sample, each median and the median ratio. Tests inject
a fake clock to check the sample accounting without asserting machine speed.

## Recorded result

The December 11 CPU smoke run used a seed-7 spatial checkpoint trained for 40
updates, beam width 3, an 8-token cap and the three synthetic test images.
Uncached measurements in milliseconds were 13.881, 13.566, 14.704, 14.529,
13.581, 13.697 and 13.990. Cached measurements were 6.080, 6.020, 6.324,
7.001, 6.733, 6.107 and 6.618. The medians were 13.881 ms and 6.324 ms, a
2.195x ratio. All cached and uncached predictions were exactly equivalent.
The machine-readable output is in
[reports/cache_benchmark.json](reports/cache_benchmark.json).

## Limits

This is one short process-level measurement on tiny synthetic inputs. Python
startup and checkpoint loading occur inside each timed evaluation, so the result
does not isolate decoder-only latency or represent a warm service. It is not a
throughput, concurrency, GPU, energy or real-image benchmark. Timings can vary
with the machine and background load. A useful next step is an in-memory decoder
benchmark across beam widths, with enough work per sample to reduce timer noise.

## Warm in-memory beam-width matrix

The follow-up command loads the checkpoint and dataset once, then times only the
comparison work. It accepts unique positive beam widths and alternates cached and
uncached order inside every width:

```bash
python -m captioning.in_memory_benchmark --checkpoint artifacts/cache-model/model.npz --manifest examples/rgb_dataset/manifest.json --beam-sizes 1,3,5 --repeats 9 --warmups 2
```

On December 12, the same 40-update checkpoint and three synthetic records gave
these medians:

| Beam width | Uncached | Cached | Median ratio |
| --- | ---: | ---: | ---: |
| 1 | 4.915 ms | 1.833 ms | 2.682x |
| 3 | 11.664 ms | 3.146 ms | 3.708x |
| 5 | 17.014 ms | 4.711 ms | 3.611x |

Token IDs, accumulated scores and completion flags were exactly equal in every
cached and uncached pair. The raw nine-sample rows are stored in
[reports/in_memory_cache_matrix.json](reports/in_memory_cache_matrix.json).
One uncached width-five sample reached 32.182 ms, which illustrates why the report
keeps raw samples and uses medians. These measurements remain a synthetic CPU
smoke test. They do not predict multi-user latency or real-image model quality.
