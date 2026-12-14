# Cached spatial inference

The spatial decoder previously encoded the image and replayed every token in
the prefix for every score request. `cached_decoder(features)` encodes the
image once and returns a callback for greedy or beam search. It resumes from
the longest cached ancestor and computes the missing recurrent steps.
The cache holds at most 128 prefix states by default and evicts the least
recently used entries. Evicted states can be reconstructed from the initial
image state. Create a new callback for each image or after changing weights.
The callback is intended for one inference session in one thread.

From the repository root with the training dependencies installed:

```sh
python -m captioning.dataset --architecture spatial --manifest examples/rgb_dataset/manifest.json --output artifacts/spatial-cache
python -m captioning.evaluation --cache-spatial --checkpoint artifacts/spatial-cache/model.npz --manifest examples/rgb_dataset/manifest.json
python -m unittest discover -s tests
```

On the three synthetic test records, the cached and original reports were
identical. Both searches matched all three captions. Across greedy and
width-three beam, instrumentation counted 336 versus 75 recurrent steps and
75 versus 6 image encodes. These are operation counts on the bundled fixture.
Latency and real-image quality remain unmeasured. The CLI flag requires a
spatial checkpoint. Calls to the callback still number 75 across both searches.

All 65 tests passed locally. Added coverage checks both spatial modes,
eviction, branch reuse, invalid prefixes, and exact search equivalence.
The first end-to-end timing is documented in
[CACHE_BENCHMARK.md](CACHE_BENCHMARK.md). Next isolate in-memory decoder time
over varied beam widths and prefix lengths.

Optional per-session counters and the long-prefix pressure command are documented
in [CACHE_PRESSURE.md](CACHE_PRESSURE.md). The counters do not alter scores and
the pressure example compares every request with uncached replay.
Callers can additionally set `max_bytes` to limit retained hidden-state array
bytes. Entry and byte limits are enforced together.

For multiple images, do not share this mutable callback between threads. The
[concurrent inference helper](CONCURRENT_INFERENCE.md) creates one bounded cache
per request, preserves input order and checks its results against serial decoding.

