# Bounded cache pressure diagnostics

## Problem

The spatial prefix cache had a size limit and output-equivalence tests, but its
live occupancy, ancestor reuse and eviction cost were invisible. That makes a
small cache hard to tune and can hide repeated recurrent work under branching
beam-search prefixes.

## Current behaviour

`cached_decoder(..., stats={})` optionally fills an empty dictionary with image
encodes, requests, exact hits, ancestor hits, cold starts, recurrent steps,
evictions and peak entries. The option does not change scores or the existing
default API. A nonempty or non-dictionary collector is rejected so old numbers
cannot be mixed into a new inference session.

The pressure command builds two deterministic branches up to 13 tokens, visits
their prefixes in alternating order, revisits several prefixes, and checks every
cached score array against uncached replay:

```bash
python -m captioning.cache_pressure --checkpoint artifacts/cache-model/model.npz --manifest examples/rgb_dataset/manifest.json --capacities 1,8,64 --length 12
```

## Recorded result

The December 13 example used the same 40-update synthetic spatial checkpoint and
30 requests. Capacity 1 peaked at one entry, evicted 217 states and performed 218
recurrent steps. Capacity 8 peaked at eight, evicted 28 and performed 36 steps.
Capacity 64 retained the 25 distinct states, performed 25 steps and had no
evictions. Each mode encoded the image once, and every output exactly matched
uncached replay. The raw report is in
[reports/cache_pressure.json](reports/cache_pressure.json).

## Tradeoffs and limits

A larger cache reduced reconstruction in this authored branch schedule, but the
report does not measure memory bytes, concurrent requests or production traffic.
The collector is a mutable diagnostic intended for one decoder session in one
thread. Prefix states contain NumPy arrays, so entry count is not a universal
memory estimate. Next add byte estimates and an application-level cache budget.
