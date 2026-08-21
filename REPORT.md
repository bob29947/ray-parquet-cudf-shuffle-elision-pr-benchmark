# Metadata-aware GPU `map_groups` benchmark report

## Outcome

The natural, identical application flow is accelerated by a general Ray Data
backend:

```text
read_parquet -> map_batches -> groupby -> map_groups -> write_parquet
```

The strongest completed paired steady-state cohort is 2x v3: 383,915,152 input
rows, eight logical ranges, and four GPUs. Base Ray's median pipeline time was
106.398 seconds and modified Ray's was 11.219 seconds, a 9.48x ratio. The
additional full-v3 copy relative to the exact 1x cohort cost 33.566 seconds on
base and 3.326 seconds on modified Ray, a 10.09x marginal ratio.

The modified backend scales to 4x v3 in a 17.230-second median and adds each of
the third and fourth copies at an average cost of 3.005 seconds. Stock Ray did
not complete the 4x workload in three attempts, so no 4x paired speedup is
reported.

## Four-node g6 cloud result

An exact-same-code S3-to-S3 pair was also run on two sequential fresh clusters,
each with four `g6.4xlarge` nodes, 64 Ray CPUs, and four NVIDIA L4 GPUs. The
full train object contains 191,957,576 rows in 184 row groups. Each arm ran one
cold pipeline followed by three complete warm pipelines in the same Ray
runtime; every repetition included lazy construction, S3 read, tokenize,
group/map-groups, and durable S3 Parquet write.

| Measurement | Base Ray | Modified Ray | Speedup |
|---|---:|---:|---:|
| Cold pipeline | 57.988 s | 15.672 s | 3.700x |
| Cold application E2E | 59.054 s | 16.741 s | 3.527x |
| Warm pipeline median | 53.682 s | 8.543 s | 6.284x |
| Warm pipeline min/max | 53.563 / 56.087 s | 8.347 / 8.868 s | — |

The paired gates prove identical application source, callable contract, argv,
semantic configuration, non-Ray dependencies, cluster shape, input object,
and logical output. All eight outputs contain 614,874 `uint16[4096]` rows with
digest `b91b1825bacb10718a0a8aec60bc2087be3355451ea3a8df05480ea88e25a44b`.
Base Ray selected CPU hash-shuffle map/reduce. Modified Ray selected
`ParquetRangeMapGroups -> Write` with native S3/KvikIO reads, 1.0165x scan
amplification, and no shuffle or fallback.

The cloud pair uses base commit `85bdbaa879fc6a78c5d80256bb677fe2fb297430`
and modified commit `7a64e72796ce221c7776da2d997a94b235b97ca8`.
The application, argv, and semantic-configuration SHA-256 values are
`409119ff41c278e16579c834fb203703235c8ae16f81a81af2eb1425cf2d2070`,
`c66097b44fc463a7a9dfe0965488cc4d46af194132f276444cc1f8a5c76c9dc5`,
and `9e30d89e6c3fb43218df3598bb9e19f938c67e5e1e28afc2351765b603f4c3b2`.
The complete machine-readable result is under
`artifacts/cloud/20260702T230106Z-7a64-hash/summary.json`.

“Cold” means the first full application pipeline on a fresh cluster/runtime
after an identical short-lived per-node KvikIO smoke actor; AWS provisioning
and post-run digest validation are excluded. Warm repetitions still construct
a new dataset and fused actor pool, and still read and write S3. The modified
physical files are smaller (1.591 GB in 37 files versus 1.935 GB in 40 files)
because the same config activates modified Ray's packed-tensor writer; logical
schema, values, count, and digest are identical. This is therefore a whole-Ray
backend result, not an isolated groupby microbenchmark.

The four-host stock result is faster than the earlier single-host local stock
result, but those environments are not a controlled A/B. Four cloud hosts have
independent CPU, memory, PCIe, object-store, and network domains. Only the
within-cloud base/modified ratios are directly comparable. The cloud cohort
does not meet the earlier 10x hash target, and it does not include a GPU-shuffle
control.

## What “steady state” means

The benchmark does not call a second complete pipeline “steady state.” Instead,
one large fresh-runtime pipeline contains more logical ranges than GPU workers.
Four fixed GPU actors initialize once, process their first four ranges, and are
then reused for later waves. Runtime startup and actor initialization are
therefore amortized naturally as input size grows.

Pipeline time measures the unchanged read/tokenize/group/map-groups/write call.
Fresh-runtime end-to-end time additionally includes Ray startup before that
call. The later output inventory and canonical digest scan are correctness
work and are excluded from both metrics.

## Timing evidence

All reported timing cohorts used 64 CPU cores, four 32-GiB V100s, zstd level 1,
and a 2,097,152-row tokenizer batch. Brackets show min/max around the median.

| Cohort | Base pipeline | Modified pipeline | Input throughput (base / modified) | Ratio |
|---|---:|---:|---:|---:|
| 1x v3, 4 ranges / 4 workers | 72.833 s [72.240, 75.554] | 7.893 s [7.817, 8.302] | 2.636 / 24.320 M rows/s | 9.23x |
| 2x v3, 8 ranges / 4 reused actors | 106.398 s [106.278, 106.430] (3/5 successful) | 11.219 s [10.925, 11.573] (3/3) | 3.608 / 34.219 M rows/s | 9.48x |
| 4x v3, 16 ranges / 4 reused actors | no completed run (0/3) | 17.230 s [16.996, 17.426] (3/3) | n/a / 44.565 M rows/s | n/a |

For 2x v3, fresh-runtime end-to-end medians are 111.213 seconds base and
16.011 seconds modified, a 6.95x ratio. For 4x v3, the modified fresh-runtime
end-to-end median is 22.002 seconds [21.800, 22.140].

The 1x-to-2x deltas are:

- base: `106.398329 - 72.832654 = 33.565675` seconds;
- modified: `11.219331 - 7.892834 = 3.326497` seconds;
- marginal ratio: `33.565675 / 3.326497 = 10.0904x`.

This is slope evidence, not a formal paired total-runtime gate. The 1x cohort
used an earlier application parser and modified wheel, although each 1x arm was
internally exact-same-code and the four-range fast path is unchanged. The 2x
row is the strongest exact paired result.

The modified 2x-to-4x delta is 6.010246 seconds for two more complete copies,
or 3.005123 seconds per copy and 63.877 million marginal input rows per second.

## Same-code and correctness evidence

Both wheels execute the same `benchmark_app.py`, callable contract, argv,
projection, tokenizer, group UDF, resources, and writer settings. The
application calls normal `groupby(...).map_groups(...)` and contains no Ray
version branch. Experimental structural metadata is declared on the shared
callables; stock Ray ignores it and modified Ray validates it.

The gated 2x cohort records:

- application SHA-256:
  `43771b6817127684f205e6644929b283695582fdd4ebc930de1eddd49c04e30e`;
- callable contract SHA-256:
  `a2e3cd85b52b57bf8853b6094ae6b44be600376d6cb814565163293dc225c900`;
- argv SHA-256:
  `d3256a45dff713eaeae4452b7807328d735f73587339168634f36ab956128f9f`;
- semantic configuration SHA-256:
  `862cd423ec8f29283eedeca3584fba475bbc4c89940c6a82ff33e9bf34f0404d`;
- input inventory SHA-256:
  `d520af39ef8efda0e2b9dfd176638c22c61d363a3a46d7e3e415b60a8e71de6f`.

All six successful 2x outputs contain 1,229,748 rows with dtype `uint16`, fixed
shape `[4096]`, and canonical order-independent digest
`cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85`.
The harness verifies identical workload and runtime fingerprints, the expected
base hash-shuffle plan, the optimized no-shuffle plan, worker reuse, and the
logical digest.

The 4x source is the same, with argv SHA-256 `ed358b2bdc2f7f763a79b7057127d89b320dd4e9771d9666f3e9acdb9be2c354`,
semantic configuration SHA-256 `33c8aced5ab6ae13151df4aef60fe538fa331c9fea1232be9f89229459d851cc`,
and input inventory SHA-256 `3b32fe510fae1ef3a120da02f63b2d08b32df6cc07bcc3cd8a64e4d101088a84`.
The three modified outputs contain exactly 2,459,496 tensors and share digest
`e1402b1567e7f24219c020125397c6b2f3f51323c3e364ebbd3dac2285e18315`.

Stock Ray failed all three exact 4x attempts at Arrow-to-cuDF conversion with
`cudaErrorInvalidValue`. A separate otherwise-identical stock-Ray trial with
the batch halved to 1,048,576 rows also failed. Because stock produced no 4x
output, cross-Ray logical equality and a paired ratio are explicitly
unevaluated at that size.

## Selected physical plan

For 1x, where partitions equal workers, modified Ray retains a lower-latency
task backend. For 2x and 4x it selects:

```text
ParquetRangeMapGroups(User, partitions=N, amplification=1.017, skew=1.011)
  -> Write
```

The scaled execution backend is a fixed four-actor GPU pool with one in-flight
range per actor, no actor restart, and no task replay. The 2x plan assigns two
ranges per actor; the 4x plan assigns four. Reused ranges report zero worker,
RMM, tokenizer, and group-UDF initialization. There is no hash shuffle, GPU
shuffle, fallback operator, or intermediate CPU materialization between the
matched stages.

The worker directly reads selected projected Parquet row groups with cuDF,
filters exact bounds, calls the same tokenizer in its original batch size,
validates row count and elementwise partition-key preservation, sorts by
`User/Card`, invokes the same declared partition-equivalent group callable,
and emits ordinary bounded Ray blocks for the unchanged Parquet writer.

## General Ray changes

The branch adds reviewable Ray Data layers rather than benchmark-specific
logic:

1. A source-neutral range metadata model and planner with integral-statistic,
   null, overlap, amplification, skew, memory, and immutable-file guards, plus
   a Parquet V1 adapter and V2 seam.
2. A first-class logical `MapGroups` operator whose ordinary lowering preserves
   existing repartition-plus-map behavior.
3. Fail-closed matching for direct local Parquet, a fixed GPU actor
   `map_batches`, composite group keys, synchronous GPU `map_groups`, compatible
   resources, and explicit row/partition preservation contracts.
4. Fused local cuDF execution with a task backend for one range per worker and
   reusable pinned GPU actors for multiple range waves.
5. Bounded output blocks, byte-stream-split packed tensor Parquet encoding,
   and plan, fallback, range, timing, GPU-memory, initialization, and
   host-transfer observability.
6. Scheduler fixes that avoid stranding resources and dataset-construction
   work that previously occurred synchronously on the driver.

Unsupported metadata, options, contracts, resources, or estimates fall back
before execution. Runtime UDF, OOM, and file-identity failures propagate once
without replaying side-effecting application code.

## Provenance

The exact-head pair is:

- base commit `85bdbaa879fc6a78c5d80256bb677fe2fb297430`, wheel SHA-256
  `c6a1720530a61f75710ed1fba260d0d0befd2cf9b2e568c68a893c633d627245`;
- modified commit `0443795904e403fe0cc3e9fd35a9d61a1910aeee`, wheel SHA-256
  `26e365a5b688aab87d5d3ad379ca4e6860959e8453b0290ade413286af6b6e3b`.

Both environments use the same RAPIDS 25.12 explicit lock and hashed Python
runtime lock. The exact-head archive was produced as a Python overlay because
the changes are Python-only: all changed production Python files match branch
HEAD, the installed environments, and wheel byte-for-byte; 13 native/ELF
payloads match the seed wheel; and all 2,674 RECORD payloads were audited.

Focused Ray planner/selector/backend tests pass (142 tests), including a real
four-range/two-actor V100 equality and reuse test. The dependency-light
external harness suite passes 55 tests.

## Historical x2 single-batch observation

A separate historical x2/single-batch cloud observation, retained for the
presentation cohort, measured warm pipeline medians of **110.570 s** for stock
Ray and **14.199 s** for the optimized range-partition pipeline: **7.787x**
faster and **87.2%** less elapsed time.  Its receipt records identical
application arguments and source, cluster shape, input inventory, non-Ray
dependencies, semantic configuration, and logical output
(`1,229,748` rows with matching digest).

This observation is not the stability-tuned four-node headline above.  The
sanitized machine-readable receipt is
[cloud-x2-single-b1m-summary.json](benchmark/review_artifacts/cloud-x2-single-b1m-summary.json).

## Acceptance boundary

- Exact same-code/config and logical-digest gates pass for the 2x hash pair.
- The modified plan contains no shuffle and demonstrates actor reuse.
- The valid paired 2x total pipeline ratio is 9.48x, below the requested 10x
  total-runtime gate.
- The measured 1x-to-2x marginal ratio is 10.09x, and modified 2x-to-4x scaling
  remains near 3 seconds per additional v3 copy.
- The 4x base is a reliability failure, not a timing result; no speedup is
  inferred from failed elapsed time.
- The base four-rank GPU-shuffle smoke control timed out in UCXX `setup_root`
  on 4,000 rows. No 2x/full-v3 GPU-shuffle timing followed, so that gate is
  unevaluated.
- The scaled artifact cohorts cover train; val and test were not rerun.

The historical 37.6x direct-actor result and approximately 3.03-second
prewarmed direct-path stopwatch remain engineering references only. They used
a different execution boundary and do not establish same-code Ray speed.

Consolidated evidence is in:

- `artifacts/exact-head-c6de-hash-fresh-v3/results/hash-fresh-summary.json`;
- `artifacts/exact-head-04437-steady-x2-v3-combined/results/steady-summary.json`;
- `artifacts/exact-head-04437-steady-x4-v3-combined/results/steady-summary.json`.
