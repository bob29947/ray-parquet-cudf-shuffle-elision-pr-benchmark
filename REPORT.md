# Metadata-aware GPU `map_groups` benchmark report

## Outcome

The natural, identical application flow is now accelerated by a general Ray
Data backend:

```text
read_parquet -> map_batches -> groupby -> map_groups -> write_parquet
```

On the full v3 train split, the fresh-cohort median pipeline time fell from
74.200 seconds on base Ray to 9.164 seconds on the measured modified Ray wheel,
an 8.10x ratio of medians. Fresh-runtime end-to-end time fell from 78.981 to
13.964 seconds, or 5.66x. This is substantial but does not pass the requested
10x pipeline gate.

## Timing evidence

Three fresh processes were measured per arm on the same 64 CPU cores and four
32-GiB V100s. Every trial used zstd level 1 and a 2,097,152-row tokenizer batch.

| Metric | Base median (min/max) | Modified median (min/max) | Ratio of medians |
|---|---:|---:|---:|
| Pipeline | 74.200 (72.785/74.644) s | 9.164 (8.886/9.352) s | 8.0965x |
| Fresh-runtime end to end | 78.981 (77.575/79.567) s | 13.964 (13.733/14.090) s | 5.6558x |

One additional pair was measured after one complete warmup in the same Ray
process: 69.557 seconds base versus 8.586 seconds modified, or 8.1012x. This is
one pair and is not presented as a warm median.

Tenfold pipeline speedup would require a modified median no greater than
7.419954 seconds. The observed median is 1.744411 seconds, or 23.51%, above that
threshold.

## Same-code and correctness evidence

Both wheels ran the same `benchmark_app.py`, the same callable contract, and
the same arguments. The application passes `build_sequences_gpu` to the normal
`map_groups` API on both versions. Its optional partition-equivalence metadata
is part of the same shared source: base Ray ignores it and modified Ray validates
and consumes it.

- Application SHA-256:
  `25c9c87cd3ba4b00182c56f322eefcada1588efbbda7c9543a1d5bbfa93d23f5`
- Contract SHA-256:
  `a2e3cd85b52b57bf8853b6094ae6b44be600376d6cb814565163293dc225c900`
- Fresh argument SHA-256:
  `aea8fd87e24737f9c0553cd0bcd1bde4d4a3877468a4acf70022375efbb81d2a`
- Warm argument SHA-256:
  `685ecba61a067c57e0be4fa049405baf48977d5ecdb4d4c5c074b5f0b5014706`
- Input inventory SHA-256:
  `0c2ce70021c356b7d29726d851f82fe0226cf9ce2b0c11978bc54fa8f7549fe8`

Every measured result has 614,874 rows, dtype `uint16`, fixed shape `[4096]`,
and canonical order-independent digest
`b91b1825bacb10718a0a8aec60bc2087be3355451ea3a8df05480ea88e25a44b`.
Physical Parquet bytes differ, as permitted: the modified packed-tensor writer
produced 1,644,068,684 bytes versus 1,935,439,757 bytes for base Ray.

## Selected physical plan

Every headline modified trial selected exactly:

```text
ParquetRangeMapGroups(User, partitions=4, amplification=1.017, skew=1.011)
  -> Write
```

There is no hash shuffle, GPU shuffle, or fallback operator. The planner reports
`task_pool` execution, `partition_v1`, 1.0165 scan amplification, 1.0108 load
skew, and 0.017 seconds of footer planning. Four partition calls cover 10,717
logical groups and 191,957,576 tokenized rows; the ordinary per-group callable
is invoked zero times on this selected path. Peak worker GPU memory was 18.63 GB
against a 24.05 GB planner budget.

## General Ray changes

The Ray branch adds reviewable layers rather than embedding this benchmark:

1. A source-neutral range metadata model and planner with statistics, overlap,
   skew, memory, and immutable-file guards, plus a Parquet V1 adapter seam.
2. A first-class logical `MapGroups` operator whose ordinary lowering preserves
   existing behavior.
3. Fail-closed structural matching for a row-preserving partition key and an
   optional strict, side-effect-free partition-equivalence protocol.
4. Task-backed fused local cuDF execution, bounded Ray output blocks, packed
   fixed-tensor Parquet encoding, and plan/worker observability.

Unsupported metadata, options, contracts, resources, or estimates fall back
before execution. Runtime UDF, OOM, and file-identity failures propagate without
replaying side-effecting code.

## Provenance and limitations

The measured pair is base commit
`85bdbaa879fc6a78c5d80256bb677fe2fb297430` and modified commit
`798b89e9cebeee55daa927f35b558415b15cefa3`. Their wheel hashes are respectively
`c6a1720530a61f75710ed1fba260d0d0befd2cf9b2e568c68a893c633d627245`
and `343505a238393026b3b9fa0e0e02bf57644ae41c0e889afe3107ad2a8f26177f`.
Both use the same 184-package RAPIDS 25.12 lock.

The branch head is `e4ce7408b2868e2e97535e4fc0f222034125d430`. Two commits follow the measured
wheel. `5a9db085a4` makes protocol inspection fail closed before reading
attributes from a non-function callable; `e4ce7408b2` preserves the existing
logical optimizer behavior that removes a redundant repartition before
ordinary hash `map_groups`. The official exact-head wheel rebuild was
attempted, but Docker daemon access was denied, so no performance result is
attributed to the later head.

The base GPU-shuffle arm failed while initializing the four-rank UCXX pool:
`setup_root` timed out after 120 seconds before processing data. Consequently,
the requested GPU-shuffle 2x comparison is unevaluated. The final artifact
cohort covers the full train split only; val and test were not rerun. These two
facts, plus the 8.10x result, mean the original complete acceptance suite is not
passed.

The older 37.6x direct-actor result and approximately 3.03-second prewarmed
direct-path stopwatch are separate engineering references. They used a
different execution boundary and do not establish same-code Ray speed.
