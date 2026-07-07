# Parquet/cuDF shuffle-elision results

## Executive summary

On 2026-07-06 and 2026-07-07 UTC, the proof-of-concept Ray implementation
reduced the measured end-to-end Ray Data pipeline from **111.852 s to 19.305 s
on the 2x cold run (5.794x)** and from a **105.687 s stock warm median to a
15.387 s candidate warm median (6.869x)**. A cold 2x/3x/4x scaling study then
measured a **10.313x primary marginal speedup** from 3x to 4x: one additional
191,957,576-row dataset copy cost stock Ray 49.814 s and candidate Ray 4.830 s.

The headline 2x comparison used one stock-first cohort. Stock Ray and candidate
Ray each ran on a separate fresh four-node AWS cluster. Every one of its eight
trials produced the same canonical output digest. The 3x and 4x extensions each
used one additional cold-only stock-first pair on fresh clusters and reproduced
identical outputs between arms. Stock executed its ordinary hash shuffle;
candidate executed exactly one `ParquetCudfShuffleElision` operator and no
exchange.

These numbers demonstrate the value of the narrow proof of concept on this
workload. They are not a claim that every Parquet `map_groups` workload will
receive the same improvement. See [Limitations](#limitations).

## Headline results

| Phase | Stock Ray | Candidate Ray | Speedup |
|---|---:|---:|---:|
| Cold, one run per arm | 111.852 s | 19.305 s | **5.794x** |
| Warm, median of three per arm | 105.687 s | 15.387 s | **6.869x** |
| All four runs, median per arm | 106.698 s | 15.645 s | **6.820x** |

Raw pipeline times were:

| Trial | Phase | Stock Ray | Candidate Ray |
|---:|---|---:|---:|
| 0 | Cold | 111.852 s | 19.305 s |
| 1 | Warm | 105.687 s | 15.121 s |
| 2 | Warm | 94.821 s | 15.387 s |
| 3 | Warm | 107.709 s | 15.902 s |

`pipeline_elapsed_s` starts immediately before construction of the lazy Ray
Data pipeline and stops immediately after `Dataset.write_parquet()` returns.
It therefore includes planning, Parquet input, tokenization, grouping or
shuffle elision, sequence construction, and output writing. It excludes
cluster creation, `ray.init()`, the post-run digest scan, result serialization,
and cluster teardown. "Cold" means the first complete timed pipeline on a fresh
cluster; it does not mean a rigorously empty data cache because the mandatory
KvikIO preflight reads row group zero on every node first.

## Cold steady-state scaling

The marginal slope asks how much additional timed pipeline work one additional
dataset copy costs. With

```text
T(N) = F + N/R
R_marginal = (N2 - N1) / (T2 - T1)
```

the fixed startup term `F` cancels. One copy contains 191,957,576 input rows
and produces 614,874 output rows. Only the first complete pipeline on each
fresh cluster was used:

| Scale | Input rows | Partitions | Stock cold | Candidate cold | Total speedup |
|---:|---:|---:|---:|---:|---:|
| 2x | 383,915,152 | 8 | 111.852 s | 19.305 s | 5.794x |
| 3x | 575,872,728 | 12 | 146.916 s | 23.159 s | 6.344x |
| 4x | 767,830,304 | 16 | 196.731 s | 27.989 s | 7.029x |

The predeclared primary interval is 3x to 4x, the two newly collected scale
points. Stock took an additional 49.814395 s, while candidate took an
additional 4.830236 s. This is 3.853 million input rows/s for stock and 39.741
million input rows/s for candidate, or a **10.313x marginal speedup**.

The other finite-difference intervals are consistent with the primary result:

| Interval | Stock seconds/copy | Candidate seconds/copy | Stock M input rows/s | Candidate M input rows/s | Marginal speedup |
|---|---:|---:|---:|---:|---:|
| 2x -> 3x | 35.064 | 3.854 | 5.474 | 49.812 | 9.099x |
| **3x -> 4x (primary)** | **49.814** | **4.830** | **3.853** | **39.741** | **10.313x** |
| 2x -> 4x | 42.439 | 4.342 | 4.523 | 44.210 | 9.774x |

Stock retained a 1,048,576-row tokenizer batch at all three scales; the known
read failure did not occur, so the 524,288-row fallback was never used.
Candidate retained its tuned 2,097,152-row batch. Apart from the documented
batch-size difference, the arms used matching workload, dependency, input,
cluster, and writer configuration at each scale. Partition count scaled with
copies so each partition represented the same input-row target.

At every scale, stock and candidate matched exactly on output row count, shape,
type, and sorted-row digest. The 3x digest was
`c4ac664b28df13f2501546d3b5d139ef3770d010564a19fc838278252957ee73`;
the 4x digest matched the predeclared canonical value
`e1402b1567e7f24219c020125397c6b2f3f51323c3e364ebbd3dac2285e18315`.
Every stock scale point contained its expected hash exchange, while every
candidate point contained one optimizer operator and no exchange.

There is one cold observation per arm per scale. These values are direct
finite-difference measurements, not a statistical-confidence claim or a fitted
asymptotic throughput model.

## What was compared

### Ray revisions and wheels

Both arms used full CPython 3.11 wheels built natively from the stated Git
revision. The runner also rejects a reported cross-revision Python overlay when
an `overlay-report.json` is present.

| Arm | Ray commit | Wheel SHA-256 |
|---|---|---|
| Stock | [`2741c6461d2bd3e5ff114af67be7a1190453dadd`](https://github.com/ray-project/ray/commit/2741c6461d2bd3e5ff114af67be7a1190453dadd) | `fee51e2415cb4f4f46fb81d23ad0ff557600f8278c7aefc782cf2b7301668dea` |
| Candidate | [`2fd0d744099e66a614a597f8f22adfd3ee374339`](https://github.com/bob29947/ray/commit/2fd0d744099e66a614a597f8f22adfd3ee374339) | `40f7d93d2132b0b157e0877b0073ad5c5576ef92b3c25af2f0e69a36e69062d0` |

Both wheels report Ray `3.0.0.dev0`. The candidate commit has the stock commit
as its exact parent.

### Dataset

| Property | Value |
|---|---|
| Input | `s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/input/steady-v3-x2-single/train.parquet` |
| Objects | One Parquet object |
| Object size | 4,664,891,487 bytes (4.345 GiB) |
| Input rows | 383,915,152 |
| Projected columns | 12 |
| Group keys | `User`, `Card` |
| Output rows | 1,229,748 |
| Output value | `input_ids`, shape `[4096]`, `uint16` |
| Logical tensor payload | 10,074,095,616 bytes (9.382 GiB) |
| Sequence chunk size | 315 transactions |
| Merchant hash size | 2,000 buckets |

The same object size, modification identity, and path were recorded in every
trial.

### Pipeline

Both arms executed the same [`pipeline.py`](pipeline.py) and
[`workload.py`](workload.py):

```python
ray.data.read_parquet(input, columns=PROJECTION) \
    .map_batches(OptimalCudfTokenizer, compute=four_gpu_actors, ...) \
    .groupby(["User", "Card"], num_partitions=8) \
    .map_groups(build_sequences_gpu, compute=four_gpu_tasks, ...) \
    .write_parquet(output, compression="zstd", ...)
```

The application detects the named `parquet_cudf_shuffle_elision` parameter.
Stock Ray does not expose it and receives no unknown argument. Candidate Ray
receives a `ParquetCudfShuffleElisionConfig` containing the partition UDF and
the declared cost model. No private attribute, Ray version check, hidden
`DataContext` switch, or writer modification selects the optimization.

The optimized arm does not merely delete exchange operators. It replaces the
ordinary Parquet read, tokenizer, hash exchange, and per-group invocation with
a range-driven operator that direct-reads S3 across four GPU actors and invokes
`build_sequences_partition_gpu` once per nonempty range. Stock continues to invoke
`build_sequences_gpu` once per group. Both UDF paths implement the same
application semantics and matched the canonical digest, but the reported
speedup measures the complete fused design and cannot be attributed to shuffle
removal alone.

The runner verified these source hashes in all eight results:

| Source | SHA-256 |
|---|---|
| `pipeline.py` | `df9cac8a2dcdda596286d4533b566c98c0f6b35a28d13c4e6e804528da46d034` |
| `workload.py` | `32796aea40ddccc73cb2318379803ef0696097731707bc0a7bc5824bc72c5353` |

## Cluster and software configuration

The stock arm completed before the candidate arm. Each arm received a new
cluster consisting of one head and three worker nodes.

| Property | Value |
|---|---|
| AWS region / availability zone | `us-west-2` / `us-west-2d` |
| Instance type | `g6.4xlarge` |
| Nodes per arm | 4 |
| Accelerator | 1 NVIDIA L4 per node, 4 total |
| Cluster resources | 64 CPUs, 4 GPUs |
| GPU workers | 4, each reserving 1 CPU and 1 GPU |
| Group partitions | 8 |
| Container | `rayproject/ray:2.55.1-py311` with the selected wheel installed |
| cuDF / RMM / KvikIO | `25.10.0` / `25.10.0` / `25.10.0` |
| CuPy / PyArrow / NumPy | `14.1.1` / `19.0.1` / `2.2.6` |
| Output | Parquet, Zstandard level 1, no dictionary or statistics |

Before timing, a node-affine preflight task ran on every GPU. Both clusters
proved exactly four live nodes, 64 CPUs, and four GPUs. All eight hostnames were
distinct across the two clusters. Every node enabled KvikIO remote I/O with 32
threads and 16 MiB tasks and read the same 1,048,576-row Parquet row group.

The two arms used the same dependency lock and recorded identical non-Ray
dependency versions.

```text
boto3       1.42.90
botocore    1.42.90
cudf        25.10.0
cupy        14.1.1
fsspec      2026.6.0
kvikio      25.10.0
numpy       2.2.6
pandas      2.3.3
pyarrow     19.0.1
rmm         25.10.0
s3fs        2026.6.0
scipy       1.15.3
```

## The one configuration difference

All recorded semantic settings were required to match except tokenizer batch
size:

| Arm | Tokenizer batch size |
|---|---:|
| Stock | 1,048,576 rows |
| Candidate | 2,097,152 rows |

This difference is deliberate and visible in every result and in the cloud
manifest. The exact stock wheel was stable at 1,048,576 rows in the final L4
cohort. Candidate at 1,048,576 rows produced the correct output in an earlier
cloud run, but its cold result reached 4.82x, below the predeclared 5x
acceptance gate. A local candidate probe showed that a
2,097,152-row tokenizer batch reduced candidate time without changing output,
so that value was used for the final cohort.

Consequently, the final result should be read as a stable stock configuration
versus a tuned candidate configuration, not as a same-batch microbenchmark.
The runner rejects every other difference represented in its recorded semantic
configuration. This is appropriate for
the proof-of-concept question—whether the new execution path can preserve the
application while producing a material end-to-end improvement—but a future
controlled study should also publish same-batch results.

## Correctness evidence

### Canonical output

All eight outputs matched exactly after sorting row-level hashes:

| Property | Value |
|---|---|
| Digest algorithm | `sha256-sorted-row-sha256-v1` |
| SHA-256 | `cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85` |
| Rows | 1,229,748 |
| Shape | `[4096]` |
| Data type | `uint16` |

The digest is insensitive to output-file and block ordering but sensitive to
the complete contents and multiplicity of every output row.

### Physical-plan evidence

Every stock trial contained the ordinary exchange:

```text
ReadParquet
  -> MapBatches(OptimalCudfTokenizer)
  -> HashShuffleMap(keys=('User', 'Card'), partitions=8)
  -> HashShuffleReduce(keys=('User', 'Card'), partitions=8)
  -> MapBatches(build_sequences_gpu)
  -> Write
```

Every candidate trial contained no shuffle or repartition and exactly one:

```text
ParquetCudfShuffleElision[
    backend=s3,
    ranges=16,
    amplification=1.038,
    skew=1.053
]
  -> Write
```

This proves that the timing difference corresponds to the intended physical
plan rather than candidate Ray silently using the stock plan.

## Validation performed by the runner

[`run_pair.py`](run_pair.py) and [`run_cloud.py`](run_cloud.py) reject the
standard or cold-scaling run unless all applicable conditions hold:

- standard mode has exactly four trials per arm (one cold and three warm), and
  cold-only mode has exactly one cold trial per arm;
- the stock arm completed before the candidate arm began;
- both arms used fresh clusters and successful four-node KvikIO preflights;
- installed Ray commits and full-wheel hashes match the requested values;
- `pipeline.py`, `workload.py`, dependencies, and input identities match;
- recorded semantic configurations match except for batch size;
- every logical digest matches between arms, with an optional predeclared
  canonical digest and mandatory scaled output contract;
- stock contains an exchange and no optimizer operator;
- candidate contains exactly one optimizer operator and no exchange; and
- standard-mode cold and warm-median speedups are each at least 5x.

All retained comparisons passed their applicable gates. The benchmark
implementation itself has 30 dependency-light unit tests covering capability
detection, output and plan checks, semantic drift, ordering, thresholds,
timing boundaries, wheel provenance, cluster pins, cold-only validation,
fresh-cluster fallback orchestration, late-instance teardown, cleanup-gated
publication, durable failure evidence, slope comparability, and atomic artifact
retention.

## Provenance and retained evidence

The final run ID is `final-pr-20260706`. Rendered cluster configurations were
recorded with these SHA-256 values:

| Arm | Rendered cluster configuration SHA-256 |
|---|---|
| Stock | `dea4ee6f8c6005b56553568853ffa2a737260bdd46cd7e83e49792465b70dafa` |
| Candidate | `cd140ed156a06e79212786e6e111d1ef4b59b2c12eb6be664a91330647214f0d` |

The machine-readable evidence is retained locally under
`artifacts/current/`:

```text
artifacts/current/
  manifest.json
  cloud-manifest.json
  summary.json
  stock/00.json ... 03.json
  candidate/00.json ... 03.json
  preflight/stock-first-stock.json
  preflight/stock-first-candidate.json
```

The cold scaling run IDs are `pr-steady-x3-20260707` and
`pr-steady-x4-20260706a`. Their validated pairs are retained under
`artifacts/steady-state-x3/` and `artifacts/steady-state-x4/`. The aggregate
report, summary, provenance manifest, and compact evidence snapshot are under:

```text
artifacts/steady-state/
  manifest.json
  summary.json
  REPORT.md
  evidence/x2/
  evidence/x3/
  evidence/x4/
```

Artifacts are intentionally gitignored, so this document carries the durable
review summary. Pair validation, preflight records, attempt logs, and the cloud
manifest remain staged until the run-specific S3 prefix is verified empty;
only then is the complete evidence atomically promoted. Failed runs retain
selected evidence under a run-specific `-failed-` root before temporary staging
is removed. The temporary S3 output prefixes for these successful runs were
deleted, and the benchmark EC2 clusters were terminated.

## Reproduction

Build full CPython 3.11 wheels at the two revisions above, then run:

```bash
python run_cloud.py \
  --stock-wheel /absolute/path/to/stock/ray-3.0.0.dev0-cp311-cp311-linux_x86_64.whl \
  --candidate-wheel /absolute/path/to/candidate/ray-3.0.0.dev0-cp311-cp311-linux_x86_64.whl \
  --stock-commit 2741c6461d2bd3e5ff114af67be7a1190453dadd \
  --candidate-commit 2fd0d744099e66a614a597f8f22adfd3ee374339 \
  --input s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/input/steady-v3-x2-single/train.parquet \
  --output-root s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/output/shuffle-elision-final \
  --run-id YOUR_UNIQUE_RUN_ID \
  --stock-batch-size 1048576 \
  --candidate-batch-size 2097152
```

The cloud runner launches and tears down both clusters sequentially, validates
the pair in staging, verifies the run-specific S3 prefix is empty, adds the
preflight, attempt, plan, and cloud-manifest evidence, and only then atomically
promotes the completed artifact. Failure paths retain diagnostic evidence and
retry output cleanup before removing temporary staging.

The cold-only 3x/4x commands, stock fallback rule, plan-only audit, and slope
aggregation command are documented in [README.md](README.md#cold-steady-state-scaling).

## Limitations

- This is one workload, one dataset layout, one cluster shape, and one GPU type.
- Cold has one observation per arm at each scale; warm has three observations
  per arm only at 2x. No statistical-significance claim is made.
- The final evidence contains one stock-first cohort, not a reversed-order
  cohort. Fresh clusters isolate arms, but the run does not eliminate every
  time-of-day or ordering effect.
- Batch size differs between arms as documented above, although each arm's
  batch is fixed across the three scale points.
- Each scale is a separate single-Parquet-object input, and partition count
  grows from 8 to 12 to 16. The slope is therefore an empirical finite
  difference for this scaling policy, not proof of an asymptotic rate.
- The digest proves output equivalence for this workload; it is not a general
  proof for arbitrary user-defined functions.
- The candidate currently supports a deliberately narrow, explicit Parquet V1
  -> cuDF tokenizer -> hash `map_groups` shape. Unsupported cases retain stock
  execution.
- Pipeline timing includes S3 output writing but excludes cluster startup and
  post-run validation.
- The container is recorded by a mutable image tag rather than an immutable
  image digest.
- The original 2x rendered cluster YAML files were removed with cloud staging,
  so only their SHA-256 values remain in its manifest. The 3x and 4x roots
  retain both each attempt's rendered YAML and the matching manifest hash.

## Conclusion

For the declared pipeline, the proof of concept preserved the complete output
while removing the global hash exchange. On fresh four-L4 clusters, it achieved
a 5.794x 2x cold speedup, a 6.869x 2x warm-median speedup, and a 10.313x primary
3x-to-4x marginal speedup. The result is large enough to justify continued work
on a general, maintainable Ray-native version, while the limitations above
define the additional evaluation needed before making a broader performance
claim.

See [DESIGN.md](DESIGN.md) for the implementation and fallback design.
