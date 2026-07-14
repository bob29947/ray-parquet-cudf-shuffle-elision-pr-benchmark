# Parquet/cuDF `map_group_partitions` benchmark

This benchmark retains the original stock-versus-candidate comparison and adds
a four-arm matrix for the physical-optimizer GPU-fusion implementation. The
original pair continues to use separate entrypoints so stock Ray never has to
understand the candidate API:

- `pipeline_stock.py` runs the reference `groupby(...).map_groups(group_fn)`
  pipeline and must execute a hash exchange.
- `pipeline_candidate.py` runs
  `groupby(...).map_group_partitions(partition_fn)` and must execute exactly one
  `ParquetCudfMapGroupPartitions` physical operator with no exchange.
- `pipeline_common.py` owns the identical Parquet read, cuDF tokenizer, writer,
  output digest, runtime provenance, and result format used by both arms.
- `workload.py` contains the real tokenizer plus the equivalent per-group and
  partition-wide sequence builders.
- `run_pair.py` alternates fresh local stock/candidate processes and validates
  their outputs and plans.

The four-arm matrix reuses exactly two pipeline sources:

- `pipeline_map_groups.py` runs unchanged legacy behavior on stock and modified
  Ray.
- `pipeline_map_group_partitions.py` runs the new API on the candidate reference
  and modified Ray.
- `pipeline_compat.py` is the only version-compatibility seam. It disables
  datasource V2 for every arm, sets `enable_gpu_operator_fusion` only when the
  field exists, and supplies `UDFProperties(preserves_partitioning=True)` only
  when both the public type and `map_batches` keyword exist.
- `run_matrix.py` rotates fresh subprocesses across `stock_legacy`,
  `modified_legacy`, `candidate_reference`, and `modified_v1`, recording hashes
  for every shared pipeline, workload, compatibility, and runner source.

The candidate call intentionally contains only the optimized function:

```python
(
    ray.data.read_parquet(input, columns=PROJECTION)
    .map_batches(
        OptimalCudfTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": MERCHANT_HASH_SIZE},
        batch_size=2_097_152,
        batch_format="cudf",
        compute=ray.data.ActorPoolStrategy(size=4),
        num_cpus=1,
        num_gpus=1,
    )
    .groupby(["User", "Card"], num_partitions=8)
    .map_group_partitions(build_sequences_partition_gpu)
)
```

## Local stock-versus-candidate pair

Install full wheels from the two Ray worktrees into separate Python
environments. Do not use editable installs or a Python overlay. The runner
preflights both interpreters before starting GPU work and rejects the run
unless all of the following are true:

- the benchmark checkout is clean; its Git commit and `run_pair.py` SHA-256
  are recorded in every result and validated across both arms;
- the configured interpreters, `sys.prefix` values, Ray module paths, commits,
  and wheel SHA-256 values identify two distinct installations;
- both installations report the same Python implementation, build, and cache tag;
- the stock commit lacks `map_group_partitions` and the candidate commit
  exposes it;
- each pipeline subprocess reports the same identity as its preflight;
- `PYTHONPATH`, `PYTHONHOME`, and `RAY_ADDRESS` cannot redirect imports or
  cluster selection.

Run the existing x2 corpus with the previously tuned tokenizer batch sizes:

```bash
python run_pair.py run \
  --stock-python /absolute/path/to/stock/bin/python \
  --candidate-python /absolute/path/to/candidate/bin/python \
  --stock-commit STOCK_GIT_SHA \
  --candidate-commit CANDIDATE_GIT_SHA \
  --input /raid/spark-team/bobbwang/projects/ray-parquet-metadata-optimizer-benchmark/generated-data/steady-v3-x2 \
  --output-root /raid/spark-team/bobbwang/projects/parquet-cudf-map-group-partitions-output \
  --stock-batch-size 1048576 \
  --candidate-batch-size 2097152 \
  --cluster-cpus 64 \
  --cluster-gpus 4 \
  --gpu-devices 0,1,2,3
```

The default schedule alternates three fresh trials per arm with 64 Ray CPUs,
GPUs 0-3, four tokenizer actors, and eight group partitions. The stock arm uses
1,048,576-row batches and the candidate arm uses 2,097,152-row batches by
default. Output directories are removed after validation; result JSON, logs,
and the comparison summary are atomically retained below `artifacts/current/`.

The upstream steady-state project documents a known large-batch stock-Ray
failure at Arrow-to-cuDF conversion (`cudaErrorInvalidValue`): its 2x stock
cohort completed only 3 of 5 attempts, and its 4x stock path also failed after
halving to 1,048,576 rows. A repeated matrix can therefore fail in a legacy arm
even when the new V1 trials are healthy. Such a run is not promoted; use the
retained complete matrix artifact for acceptance and report any incomplete
statistical attempt separately rather than retrying inside a pipeline.

These timings are a tuned-arm comparison intended to reproduce the earlier
measurements. They compare the best recorded batch size for each implementation,
not an isolated measurement where batch size is held constant.

## Local four-arm matrix

Use three dependency-identical wheel environments. The two modified arms share
the same modified interpreter and wheel; every arm still executes in its own
fresh process:

```bash
python run_matrix.py \
  --stock-python /absolute/path/to/stock/bin/python \
  --candidate-python /absolute/path/to/candidate/bin/python \
  --modified-python /absolute/path/to/modified/bin/python \
  --stock-commit STOCK_GIT_SHA \
  --candidate-commit CANDIDATE_GIT_SHA \
  --modified-commit MODIFIED_GIT_SHA \
  --input /absolute/path/to/steady-v3-x2 \
  --output-root /absolute/path/to/matrix-output \
  --cluster-cpus 64 \
  --cluster-gpus 4 \
  --gpu-devices 0,1,2,3
```

Preflight sets and asserts `DataContext.use_datasource_v2=False` in all three
builds. It additionally requires the exact capability split: stock has none of
the new APIs, candidate has only `map_group_partitions`, and modified has the
new API, fusion flag, and `UDFProperties`. The modified legacy arm records the
fusion flag as false; modified V1 records it as true.

Matrix validation requires identical dependencies, input identity, shared
source hashes, and canonical output across all four arms. It also requires:

- both legacy arms to execute the stock hash exchange;
- candidate reference to execute its single monolithic optimized operator;
- modified V1 to execute one fused `GPU[...]` physical operator without an
  exchange;
- modified legacy to remain within 10% of stock;
- modified V1 to regress candidate by no more than 10%, finish within 17.15
  seconds, and be at least 7x faster than stock. Faster V1 results are accepted;
  the gate protects against modularization regressions rather than requiring an
  artificial slowdown to match the monolithic reference.

Legacy arms retain the tuned 1,048,576-row tokenizer batch; candidate and V1
retain the tuned 2,097,152-row batch. The result labels this as a tuned-arm
comparison.

For composition validation, the new-API entrypoint also accepts
`--gpu-map-count 1`, `3`, or `10`. Counts above one insert semantically neutral
partition-preserving cuDF maps before `map_group_partitions`. The TFM partition
UDF produces the terminal NumPy tensor batch, so placing a cuDF map after it
would not be a semantically valid identity operation. The default remains one
for the measured four-arm performance gate. Run the modified V1 entrypoint
separately with 3 and 10 to require the same schema, row count, digest, and
single fused GPU stage without changing the primary timing cohort.

## Acceptance contract

This branch records timings but has no inherited absolute-time or speedup gate.
A pair passes only when:

- both arms use the exact same Python runtime, input identity, dependency
  versions, shared source hashes, and semantic settings other than the explicitly
  recorded tokenizer batch size;
- both produce 1,229,748 `uint16[4096]` rows with canonical digest
  `cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85`;
- stock executes a hash exchange and no candidate operator;
- candidate executes exactly one `ParquetCudfMapGroupPartitions` operator and
  no shuffle or repartition;
- stock and candidate use different committed Ray wheels.

## Cloud staging

`run_cloud.py` remains available for structural staging and plan-only checks.
It copies `pipeline_common.py`, both arm entrypoints, `workload.py`, and the
runner files to each cluster. `_pipeline_command()` selects
`pipeline_stock.py` or `pipeline_candidate.py` from the arm name. The structural
CLI uses `--stock-batch-size` and `--candidate-batch-size` with the same tuned
defaults as the local runner. There is no retry or fallback batch size. This
change does not require or claim a live cloud benchmark.

## Dependency-light checks

Run tests in an environment containing NumPy:

```bash
python -m unittest discover -s tests -v
python -m py_compile \
  pipeline_common.py pipeline_compat.py \
  pipeline_stock.py pipeline_candidate.py \
  pipeline_map_groups.py pipeline_map_group_partitions.py \
  workload.py run_pair.py run_matrix.py run_cloud.py summarize_slope.py \
  tests/test_benchmark.py tests/test_matrix.py
```
