# Parquet/cuDF `map_group_partitions` benchmark

This benchmark compares an exact stock Ray build with the candidate Ray build
that exposes `GroupedData.map_group_partitions()`. The two arms use separate,
explicit entrypoints so stock Ray never has to understand the candidate API:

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

These timings are a tuned-arm comparison intended to reproduce the earlier
measurements. They compare the best recorded batch size for each implementation,
not an isolated measurement where batch size is held constant.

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
  pipeline_common.py pipeline_stock.py pipeline_candidate.py \
  workload.py run_pair.py run_cloud.py summarize_slope.py \
  tests/test_benchmark.py
```
