# Parquet/cuDF shuffle-elision benchmark

This is the review benchmark for the Ray proof of concept. Start with:

- [`RESULTS.md`](RESULTS.md) records the accepted cloud measurements,
  correctness evidence, provenance, and limitations.
- [`DESIGN.md`](DESIGN.md) explains the Ray API, planner, cost model, runtime,
  fallback behavior, file changes, and tests.

There is deliberately no benchmark framework:

- `pipeline.py` shows the complete Ray Data pipeline.
- `workload.py` contains the real GPU tokenizer and sequence UDFs.
- `run_pair.py` runs or compares stock and candidate results and rejects unfair
  settings, unequal outputs, or unexpected physical plans.
- `run_cloud.py` owns the two fresh clusters used by the stock-to-candidate S3
  cohort, including readiness checks, result retrieval, cleanup, and teardown.
- `cluster.yaml` is the four-L4 AWS template used for the S3 numbers.

Both arms execute the same files and recorded semantic configuration except for
the explicitly recorded tokenizer batch size. `pipeline.py` looks for the named
`parquet_cudf_shuffle_elision` parameter. Stock Ray omits the unsupported
argument; candidate Ray receives the explicit
`ParquetCudfShuffleElisionConfig`. There are no hidden attributes, DataContext
feature flags, packed-writer changes, version checks, or automatic tuning.

## Pipeline under test

```python
ray.data.read_parquet(input, columns=PROJECTION) \
    .map_batches(OptimalCudfTokenizer, compute=four_gpu_actors, ...) \
    .groupby(["User", "Card"], num_partitions=8) \
    .map_groups(build_sequences_gpu, compute=four_gpu_tasks, ...) \
    .write_parquet(output, compression="zstd", ...)
```

The opt-in supplies `build_sequences_partition_gpu`, 42 shuffle bytes/input
row, 512 peak GPU bytes/input row, and a fixed 24 GiB GPU budget. These values
are identical on local V100 and cloud L4 runs.

## Local pair

Use the existing x2 corpus by path; it is not copied into this repository.

```bash
python run_pair.py run \
  --stock-python /path/to/stock/bin/python \
  --candidate-python /path/to/candidate/bin/python \
  --input /raid/spark-team/bobbwang/projects/ray-parquet-metadata-optimizer-benchmark/generated-data/steady-v3-x2 \
  --output-root /raid/spark-team/bobbwang/projects/ray-parquet-cudf-shuffle-elision-pr-benchmark-output \
  --stock-batch-size 524288
```

The default is three alternating fresh runs per arm on GPUs 0-3, with four
actors, eight partitions, and 1,048,576-row candidate tokenizer batches. The
exact-base stock wheel intermittently fails cuDF Arrow conversion at that batch
size, so the command explicitly gives stock 524,288 rows. This is the only
arm-specific semantic setting and is recorded in `summary.json`; the runner
never changes settings or retries silently.
Process E2E is measured from launch to a filesystem marker written immediately
after `write_parquet` returns. The mandatory digest scan runs afterward and is
not counted as application runtime.

## Cloud S3 pair

Build full CPython 3.11 wheels from the frozen stock commit and the committed
candidate head. Do not use a Python-overlay wheel: both wheels must contain the
native payloads from their stated revisions. Then run one command from an
environment containing `ray[default]` and `boto3`:

```bash
python run_cloud.py \
  --stock-wheel /absolute/path/to/stock-cp311.whl \
  --candidate-wheel /absolute/path/to/candidate-cp311.whl \
  --stock-commit STOCK_GIT_SHA \
  --candidate-commit CANDIDATE_GIT_SHA \
  --input s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/input/steady-v3-x2-single/train.parquet \
  --output-root s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/output/shuffle-elision-final \
  --run-id final-pr \
  --candidate-batch-size 2097152
```

The runner creates two clusters sequentially and executes all stock trials
before candidate. Every arm gets a fresh four-node cluster, an identical per-node KvikIO smoke
read, one cold run, and three warm runs. It waits for exactly four live nodes,
64 CPUs, and four GPUs before timing. Each cluster is torn down in `finally`,
and the run-specific S3 output prefix is deleted after its digest is recorded.
The cluster uses the exact shared pins in
`environment/cloud-py311.requirements.txt`; both arms use the same file.
The L4 run keeps stock at 1,048,576 rows and uses the faster 2,097,152-row
candidate batch. The candidate's 1,048,576-row cold run was correct but reached
only 4.82x, while the larger batch reduced local candidate time without changing
the digest. The final stock and candidate batch sizes are recorded in every
retained result and the cloud manifest; the earlier 4.82x run is tuning context
only. If stock fails, `--stock-batch-size` can independently select its safe
value.

`run_pair.py` requires identical recorded semantic settings except for batch
size, identical source hashes, an exact logical digest match, a stock
hash shuffle, and exactly one candidate
`ParquetCudfShuffleElision` operator with no exchange. It also checks wheel
hashes, Ray commits, non-Ray dependency versions, trial timestamps, and the
stock-to-candidate order.

The canonical output is 1,229,748 rows with digest
`cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85`.
Local acceptance requires candidate medians at or below 16.4 seconds pipeline
and 21.74 seconds runner-measured process E2E, with speedups of at least 7.4x
and 5.8x. Cloud acceptance requires at least 5.0x for cold and warm-median
pipeline time in the fresh stock-to-candidate cohort.

### Cold steady-state scaling

The opt-in `--cold-only` mode runs one first pipeline per fresh cluster,
accepts an explicit partition count and scaled output contract, and does not
apply the headline 5x performance threshold. Run 4x first so the harder stock
point selects the batch used by both slope endpoints:

```bash
python run_cloud.py \
  --stock-wheel wheels/stock/ray-3.0.0.dev0-cp311-cp311-linux_x86_64.whl \
  --candidate-wheel wheels/candidate/ray-3.0.0.dev0-cp311-cp311-linux_x86_64.whl \
  --stock-commit 2741c6461d2bd3e5ff114af67be7a1190453dadd \
  --candidate-commit 2fd0d744099e66a614a597f8f22adfd3ee374339 \
  --input s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/input/steady-v3-x4-single/train.parquet \
  --output-root s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/output/shuffle-elision-steady \
  --run-id UNIQUE_X4_RUN \
  --artifact-root artifacts/steady-state-x4 \
  --cold-only --num-partitions 16 \
  --stock-batch-size 1048576 --stock-fallback-batch-size 524288 \
  --candidate-batch-size 2097152 \
  --expected-output-rows 2459496 \
  --expected-output-sha256 e1402b1567e7f24219c020125397c6b2f3f51323c3e364ebbd3dac2285e18315
```

Use `--plan-only --plan-path /tmp/plan.json` first to render wheel hashes,
cluster names, configuration hashes, and output paths without touching S3 or
AWS. For 3x, use the `steady-v3-x3-single` input, 12 partitions, 1,844,622
expected output rows, omit the expected SHA, and pass the stock batch selected
by 4x. The fallback is attempted only for the known Arrow-to-cuDF
`cudaErrorInvalidValue` traceback and always uses a new cluster.

After both points validate, aggregate them with the retained 2x cold result:

```bash
python summarize_slope.py \
  --x2-artifact artifacts/current \
  --x3-artifact artifacts/steady-state-x3 \
  --x4-artifact artifacts/steady-state-x4 \
  --artifact-root artifacts/steady-state
```

## Artifacts

The default comparison root retains only the latest fully validated headline
comparison:

```text
artifacts/current/
  manifest.json
  cloud-manifest.json
  summary.json
  stock/*.json
  candidate/*.json
  preflight/*.json
```

The cold scaling study uses explicit roots, then snapshots its compact evidence
into the aggregate root:

```text
artifacts/steady-state-x3/
artifacts/steady-state-x4/
artifacts/steady-state/
  manifest.json
  summary.json
  REPORT.md
  evidence/x2/
  evidence/x3/
  evidence/x4/
```

Validated arm results stay in cloud staging until the comparison passes, the
run-specific S3 prefix is verified empty, and the preflight, attempts, plan,
and `cloud-manifest.json` are complete. Only then is the evidence atomically
promoted. Failed runs copy their plan, attempt logs, errors, and any validated
partial evidence to `<artifact-root>-failed-<run-id>` before temporary staging
is removed. Artifacts, outputs, wheels, environments, and generated data are
all gitignored.

Run dependency-light checks with:

```bash
python -m unittest discover -s tests -v
python -m py_compile pipeline.py workload.py run_pair.py run_cloud.py summarize_slope.py tests/test_benchmark.py
```
