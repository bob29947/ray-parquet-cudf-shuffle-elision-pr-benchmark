# Exact-same-code Ray Data tokenization benchmark

This workspace compares stock Ray at
`85bdbaa879fc6a78c5d80256bb677fe2fb297430` with the metadata-aware Ray
branch. Both installations execute the same `benchmark_app.py` and semantic
arguments:

```text
read_parquet(12 columns)
  -> map_batches(OptimalCudfTokenizer, cudf, 4 GPU actors,
                 udf_modifying_row_count=False)
  -> groupby(["User", "Card"], num_partitions=N)
  -> map_groups(build_sequences_gpu, cudf, 4 GPU workers)
  -> write_parquet(4096-wide uint16 tensors, zstd level 1)
```

The tokenizer declares
`__ray_data_preserves_partitioning__ = ("User",)`, uses integer-modulo merchant
mapping, and returns the same number of rows. The sequence UDF orders rows by
transaction time and then all twelve token columns, so hash, GPU, and range
exchanges cannot change equal-timestamp results through incidental row order.

“Same UDF” here means the same callable source, constructor, arguments, and
application call on both Ray wheels. It does not mean the original notebook
implementation. `build_sequences_gpu` declares an optional, side-effect-free
partition-equivalent implementation on the callable itself. Stock Ray ignores
that metadata and invokes the ordinary callable once per group. Modified Ray
validates the contract and may invoke the declared equivalent once per sorted
partition. The application still uses the normal `groupby(...).map_groups(...)`
API and contains no version branch.

## Reproducible environment is mandatory

`environment/rapids-25.12.yml` is only the reviewed solver input. The checked-in
`environment/rapids-25.12-linux-64.explicit.txt` is the 184-package explicit
lock realized and GPU-smoke-tested on this CUDA 12/V100 host for cuDF 25.12,
RAPIDS MPF 25.12, and UCXX 0.47. To reproduce or deliberately re-solve it:

```bash
conda env create -f environment/rapids-25.12.yml
conda activate ray-range-map-groups
conda list --explicit > /secure/results/rapids-25.12-linux-64.explicit.lock
```

The canonical lock SHA-256 is
`0d7b5ce80139b104fc40d1901d57c7afb2974861e502267980b37ebea02f9c1c`.
The harness rejects any other lock; intentionally re-solving the stack requires
reviewing the result and updating that canonical hash.

Build the two CPython 3.11 wheels from clean, committed Ray worktrees with the
same build flags. `build-wheel.sh` must be launched from the corresponding Ray
root because it embeds that worktree's `HEAD` commit:

```bash
cd /absolute/path/to/base-ray
test "$(git rev-parse HEAD)" = 85bdbaa879fc6a78c5d80256bb677fe2fb297430
test -z "$(git status --porcelain)"
./build-wheel.sh 3.11 \
  /absolute/path/to/ray-parquet-metadata-optimizer-benchmark/wheels/base \
  --no-java

cd /absolute/path/to/optimized-ray
git rev-parse HEAD
test -z "$(git status --porcelain)"
./build-wheel.sh 3.11 \
  /absolute/path/to/ray-parquet-metadata-optimizer-benchmark/wheels/optimized \
  --no-java

cd /absolute/path/to/ray-parquet-metadata-optimizer-benchmark
```

The Conda lock intentionally contains the GPU stack only. Ray's Python runtime
requirements are frozen separately in
`environment/ray-runtime-linux-py311.lock`, using exact versions and real
wheel SHA-256 hashes for CPython 3.11 on Linux x86-64. Its canonical SHA-256 is
`a9ccb950e57b81ce37448733a94992ea384ca470017be249588bdc3ef45da4ed`.

Create both environments independently from the same two locks, then install
only the Ray wheel differently:

```bash
conda create -y --prefix .envs/base \
  --file environment/rapids-25.12-linux-64.explicit.txt
conda create -y --prefix .envs/optimized \
  --file environment/rapids-25.12-linux-64.explicit.txt

.envs/base/bin/python -m pip install --no-deps --require-hashes \
  -r environment/ray-runtime-linux-py311.lock
.envs/optimized/bin/python -m pip install --no-deps --require-hashes \
  -r environment/ray-runtime-linux-py311.lock

.envs/base/bin/python -m pip install --no-deps --force-reinstall \
  /absolute/path/to/base-ray.whl
.envs/optimized/bin/python -m pip install --no-deps --force-reinstall \
  /absolute/path/to/optimized-ray.whl

```

Install each Ray wheel directly from its local archive so PEP 610
`direct_url.json` records its SHA-256. The harness proves that every installed
Conda record matches the explicit lock URL and MD5, validates the complete set
of non-Conda/non-Ray distributions against the pip lock, content-hashes those
installed package payloads, and checks the runtime Ray commit and wheel archive
hash in every trial. Merely passing wheel and lock filenames is insufficient.
`pip check` is not a valid gate for this Conda RAPIDS stack because pip cannot
see Conda's `libcudf`, `librmm`, `libucxx`, or CUDA-build package names; the
explicit-record validation plus real cuDF/CuPy/MPF imports are used instead.

## Fixed benchmark envelope

The canonical run is restricted to CPU IDs `0-63` and exactly four explicitly
selected 32-GiB V100s. Ray is started with 64 CPUs and four GPUs. Every result
records and gates CPU affinity, visible GPU UUIDs, GPU model/memory, Ray cluster
resources, dependencies, source hash, input footer manifest, and wheel identity.

Choose four idle V100s and pass their host indices. Both arms receive the same
`CUDA_VISIBLE_DEVICES` value.

Ray's session, object-spill, and inherited process-temp directories are created
per trial under `artifact-root/ray-runtime`; only a short-lived `/tmp` symlink is
used to keep Ray's AF_UNIX socket names below Linux's 107-byte limit. All bytes
remain on the artifact filesystem, which must have at least 128 GiB free. Ray logs are copied to
`artifact-root/logs/ray`; successful session/spill directories are removed,
while failed-trial directories are retained for diagnosis.

## Run

```bash
python3 run_benchmark.py \
  --base-python /path/to/base/bin/python \
  --optimized-python /path/to/optimized/bin/python \
  --base-wheel /path/to/base-ray.whl \
  --optimized-wheel /path/to/optimized-ray.whl \
  --optimized-commit FULL_OPTIMIZED_RAY_COMMIT \
  --environment-lock environment/rapids-25.12-linux-64.explicit.txt \
  --runtime-lock environment/ray-runtime-linux-py311.lock \
  --input-root /path/to/temporal_split_v3 \
  --artifact-root artifacts \
  --cpu-set 0-63 \
  --gpu-devices 0,1,2,3 \
  --repetitions 3
```

The input root may contain `train/`, `val/`, and `test/` directories or
`train.parquet`, `val.parquet`, and `test.parquet` files. Footer manifests must
match the full v3 raw counts:

- train: 191,957,576 rows
- val: 24,031,181 rows
- test: 24,011,243 rows

For each hash and GPU-shuffle control, the full train split gets three
counterbalanced fresh-runtime trials per Ray wheel and three counterbalanced
warm trials per wheel. Each warm trial performs one unmeasured full pipeline in
the same fresh Ray process, then one measured pipeline. “Fresh” describes Ray
runtime state; it does not claim a dropped operating-system page cache.

Val and test each run base and optimized Ray under both shuffle configurations.
Expected sequence counts are 614,874 train, 81,993 val, and 82,794 test.

### Scaled steady-state cohort

`run_steady_benchmark.py` runs the focused hash comparison on one scaled input
directory. Its default cohort starts from a fresh Ray runtime; multiple range
waves inside that one pipeline amortize GPU worker initialization, so it does
not first execute another complete scaled pipeline as a warmup.

```bash
python3 run_steady_benchmark.py \
  --base-python /path/to/base/bin/python \
  --optimized-python /path/to/optimized/bin/python \
  --base-wheel /path/to/base-ray.whl \
  --optimized-wheel /path/to/optimized-ray.whl \
  --optimized-commit FULL_OPTIMIZED_RAY_COMMIT \
  --environment-lock environment/rapids-25.12-linux-64.explicit.txt \
  --runtime-lock environment/ray-runtime-linux-py311.lock \
  --input generated-data/steady-v3-x2 \
  --artifact-root artifacts/steady-2x \
  --actors 4 \
  --num-partitions 8 \
  --repetitions 3
```

Add `--include-warm` only when a separate cohort measured after one complete
full-corpus warmup is desired. The summary always reports the scaled pipeline
and fresh-runtime end-to-end distributions; it includes `warm_pipeline` only
for that opt-in cohort.

### Four-node g6.4xlarge S3 pair

`cloud_benchmark_app.py` is the single application executed by both Ray
installations. It connects with `ray.init(address="auto")` and runs the full
train split from
`s3://bobbwang-tfm-gpu-e2e/tfm_try_2/input/temporal_split_v3/train.parquet`
through the same natural pipeline and S3 Parquet writer. The first full
pipeline is the cold measurement. Three subsequent full pipelines in that same
driver process and Ray runtime form the warm cohort; the report uses their
median and retains min/max. There is no untimed data warmup.
The primary `pipeline_elapsed_s` boundary includes lazy pipeline construction
through durable S3 output completion. A separate `cold_process_end_to_end_s`
also includes driver startup, S3 identity preflight, `ray.init(address="auto")`,
driver wheel validation, and scheduler shape preflight, but intentionally
excludes AWS provisioning. Per-node GPU/dependency/wheel probes run after all
four timed pipelines so they cannot prewarm Ray GPU workers.

Every pipeline writes a distinct `cold` or `warm-NN` prefix. S3 inventories,
footer manifests, and canonical logical digests are collected only after all
four stopwatch intervals. Before either arm, the same short-lived, one-per-node
probe actor verifies IAM-backed cuDF/KvikIO access to row group zero and is then
killed; it cannot donate a warm Ray worker to either application. The input
ETag/size identities are checked again after execution.

`run_cloud_pair.py` is dry-run by default. It derives two fresh clusters from
`cluster/ray-data-g6-4xl4.yaml`, which preserves the audited `tfm_try_2` AWS
AMI, subnet, security group, IAM profile, NVMe spill setup, and four-node
g6.4xlarge shape, including its Python 3.10 base image. Each cluster has 64 Ray
CPUs and four L4 GPUs. Both arms use `ActorPoolStrategy(size=4,
max_tasks_in_flight_per_actor=1)`.

Create and inspect the launch plan without contacting AWS:

```bash
.envs/optimized/bin/python run_cloud_pair.py \
  --base-wheel wheels/cloud-cp310/base/ray-3.0.0.dev0-cp310-cp310-manylinux2014_x86_64.whl \
  --optimized-wheel wheels/cloud-cp310/optimized/ray-3.0.0.dev0-17a64e72796ce-cp310-cp310-manylinux2014_x86_64.whl \
  --optimized-commit 7a64e72796ce221c7776da2d997a94b235b97ca8 \
  --run-id REVIEWED_UNIQUE_RUN_ID \
  --artifact-root artifacts/cloud/REVIEWED_UNIQUE_RUN_ID
```

After reviewing `plan.json`, add `--execute` and point `--ray-cli` at the AWS
launcher environment. The launcher uses one fresh cluster per wheel, deletes
the exact guarded cohort output prefix before each arm, and gives both arms the
same application argv and output prefix. Expected Ray commit/wheel hashes are
environmental provenance gates, not application arguments. It always attempts
cluster teardown and produces a summary only if source, argv, semantic config,
dependencies, cluster hardware shape, input identity, physical plans, and all
eight logical outputs pass comparison.

No AWS resources are launched by repository tests or by the default dry run.

## Measured steady-state result

Steady state here means that multiple `User` ranges flow through a fixed pool
of four long-lived GPU actors inside one large pipeline. It does not mean
timing a second full pipeline after an equally large warmup. This is the useful
model when dataset size amortizes Ray startup and one-time GPU initialization.

Brackets show min/max around the median. Every paired row used the same source,
arguments, resources, tokenizer, group UDF, and writer on both Ray wheels.

| Cohort | Base pipeline | Modified pipeline | Input throughput (base / modified) | Ratio |
|---|---:|---:|---:|---:|
| 1x v3, 4 ranges / 4 workers | 72.833 s [72.240, 75.554] | 7.893 s [7.817, 8.302] | 2.636 / 24.320 M rows/s | 9.23x |
| 2x v3, 8 ranges / 4 reused actors | 106.398 s [106.278, 106.430] (3/5 successful) | 11.219 s [10.925, 11.573] (3/3) | 3.608 / 34.219 M rows/s | 9.48x |
| 4x v3, 16 ranges / 4 reused actors | no completed run (0/3) | 17.230 s [16.996, 17.426] (3/3) | n/a / 44.565 M rows/s | n/a |

The strongest exact paired steady-state result is the 2x cohort: 383,915,152
input rows, 368 row groups, and 1,229,748 output sequences. Fresh-runtime
end-to-end medians were 111.213 seconds base and 16.011 seconds modified, a
6.95x ratio; pipeline medians were 106.398 and 11.219 seconds, a 9.48x ratio.
All six successful outputs have the same canonical logical digest
`cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85`.

The amortized slope crosses 10x. Relative to the exact 1x cohort, adding a
second complete v3 copy costs 33.566 seconds on base Ray and 3.326 seconds on
modified Ray, a 10.09x marginal ratio. This is cross-cohort slope evidence,
not a formal paired total-runtime gate: the 1x cohort predates the scaled-input
argument parser and the final exact-head wheel.

At 4x scale, modified Ray processed 767,830,304 input rows into 2,459,496
`uint16[4096]` tensors in a 17.230-second median. The two extra copies beyond
2x added 6.010 seconds, or 3.005 seconds per full-v3 copy. Stock Ray failed all
three exact 2,097,152-row-batch attempts in Arrow-to-cuDF conversion with
`cudaErrorInvalidValue`; a separate otherwise-identical stock-Ray trial with
the batch halved to 1,048,576 rows also failed. Therefore the 4x row has no
base timing, speedup, or cross-Ray digest claim. The three modified outputs are
mutually identical with digest
`e1402b1567e7f24219c020125397c6b2f3f51323c3e364ebbd3dac2285e18315`.

The exact-head paired identities are:

- application: `43771b6817127684f205e6644929b283695582fdd4ebc930de1eddd49c04e30e`;
- callable contract: `a2e3cd85b52b57bf8853b6094ae6b44be600376d6cb814565163293dc225c900`;
- base Ray: `85bdbaa879fc6a78c5d80256bb677fe2fb297430`, wheel
  `c6a1720530a61f75710ed1fba260d0d0befd2cf9b2e568c68a893c633d627245`;
- modified Ray: `0443795904e403fe0cc3e9fd35a9d61a1910aeee`, wheel
  `26e365a5b688aab87d5d3ad379ca4e6860959e8453b0290ade413286af6b6e3b`.

For partitions equal to workers, modified Ray uses the lower-latency task
backend. For scaled inputs it selects `ParquetRangeMapGroups -> Write` with an
`actor_pool`, pins four actors to the four GPUs, and serially reuses each actor
for additional ranges. The 2x and 4x plans contain no hash/GPU shuffle or
fallback. Initialization is recorded once per actor; reused ranges report zero
worker initialization.

The base GPU-shuffle smoke control did not produce a timing: its four-rank UCXX
pool timed out during `setup_root` after 120 seconds on a 4,000-row smoke input,
before data processing. No 2x/full-v3 GPU-shuffle timing was attempted after
that failure, so the GPU gate remains unevaluated. Val and test were not rerun
for the scaled cohorts. See `REPORT.md` and the consolidated 2x/4x JSON
artifacts for the complete result boundary.

## Harness acceptance contract

The run fails unless:

- every cohort has identical source, application arguments, input manifest,
  realized dependency lock, non-Ray dependencies, and resource fingerprint;
- base hash physically executes CPU `Shuffle`, and base GPU physically executes
  `GPUShuffle`;
- optimized Ray physically executes exactly one selected
  `ParquetRangeMapGroups` operator with the configured partition count and no
  shuffle/sort;
- every output is shape `(4096,)`, dtype `uint16`, exactly 8,192 bytes per row,
  and all backends have the same canonical order-independent multiset digest;
- warm median speedup is at least 10x over base hash and 2x over base GPU.

There is no acceptance bypass. A full canonical harness run returns nonzero
unless every gate passes. Raw logs, individual JSON results, output
inventories, structured physical-plan evidence, `summary.json`, and `REPORT.md`
are retained. Output Parquet shards are digested and removed by default.

The historical direct-actor 37.6x observation and approximately 3.03-second
prewarmed direct-path stopwatch are reference-only. The latter excluded runtime
startup, provenance, digest, and filesystem durability work and used an
application-specific partition kernel. Neither is an acceptance baseline or a
same-code Ray-backend result.

## Dependency-light tests

```bash
/path/to/environment/bin/python -m unittest discover -s tests -v
```

These tests require NumPy but no Ray, GPU, cuDF, CuPy, PyArrow, or pytest.
