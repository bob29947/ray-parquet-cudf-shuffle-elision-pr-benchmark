# Exact-same-code Ray Data tokenization benchmark

This workspace compares stock Ray at
`85bdbaa879fc6a78c5d80256bb677fe2fb297430` with the metadata-aware Ray
branch. Both installations execute the same `benchmark_app.py` and semantic
arguments:

```text
read_parquet(12 columns)
  -> map_batches(OptimalCudfTokenizer, cudf, 4 GPU actors,
                 udf_modifying_row_count=False)
  -> groupby(["User", "Card"], num_partitions=4)
  -> map_groups(build_sequences_gpu, cudf, 4 GPU tasks)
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
  --input generated-data/train-2x \
  --artifact-root artifacts/steady-2x \
  --actors 4 \
  --num-partitions 8 \
  --repetitions 3
```

Add `--include-warm` only when a separate cohort measured after one complete
full-corpus warmup is desired. The summary always reports the scaled pipeline
and fresh-runtime end-to-end distributions; it includes `warm_pipeline` only
for that opt-in cohort.

## Measured full-train result

The completed headline cohort used the full v3 train file: 191,957,576 input
rows in 184 row groups on 64 CPU cores and four 32-GiB V100s. There are three
fresh-runtime trials per arm. Brackets show min/max; speedup is the ratio of
medians.

| Metric | Base Ray | Modified Ray | Speedup |
|---|---:|---:|---:|
| Pipeline, fresh cohort | 74.200 s [72.785, 74.644] | 9.164 s [8.886, 9.352] | 8.10x |
| Fresh-runtime end to end | 78.981 s [77.575, 79.567] | 13.964 s [13.733, 14.090] | 5.66x |
| Pipeline after one full warmup (one pair) | 69.557 s | 8.586 s | 8.10x |

This does **not** meet the 10x gate. At the base median, 10x requires modified
Ray to reach at most 7.420 seconds; the measured median is 1.744 seconds above
that threshold. The warm row is one pair, not a three-run median.

All measured outputs contain exactly 614,874 `uint16[4096]` tensors and have
canonical logical digest
`b91b1825bacb10718a0a8aec60bc2087be3355451ea3a8df05480ea88e25a44b`.
The selected modified plan contains only `ParquetRangeMapGroups` and `Write`:
four task-backed ranges, `partition_v1`, no fallback, and no shuffle. It invokes
the partition equivalent four times across 10,717 logical groups; it does not
invoke the ordinary group UDF. Measured scan amplification is 1.0165 and range
load skew is 1.0108.

The paired source identities are:

- application: `25c9c87cd3ba4b00182c56f322eefcada1588efbbda7c9543a1d5bbfa93d23f5`;
- callable contract: `a2e3cd85b52b57bf8853b6094ae6b44be600376d6cb814565163293dc225c900`;
- base Ray: `85bdbaa879fc6a78c5d80256bb677fe2fb297430`, wheel
  `c6a1720530a61f75710ed1fba260d0d0befd2cf9b2e568c68a893c633d627245`;
- measured modified Ray: `798b89e9cebeee55daa927f35b558415b15cefa3`, wheel
  `343505a238393026b3b9fa0e0e02bf57644ae41c0e889afe3107ad2a8f26177f`.

The feature branch subsequently added two non-fast-path compatibility commits:
`5a9db085a4` moves a plain-function safety check ahead of experimental attribute
reads, and `e4ce7408b2` preserves Ray's existing removal of a redundant
repartition before ordinary hash `map_groups`. The exact-head wheel could not be
rebuilt in this session because the official builder could not access the Docker
daemon. Performance numbers therefore remain attributed to `798b89e9ce`, not
the later head.

The base GPU-shuffle control did not produce a timing: its four-rank UCXX pool
timed out during `setup_root` after 120 seconds in the exact four-GPU resource
envelope, before data processing. The 2x GPU gate is unevaluated. The reported
artifact cohort validates train only; val and test were not rerun for this final
configuration. See `REPORT.md` for the complete result boundary.

## Harness acceptance contract

The run fails unless:

- every cohort has identical source, application arguments, input manifest,
  realized dependency lock, non-Ray dependencies, and resource fingerprint;
- base hash physically executes CPU `Shuffle`, and base GPU physically executes
  `GPUShuffle`;
- optimized Ray physically executes exactly one selected
  `ParquetRangeMapGroups` operator with four partitions and no shuffle/sort;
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
