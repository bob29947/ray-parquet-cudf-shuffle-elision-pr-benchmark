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

## Reproducible environment is mandatory

`environment/rapids-25.12.yml` is only the reviewed solver input. The checked-in
`environment/rapids-25.12-linux-64.explicit.txt` is the 189-package explicit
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

## Fail-closed acceptance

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

There is no acceptance bypass. Raw logs, individual JSON results, output
inventories, structured physical-plan evidence, `summary.json`, and `REPORT.md`
are retained. Output Parquet shards are digested and removed by default.

The historical direct-actor 37.6x observation is reference-only and is never
used as an acceptance baseline.

## Dependency-light tests

```bash
/path/to/environment/bin/python -m unittest discover -s tests -v
```

These tests require NumPy but no Ray, GPU, cuDF, CuPy, PyArrow, or pytest.
