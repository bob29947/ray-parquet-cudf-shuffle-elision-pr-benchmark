# Design: opt-in Parquet/cuDF `map_groups` shuffle elision

## Status and scope

This document describes the proof-of-concept implementation on Ray branch
`parquet-cudf-shuffle-elision-pr`.

- Candidate commit: [`2fd0d744099e66a614a597f8f22adfd3ee374339`](https://github.com/bob29947/ray/commit/2fd0d744099e66a614a597f8f22adfd3ee374339)
- Exact base commit: [`2741c6461d2bd3e5ff114af67be7a1190453dadd`](https://github.com/ray-project/ray/commit/2741c6461d2bd3e5ff114af67be7a1190453dadd)
- Commit title: `[Data] Add opt-in Parquet cuDF shuffle elision`
- Exported types: `DeveloperAPI(stability="alpha")`
- Default physical execution semantics: ordinary lowering unless the
  application explicitly supplies a `ParquetCudfShuffleElisionConfig`

This is deliberately a narrow proof of concept. It optimizes one explicit,
verifiable pipeline shape while retaining ordinary Ray Data behavior for every
unsupported or uneconomical case.

See [RESULTS.md](RESULTS.md) for the measured cloud comparison.

## Problem

The target pipeline has this logical shape:

```text
Parquet read
  -> stateful cuDF map_batches tokenizer
  -> groupby(keys, num_partitions=P)
  -> map_groups(group_fn)
  -> downstream operators
```

Ordinary `map_groups()` must place every row for one group in one partition.
With hash shuffle enabled, stock Ray therefore:

1. reads the Parquet data;
2. runs the tokenizer;
3. materializes and transfers tokenized rows through a global hash exchange;
4. sorts rows within destination partitions; and
5. invokes the group UDF once per group.

For the benchmark workload, the tokenized representation is much more
expensive to exchange than the compressed Parquet input is to read. Parquet
row-group metadata provides conservative key bounds that can identify which
row groups might contain a contiguous range of the leading group key.

The optimized path assigns disjoint key ranges to reusable GPU actors. Each
actor directly reads row groups that overlap its range, filters to the exact
range, tokenizes locally, sorts complete groups, and invokes a range-aware
partition UDF. A boundary-spanning row group may be read for more than one
range; disjoint post-read filters ensure that each input row belongs to exactly
one range. The cost model accounts for those duplicate reads.

This is more than deleting two exchange nodes. The selected physical operator
replaces the ordinary Parquet read, tokenizer execution, hash exchange, and
per-group UDF invocation with fused range-driven execution. The benchmark
therefore measures the combined design, including direct distributed cuDF
reads and at most one partition-level GPU call per nonempty range. It does not
isolate the cost of the exchange alone.

## High-level architecture

```mermaid
flowchart TD
    A["Parquet Read"] --> B["cuDF map_batches tokenizer"]
    B --> C["Logical MapGroups"]
    C --> D{"Explicit config and exact eligible shape?"}
    D -- "No" --> E["Stock Repartition or Sort"]
    E --> F["Ordinary per-group MapBatches UDF"]
    D -- "Yes" --> G["Read Parquet footers"]
    G --> H{"First safe P, 2P, or 4P range plan?"}
    H -- "No" --> E
    H -- "Yes" --> I["Range descriptors"]
    I --> J["Reusable fixed GPU actor pool"]
    J --> K["Direct local or KvikIO S3 row-group reads"]
    K --> L["Filter range, tokenize, sort, find boundaries"]
    L --> M["partition_fn once per nonempty range"]
    M --> N["Normal Ray output blocks"]
```

The application always supplies the ordinary group function. It may also
assert an optimized partition contract. Physical planning decides whether that
contract can be used safely and economically.

## Exported developer-alpha API

The commit exports two frozen `DeveloperAPI(alpha)` types from `ray.data` and
adds one optional argument to the public `GroupedData.map_groups()` method.

### `ParquetCudfShuffleElisionConfig`

The benchmark opts in as follows:

```python
config = ray.data.ParquetCudfShuffleElisionConfig(
    partition_fn=build_sequences_partition_gpu,
    shuffle_bytes_per_input_row=42.0,
    peak_gpu_bytes_per_input_row=512.0,
    gpu_memory_bytes=24 * 1024**3,
)

output = (
    tokenized
    .groupby(["User", "Card"], num_partitions=8)
    .map_groups(
        build_sequences_gpu,
        batch_format="cudf",
        compute=ray.data.TaskPoolStrategy(size=4),
        num_cpus=1,
        num_gpus=1,
        zero_copy_batch=True,
        parquet_cudf_shuffle_elision=config,
    )
)
```

The config fields are:

- `partition_fn`: specialized UDF that processes all complete groups in one
  optimized range;
- `shuffle_bytes_per_input_row`: estimated exchange bytes avoided per source
  row;
- `peak_gpu_bytes_per_input_row`: conservative peak GPU-memory estimate per
  selected source row; and
- `gpu_memory_bytes`: configured GPU capacity used to calculate the planning
  budget.

Numeric estimates must be positive and finite. `gpu_memory_bytes` must be a
positive integer. The config is immutable.

The ordinary `map_groups` function remains authoritative for stock execution
and every fallback. The optimized path calls `partition_fn` instead. Ray does
not attempt to transform an arbitrary per-group Python UDF into a vectorized
partition UDF.

A simple reference implementation of the partition contract would be:

```python
def reference_partition_fn(frame, context, **group_kwargs):
    boundaries = context.input_group_boundaries
    for start, end in zip(boundaries, boundaries[1:]):
        group = frame.iloc[start:end]
        yield build_sequences_gpu(group, **group_kwargs)
```

The benchmark's [`build_sequences_partition_gpu`](workload.py) implements the
same semantics with one segmented GPU sort/scatter across the range rather than
the illustrative Python loop. That specialized call shape is why the config
needs a separate `partition_fn` instead of silently reusing arbitrary per-group
code.

### `MapGroupsPartitionContext`

The optimized function receives a cuDF frame and an immutable context:

```python
MapGroupsPartitionContext(
    group_keys=("User", "Card"),
    input_group_boundaries=(0, 12, 29, 45),
)
```

- `group_keys` contains the complete ordered grouping key.
- `input_group_boundaries` contains row offsets into the sorted frame.
- The runtime-generated first boundary is zero and the final boundary is the
  frame length.
- Group `i` occupies
  `frame[boundaries[i]:boundaries[i + 1]]`.
- `num_groups` is `len(input_group_boundaries) - 1`.

The type validates nonempty string keys, an initial zero boundary, integer
boundaries, and strict monotonicity.

## UDF contract: asserted versus verified

Supplying the config asserts properties that Ray cannot infer reliably from
Python code.

The tokenizer is asserted to be:

- synchronous;
- deterministic and retry-safe;
- independent of tokenizer batch boundaries;
- row-count and row-order preserving; and
- preserving the leading group key at every row position.

`partition_fn` is asserted to:

- be synchronous;
- accept one cuDF frame containing complete groups;
- use `MapGroupsPartitionContext` to identify boundaries;
- produce the same output multiset as invoking the ordinary function once per
  group; and
- be safe to invoke once for each nonempty selected range.

The runtime checks the observable subset it can enforce cheaply:

- the tokenizer returns at least one cuDF DataFrame;
- every tokenizer output is a cuDF DataFrame;
- total output row count equals input row count;
- the leading group-key sequence is unchanged at every row position; and
- every composite group-key column exists afterward.

Determinism, batch-boundary independence, full row-order preservation, and
semantic equivalence of the ordinary and partition UDFs remain application
assertions. A failed runtime check fails execution. Ray does not replay the
pipeline with the stock plan after optimized user code has started.

## First-class logical `MapGroups`

Before this change, `GroupedData.map_groups()` eagerly constructed:

```text
Repartition or Sort
  -> MapBatches(wrapped per-group UDF)
```

That expansion erased the identity of the complete `map_groups` request before
physical planning. The patch introduces an internal first-class
[`MapGroups`](https://github.com/bob29947/ray/blob/2fd0d744099e66a614a597f8f22adfd3ee374339/python/ray/data/_internal/logical/operators/map_groups_operator.py)
logical operator carrying:

- group keys;
- resolved partition count and whether it was explicit;
- shuffle strategy;
- original UDF and constructor/call arguments;
- batch format and zero-copy choice;
- compute strategy;
- static and dynamic resource arguments; and
- the optional shuffle-elision config.

The explicit-partition bit matters because the range planner requires an
intentional base partition count, not a context-derived default.

At physical planning,
[`plan_map_groups_op()`](https://github.com/bob29947/ray/blob/2fd0d744099e66a614a597f8f22adfd3ee374339/python/ray/data/_internal/planner/plan_map_groups_op.py)
tries the configured optimizer. If it is absent or rejected, it reconstructs
the former stock lowering exactly:

- keyless grouping: repartition to one block;
- hash or GPU shuffle: keyed repartition with partition-local sorting;
- sort shuffle: global sort by the group keys; and
- existing `_apply_udf_to_groups` behavior through `MapBatches`.

Ordinary functions, callable classes, generators, partial functions, UDF
arguments, compute strategies, resource requirements, and operator names remain
supported on the stock path.

The selection structure is intentionally small. In simplified form, the real
lowering is:

```python
if op.parquet_cudf_shuffle_elision is not None:
    optimized = try_plan_parquet_cudf_shuffle_elision(op, data_context)
    if optimized is not None:
        return optimized

physical_child = physical_children[0]
shuffle_op = _create_shuffle_op(op)
physical_shuffle = plan_all_to_all_op(
    shuffle_op, [physical_child], data_context
)
map_batches_op = MapBatches(
    _build_map_groups_udf(op),
    input_dependencies=[shuffle_op],
    # The real lowering also forwards UDF args, compute, and resources.
)
return plan_udf_map_op(
    map_batches_op,
    [physical_shuffle],
    data_context,
)
```

`try_plan_parquet_cudf_shuffle_elision()` returns `None` for an ordinary
eligibility or cost rejection. This happens before either user UDF executes.

## Exact eligibility detection

The optimized planner runs only after explicit opt-in. It then requires every
condition below.

### Logical shape

- Shuffle strategy is `HASH_SHUFFLE`.
- Group keys are one or more unique, nonempty strings.
- `num_partitions` was explicitly supplied and is positive.
- The exact input chain is:

  ```text
  Read(ParquetDatasource)
    -> MapBatches(tokenizer)
    -> MapGroups
  ```

- No filter, projection, map, limit, or other logical operator intervenes.
- The datasource type is exactly Ray's V1 `ParquetDatasource`.

### Parquet read

- Source is local storage or S3 using ambient filesystem configuration.
- No explicit filesystem, embedded URI credentials, query, or fragment is
  present.
- S3 endpoint overrides are absent and the S3 region is known.
- Custom dataset/batch options, block UDF, explicit schema, partition filter,
  file shuffle, path column, and row-hash column are absent.
- No predicate remains on the datasource and there are no partition columns.
- Projection is nonempty and maps every selected name directly to itself.
- Paths are unique, match their fragments, and have valid listed sizes.
- Filesystem type is exactly PyArrow `LocalFileSystem` or `S3FileSystem`.
- The read has no per-block row limit.
- Read remote arguments contain only an optional `scheduling_strategy` and/or
  `label_selector`; those values must be compatible with worker resources.

### Schema and range key

- Every group key is projected.
- The leading group key exists physically and is an integer column.
- Projected columns are not nested, decimal, dictionary, timezone-aware
  timestamp, or Arrow extension types.
- The leading key has exactly one physical Parquet leaf.
- Every nonempty row group has non-null integral min/max statistics for it.

Only the leading key determines range ownership. Sorting and boundary detection
use the full composite key. Equal leading keys always map to one range, so a
composite group cannot be split across actors.

### Tokenizer

- Tokenizer is a synchronous callable class.
- Batch format is `"cudf"`, `zero_copy_batch=True`, and it declares no row-count
  modification.
- Batch size is an explicit positive integer.
- There is no per-block limit or dynamic remote-arguments callback.
- Compute is a fixed `ActorPoolStrategy` of size `N`.
- Minimum, initial, and maximum actor counts equal `N`.
- `max_tasks_in_flight_per_actor=1` and true actor multithreading is disabled.
- `N <= num_partitions`.

### Group operation

- Ordinary group UDF and `partition_fn` are synchronous.
- Group batch format is `"cudf"` and `zero_copy_batch=True`.
- The group function does not use callable-class constructor arguments.
- There is no dynamic remote-arguments callback.
- `partition_fn` is a callable instance or function, not a class.
- Compute is fixed `TaskPoolStrategy(size=N)`, matching the tokenizer actors.
- UDF arguments contain only `None`, strings, bytes, `int`, `float`, `bool`,
  lists, tuples, or dictionaries with string keys and recursively plain values.

### Resources and error policy

- Tokenizer and group resource dictionaries match.
- Every worker requests exactly one GPU.
- Worker concurrency is absent, `None`, or one.
- User actor/task retry options are absent.
- Read scheduling or label selectors do not conflict with worker resources.
- Checkpointing and nondefault map/actor error policies are disabled.
- `max_errored_blocks == 0`.
- `DataContext.target_max_block_size` is positive.
- Every `DataContext.retried_io_errors` entry is a string.

Each normal rejection has a stable short diagnostic such as `partitions`,
`tokenizer_pool`, `projection_type`, or `read_predicate`.

## Datasource-owned direct-read specification

[`ParquetDatasource`](https://github.com/bob29947/ray/blob/2fd0d744099e66a614a597f8f22adfd3ee374339/python/ray/data/_internal/datasource/parquet_datasource.py)
owns the decision about whether its read can be reproduced safely inside a GPU
actor. The planner does not reconstruct arbitrary read behavior from mutable
datasource internals.

An eligible datasource returns an immutable description containing:

- exact filesystem and source kind (`local` or `s3`);
- normalized paths and discovery-time file sizes;
- exact projected columns;
- physical file schema; and
- S3 region when applicable.

An unsupported read returns a stable reason. This makes future support for
additional Parquet options an explicit datasource decision rather than a
planner guess.

## Footer metadata and source identity

After static eligibility, the planner reads Parquet footers. It does not scan
payload rows, sample exact keys, or build a key histogram.

For each file it:

1. captures source identity;
2. confirms current size matches discovery-time size;
3. reads Parquet metadata through PyArrow;
4. records key min/max and row count for every nonempty row group;
5. sums compressed and uncompressed sizes for projected columns;
6. captures source identity again; and
7. rejects the optimization if the source changed.

Local identity is file size plus `mtime_ns`. S3 identity is content length plus
`VersionId`, or content length plus `ETag` and `LastModified` when no version is
available.

Identity travels in every range descriptor and is checked immediately before
and after each runtime data read. A plan based on one object version therefore
cannot silently read another.

Selection logs report footer bytes and elapsed time. `probe_bytes=0` means no
payload-row probe or exact-key scan; footer and S3 metadata I/O still occur.

## Range cost model

Let:

- `P` be the explicit group partition count;
- `N` be the fixed GPU worker count;
- `R` be total source rows;
- `C` be compressed projected bytes; and
- `U` be uncompressed projected bytes.

The planner tries range counts in this order:

```text
P -> 2P -> 4P
```

It returns the first candidate that passes every threshold. It does not search
arbitrary boundaries or claim to find a globally fastest plan.

For candidate count `K`, the integer domain from the smallest row-group minimum
through the largest row-group maximum is divided into `K` equal-width inclusive
ranges. A row group is assigned to each range its min/max overlaps. Candidates
with more ranges than key values, or with a range selecting no row group, are
skipped.

For each range `i`, the planner estimates selected rows `r_i`, compressed bytes
`c_i`, and uncompressed bytes `u_i`.

```text
row amplification          = sum(r_i) / R
compressed amplification   = sum(c_i) / C
uncompressed amplification = sum(u_i) / U
```

Worst skew is the largest, over the three dimensions, of the largest range
load divided by the mean range load.

The configured GPU budget is:

```text
min(0.70 * gpu_memory_bytes, gpu_memory_bytes - 2 GiB)
```

Estimated peak bytes are:

```text
max over ranges i of max(
    r_i * peak_gpu_bytes_per_input_row,
    u_i,
)
```

Estimated net bytes saved are:

```text
R * shuffle_bytes_per_input_row - (sum(c_i) - C)
```

A candidate passes only when:

- all three amplification values are at most `1.25`;
- worst skew is at most `1.5`;
- estimated peak bytes fit the GPU budget; and
- net savings are at least `N * 256 MiB`.

Thresholds are inclusive. The resulting descriptor for each range records its
inclusive bounds, overlapping files and row-group IDs, and expected source
identity.

The accepted cloud plan used 16 ranges for `P=8`, with operator-label
amplification `1.038` and skew `1.053`.

## Physical operator construction

The specialized operator replaces the normal Parquet-read/tokenizer/shuffle
physical subtree. It does not consume that subtree's data blocks.

The planner creates one tiny Arrow block per range containing a serialized
descriptor. An `InputDataBuffer` feeds them to a fixed actor-backed
`MapOperator` that:

- uses the original worker count and compatible resources;
- permits one range task in flight per actor;
- forces actor restarts and task retries to zero;
- disables generic operator fusion;
- reuses each actor across ranges; and
- exposes the stable name
  `ParquetCudfShuffleElision[backend=...,ranges=...,amplification=...,skew=...]`.

Planner bookkeeping is updated so physical-to-logical mappings contain only
operators reachable from the selected physical root, rather than the unused
stock child planned before specialization.

## Actor initialization and GPU memory

Each actor initializes once and retains its tokenizer and runtime state.

It:

1. establishes ambient AWS state for S3;
2. reads currently available device memory;
3. reserves 2 GiB of live headroom;
4. takes the smaller of that live limit and the planned budget;
5. aligns the maximum to 256 bytes;
6. installs an RMM pool with an initial size of at most 1 GiB;
7. installs the RMM-backed CuPy allocator;
8. configures KvikIO before importing cuDF; and
9. constructs the tokenizer once.

If live memory no longer leaves a positive budget, execution fails rather than
violating the planning assumption.

## Local and S3 reads

Local execution calls `cudf.read_parquet()` with exact projected columns and
row-group IDs.

S3 execution uses cuDF's KvikIO remote path with:

- `kvikio_remote_io=True`;
- 32 threads; and
- 16 MiB task size.

Only ambient AWS configuration is supported. Explicit endpoint overrides and
serialized credentials are rejected. At actor initialization and before each
range task, Botocore refreshes credentials, actor-local AWS environment
variables are updated, stale session tokens are removed when necessary, and
the S3 client is recreated. This supports renewable instance-role credentials
without embedding secrets in the logical plan.

S3 row-group reads use Ray Data's `iterate_with_retry()` and retry only errors
matching `DataContext.retried_io_errors`. Source identity surrounds every
attempt. Exhausted or nonmatching failures propagate. Local reads do not use
this S3-specific retry loop, and broader actor/task retries remain disabled.

The essential actor-side read is equivalent to:

```python
frame = cudf.read_parquet(
    path,
    columns=projection,
    row_groups=selected_row_groups,
)
frame = frame[
    (frame[leading_key] >= range_lower)
    & (frame[leading_key] <= range_upper)
]
```

For S3, the same call uses the cuDF engine with KvikIO remote I/O enabled. The
real implementation also surrounds each read with source-identity checks and
the configured S3 retry matcher.

## Per-range execution

One range task performs these steps:

1. **Read row groups.** Each file's selected IDs are read in chunks of at most
   32 and projected to the requested columns.
2. **Filter exact bounds.** Retain rows satisfying
   `lower <= leading_group_key <= upper`. Overlapping row-group reads cannot
   duplicate output because range predicates are disjoint.
3. **Rebatch.** A deque-based rebatched iterator emits exact tokenizer batches
   plus one final remainder without repeatedly concatenating a growing tail.
4. **Tokenize and check.** Invoke the actor-resident tokenizer, normalize its
   one-or-iterator output, and validate row count and leading-key sequence.
5. **Sort complete groups.** Test sortedness with pylibcudf; if needed, sort by
   all group keys ascending with nulls last.
6. **Find boundaries.** Null-aware GPU comparisons locate the first row of each
   distinct composite group and produce the context boundaries.
7. **Invoke at most once.** If exact filtering leaves rows, call
   `partition_fn(frame, context, *args, **kwargs)` once for the complete range.
   An empty range returns without invoking it. The ordinary per-group UDF is
   not called on this path.
8. **Emit normal blocks.** Accept one output or an iterator and split large
   outputs using `DataContext.target_max_block_size`.

Downstream Ray Data operators receive ordinary blocks and require no special
handling.

## Correctness argument

The design relies on the following guarded invariants:

1. Every file and row group comes from the datasource-owned inventory.
2. Source identity remains stable from planning through data reads.
3. Every nonempty row group has valid, null-free integer bounds for the leading
   key.
4. Every row group that could contain a range is selected for that range.
5. Exact disjoint filters remove footer-statistic false positives.
6. Equal leading keys cannot cross range boundaries.
7. Complete composite keys are sorted before boundaries are calculated.
8. Runtime checks enforce tokenizer row count and the complete leading-key
   sequence; full row order remains part of the asserted contract.
9. The application's `partition_fn` assertion supplies equivalence with
   ordinary per-group execution.
10. Failures propagate once optimized execution begins.

The implementation does not require Parquet files or row groups to be sorted.
As in ordinary distributed `map_groups`, it does not promise a new global
output order. The benchmark verifies the complete output multiset with an
order-insensitive canonical digest.

## Fallbacks and diagnostics

A normal eligibility or cost rejection logs:

```text
ParquetCudfShuffleElision fallback: reason=<stable_reason> probe_bytes=0
```

An unexpected exception during planning logs a warning and traceback, then
uses the stock plan. Planning fallback is safe because no tokenizer or group
UDF has run.

A successful selection logs backend, range count, maximum amplification, skew,
footer bytes/time, estimated peak and budget, estimated net savings, actor
count, and `probe_bytes=0`. Ray statistics expose backend, range count,
amplification, and skew in the physical operator name.

There is intentionally no runtime fallback. Replaying through stock execution
after user code starts could repeat side effects, duplicate work, or mix two
execution models.

## Stock-path compatibility

The logical representation changes, but unconfigured physical behavior remains
the ordinary behavior. The fallback preserves hash, GPU, sort, and keyless
grouping; UDF names and argument forms; function and callable-class compute
defaults; batch format and zero-copy semantics; resources; dynamic remote
arguments; and logical-to-physical metadata.

`CombineShuffles` now understands first-class `MapGroups`. It removes an
immediately redundant repartition when `MapGroups` will lower to a repartition,
or an immediately redundant sort when it will lower to a sort, while preserving
all `MapGroups` fields.

## Files changed and footprint

The Ray commit changes 13 files:

| Status | File | Added | Deleted | Purpose |
|---|---|---:|---:|---|
| Modified | `python/ray/data/BUILD.bazel` | 43 | 0 | Registers unit and GPU tests. |
| Modified | `python/ray/data/__init__.py` | 6 | 0 | Exports the two developer-alpha types. |
| Modified | `python/ray/data/_internal/datasource/parquet_datasource.py` | 164 | 0 | Direct-read eligibility and immutable specification. |
| Modified | `python/ray/data/_internal/logical/operators/__init__.py` | 2 | 0 | Exports internal `MapGroups`. |
| Added | `python/ray/data/_internal/logical/operators/map_groups_operator.py` | 65 | 0 | First-class logical operator. |
| Modified | `python/ray/data/_internal/logical/rules/combine_shuffles.py` | 13 | 0 | Redundant exchange handling after the refactor. |
| Added | `python/ray/data/_internal/planner/parquet_cudf_shuffle_elision.py` | 1,058 | 0 | Eligibility, cost planner, actors, direct I/O, contracts, and diagnostics. |
| Added | `python/ray/data/_internal/planner/plan_map_groups_op.py` | 144 | 0 | Optimized selection and exact stock lowering. |
| Modified | `python/ray/data/_internal/planner/planner.py` | 21 | 9 | Dispatch and reachable physical/logical mappings. |
| Modified | `python/ray/data/grouped_data.py` | 132 | 82 | Config/context, opt-in argument, and logical construction. |
| Added | `python/ray/data/tests/test_parquet_cudf_shuffle_elision_gpu.py` | 111 | 0 | Real GPU selected-path integration. |
| Added | `python/ray/data/tests/unit/test_map_groups_logical.py` | 398 | 0 | Logical refactor, exported contract, and stock behavior. |
| Added | `python/ray/data/tests/unit/test_parquet_cudf_shuffle_elision.py` | 550 | 0 | Planner, datasource, S3, retry, identity, and runtime tests. |

| Scope | Added | Deleted | Net |
|---|---:|---:|---:|
| Production Python | 1,605 | 91 | +1,514 |
| Bazel registration | 43 | 0 | +43 |
| Tests | 1,059 | 0 | +1,059 |
| Entire commit | 2,707 | 91 | +2,616 |

These are physical Git line counts and include declarations, imports, comments,
docstrings, and blank lines. Excluding tests, comment-only lines, docstrings,
and blanks, the production Python diff contains 1,372 source lines added and 58
deleted, or net +1,314.

The three new production modules contain 1,267 physical lines: 1,058 in the
backend, 144 in the lowering, and 65 in the logical operator.

## Test coverage and validation

The added logical tests cover config/context validation, immutability, logical
fields, explicit partition tracking, every stock shuffle mode, UDF forms and
names, compute/resource preservation, mappings, and `CombineShuffles`.

The optimizer unit tests cover local/S3 path rules, datasource eligibility,
first-safe `P`/`2P`/`4P` selection, inclusive cost thresholds, duplicate-read
accounting, footer-only planning, source mutation, exact shape selection,
fallback reasons, rebatching, tokenizer contract failures, S3 retry success and
exhaustion, iterator outputs, one partition call per range, output splitting,
URI encoding, and credential refresh.

The GPU integration test executes a real local Parquet/cuDF pipeline and checks
correct rows, composite groups, tokenizer actor reuse, selected operator name,
range count, and absence of repartition.

Validation run during implementation—not GitHub CI status—included:

- 66 focused Ray CPU tests;
- 98 existing upstream `map_groups` end-to-end tests;
- 25 adjacent tests passed and 3 skipped;
- a real V100 optimized-path integration test;
- native stock and candidate `//:gen_ray_pkg` builds, 8,244 actions each;
- candidate-wheel runtime smoke testing;
- Ruff, formatting, Python compilation, diff, and pinned Buildifier checks; and
- 19 benchmark-runner unit tests.

## Known limitations and non-goals

- **Explicit, not automatic.** Merely seeing Parquet and `map_groups` never
  enables this path. The application must provide the developer-alpha config.
- **Narrow shape.** No arbitrary operator may appear between read, tokenizer,
  and `MapGroups`.
- **V1 Parquet, local or native S3 only.** Other formats, filesystems, endpoint
  overrides, URI credentials, partition columns, predicates, and custom read
  semantics fall back.
- **Integral leading key.** It must be non-null and have complete row-group
  min/max statistics. Composite keys are supported, but only the first key
  owns ranges.
- **Conservative metadata model.** Min/max bounds are not exact distributions.
  Broad bounds increase estimated amplification and may reject a useful plan.
- **Small search.** Only equal-width `P`, `2P`, and `4P` plans are considered.
- **Application estimates.** Ray validates cost-field types, not their accuracy.
- **Whole-range materialization.** An actor accumulates a tokenized range before
  sorting; there is no host/disk spill path.
- **Specialized UDF required.** Ray does not vectorize arbitrary group code.
- **Partial verification.** Some semantic properties must remain assertions.
- **Restricted policies.** Checkpointing, error tolerance, custom broad retries,
  dynamic resources, actor concurrency, and autoscaling pools are rejected.
- **No runtime replay.** Failures after execution begins propagate.
- **No downstream-specific optimization.** Parquet writing and later operators
  are not specially planned.

## Intended follow-up

If the proof of concept is accepted, likely follow-up areas are:

- a reusable partition-aware UDF contract;
- richer logical pipelines with explicit provenance;
- planner-owned or measured cost estimates;
- histogram, sampled, or adaptive range boundaries;
- more leading-key types and filesystems;
- streaming or spillable range execution;
- metrics comparing predicted and actual amplification/memory;
- a wider Parquet-layout, GPU, failure-policy, and workload matrix; and
- deciding whether this alpha argument belongs directly on `map_groups` or in
  a more general range-partitioned operator.

The current proof is intentionally smaller: for one explicit pipeline, Ray can
replace a tokenized hash exchange and per-group invocation path with bounded
direct Parquet range execution, while retaining a stock fallback before any
optimized user code runs.
