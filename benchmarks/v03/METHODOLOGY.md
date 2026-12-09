# AttnWitness v03 benchmark methodology

## Purpose

Measure the exact tiled relation checker, not model inference or attention-kernel throughput. The benchmark is deterministic, CPU-only and fail-closed: a report is published only after structural validation, exact-count checks, cross-tile equivalence checks and the peak-RSS policy all pass.

The checked-in [`smoke.json`](smoke.json) and [`full.json`](full.json) are raw output from the million-cell smoke and complete 256/512/1024-token profiles. Nightly and manually dispatched full runs are uploaded as workflow artifacts rather than rewriting this evidence on every commit.

## Profiles

| Profile | Relation shapes | Tile sizes | Fresh processes per shape | Logical cells |
|---|---|---|---:|---:|
| `smoke` | 512 tokens × 4 heads | 32, 128, 512 | 9 | 1,048,576 |
| `full` | 256, 512 and 1024 tokens × 4 heads | 32, 128, 512 | 15 per shape | 262,144; 1,048,576; 4,194,304 |

Every shape uses batch size 1. The full matrix therefore contains 45 independently timed child processes and covers all three requested token lengths.

## Workload and exact truth

Tokens are independently declared as 64-token packed segments with a causal contract. A single deterministic `N × N` boolean base mask is broadcast across four heads; the checker still scans `heads × N²` logical cells. The base relation contains, per head:

- two forbidden visible edges (one future edge and one cross-segment edge);
- four missing required edges (one missing self edge and three in an empty query row);
- one empty required query.

For the four-head profiles, every tile and repeat must report exactly:

```json
{"forbidden_edge": 8, "missing_edge": 16, "empty_query": 4}
```

The exact violation count is 28. Every sample must retain all 28 deterministic finding witnesses in category/head/coordinate order; `findings_truncated` must be false. The benchmark requests `max_evidence=0`, so context-window evidence is intentionally empty while the concrete findings remain complete. Finding/evidence retention caps do not affect these counters. This nonzero workload ensures that equivalence checks cover counts and witnesses rather than only a trivial all-zero PASS.

For an `N`-token, `H`-head shape, exact coverage is `H × N²` total, checked and constrained cells, `H × N` nonempty required queries, zero unconstrained cells, `complete_relation_contract=true`, `sampling=false`, and `min(tile_size, N)²` largest-tile cells. Missing or contradictory values fail validation even when the result hashes are recomputed.

## Process isolation and timing

Each sample starts a new Python interpreter. The parent assigns a contiguous, monotonically increasing `invocation_id` immediately before each `subprocess.run` launch and passes it to that child. The child echoes the ID and reports its `process_id` and `parent_process_id`; the parent verifies all three before accepting the output. Report validation requires ordered unique invocation IDs, one consistent launcher PID and a child PID distinct from that launcher. Operating-system PID reuse is allowed because launch identity, not PID uniqueness, binds evidence to an actual child invocation.

Imports, policy creation, mask construction and garbage collection before timing are outside the measured interval. The child measures only `audit(...)` with `time.perf_counter()`. Process startup is consequently excluded from runtime but included in peak RSS.

The parent records every sample and reports:

- `runtime_median_seconds`: ordinary median of child audit runtimes;
- `runtime_p95_seconds`: nearest-rank 95th percentile (`ceil(0.95 × sample_count)`th sorted value);
- `peak_rss_bytes`: maximum OS peak RSS across the shape's child processes;
- `workload_peak_bytes`: the same high-water mark minus the pre-audit baseline, i.e. what the audit itself added.

With three smoke samples, nearest-rank p95 is the maximum. Five full samples provide a slightly broader tail estimate; these are descriptive measurements, not a statistical confidence interval.

## Memory policy

The default and CI-enforced ceiling is **128 MiB (134,217,728 bytes) of workload growth per child process**. The smoke profile is exactly 1,048,576 logical cells and fails if any child's audit adds more than this above its pre-audit baseline.

Peak RSS is process-wide, not Python heap tracing:

- Windows: `GetProcessMemoryInfo().PeakWorkingSetSize`;
- Linux/BSD: `getrusage(RUSAGE_SELF).ru_maxrss`, converted from KiB;
- macOS: `ru_maxrss`, already in bytes.

The measured growth covers the relation tiles and the retained result. The interpreter and library baseline is excluded because it is a property of the host, not of the workload: the same audit adds roughly 30 MiB on a machine whose NumPy links a small BLAS and several hundred MiB where it does not, which says nothing about AttnWitness. The raw whole-process peak is still reported as `peak_rss_bytes` for anyone who wants the absolute figure.

It is not a promise about total machine memory, concurrent jobs, caller-owned arrays outside this workload or peak memory of another implementation. The bound is checked against the measured growth rather than inferred from tile area.

## Result identity and mandatory equivalence

Each sample stores the complete `AuditResult.to_dict()` payload. Two SHA-256 hashes use canonical JSON (`sort_keys=true`, compact separators, UTF-8, no NaN):

- `raw_result_sha256` covers the entire result, including tile geometry;
- `result_sha256` excludes only `coverage.tile_size` and `coverage.largest_tile_cells`.

A shape is equivalent only when every sample at every tile size has identical:

- verdict;
- exact total and per-category counts;
- semantic result hash (including retained findings, preview and invariant coverage);
- total, checked, constrained, unconstrained and nonempty-query coverage;
- `sampling=false` and complete-contract status.

Any mismatch aborts the run with a nonzero exit before report publication. Every tile must form exactly one equivalence key; an empty or malformed coverage set cannot pass vacuously. The validator requires the complete canonical `AuditResult.to_dict()` schema for every sample, with exact JSON types and values and no missing or extra fields. This includes the nonempty first-batch/head preview, its visibility and declaration matrices, the empty context-evidence list required by `max_evidence=0`, and `evidence_truncated=true`; findings remain complete and `findings_truncated=false`. It also recomputes hashes and runtime summaries, checks the literal workload counters and retained findings, enforces every exact coverage field above, verifies parent-bound launch identities and rejects nonfinite/negative runtimes. Malformed JSON value types fail closed with controlled diagnostics. Benchmark report schema version 2 adds the required process-launch evidence; the underlying `AuditResult` schema is unchanged.

## Environment and provenance

Raw reports record Python/implementation, NumPy and AttnWitness versions, platform/OS/machine, CPU model, logical CPU count, source commit, dirty state and a SHA-256 fingerprint of the package source plus benchmark script. The fingerprint identifies the measured code even when the working tree has no commit or is dirty. Hardware and software fields describe the recorded run; they do not claim cross-hardware reproducibility of timings.

## Reproduce

From a repository checkout with Python 3.10+ and NumPy 2+:

```sh
# Million-cell CI smoke; enforces 128 MiB per child.
python scripts/benchmark.py --profile smoke --memory-ceiling-mib 128 \
  --output benchmarks/v03/smoke.json

# Full 256/512/1024-token matrix.
python scripts/benchmark.py --profile full --memory-ceiling-mib 128 \
  --output benchmarks/v03/full.json

# Fail closed on malformed, inequivalent or over-budget evidence.
python scripts/benchmark.py --validate benchmarks/v03/smoke.json \
  --profile smoke --memory-ceiling-mib 128
```

CI runs the smoke on pushes, pull requests, manual dispatches and `v*` tags. The full profile runs nightly at 03:17 UTC and on manual dispatch. Both jobs upload raw JSON artifacts, including failed-run output when a report was written. The test matrix also exercises benchmark validation and real child-process execution on every supported Python/OS job.

## Limits

This benchmark characterizes one synthetic packed-causal workload on CPU. It does not measure GPU kernels, real model masks, memory allocator behavior under unrelated workloads, energy use or whole-model safety. Tile equivalence is a mandatory correctness property for this workload, not a substitute for the broader functional test suite.
