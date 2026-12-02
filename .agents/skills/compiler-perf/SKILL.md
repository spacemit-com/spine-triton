---
name: compiler-perf
description: Use when investigating spine-triton compilation latency, kernel or RPC performance regressions, or validating an optimization.
---

# Compiler Performance

Read [build-verify](../build-verify/SKILL.md), [run lifecycle](../../shared/run.md)
and [delegation](../../shared/delegation.md). Use
`.agents/workspace/perf-<slug>-<yyyymmdd>/`; keep protocol, evidence and conclusions
in `<run-dir>/perf.md`.

## Declare the comparison

Record before/after revisions and dirty diffs, imported package and actual
compiler/runtime identities, input hashes/shapes/dtypes, target CPU/features,
pipeline options, threads/affinity and machine load. Declare warmups, repeats,
timing boundary, statistic and acceptance threshold before viewing results.
Separate cold compilation/cache misses, warm execution, kernel time, RPC
transfer and end-to-end latency. Prefer isolated per-run caches when needed;
do not purge shared caches or overwrite deployments to force a comparison.

Inspect `backend/compiler.py`, `backend/driver.py`, `backend/rpc_client.py` and
`backend/proton.py` for the active path and available timing. RPC server kernel
time and client wall time have different boundaries; inspect unit conversion.
Read the selected `python/perf/`, example or raw runner before executing it;
do not assume it verifies correctness or excludes compile/setup overhead.

## Attribute and validate

1. Reproduce the original workload with correctness checked first. Preserve
   failing inputs/outputs. A reference-path pass cannot excuse production
   numerical failure; reference mode is not automatically an oracle.
2. Locate the cost using actual compiler timing, IR, generated code or runtime
   profiling. Confirm supported flags from the selected tools and source.
   Create dump directories under this run before using SPINE_TRITON_DUMP_PATH.
3. Minimize a case while preserving shapes, layouts, memory spaces, synchronization
   and target conditions. Report absolute times, variability and unexplained
   residual; do not sum overlapping profile scopes or mix timing boundaries.
4. Change the evidenced rule at its owning API/lowering/backend layer. Prefer
   semantic/resource predicates; include another input and a boundary case.
   For cross-tool IR, ABI, scheduling or RPC changes, apply
   [compiler-review](../../prompts/compiler-review.md) before dependent edits.
5. Rerun correctness, the reproducer and the original workload with the declared
   protocol. Report adverse results and failed hypotheses, not selected samples.

QEMU timing supports emulator observations only. Hardware speedup claims require
the intended real target with matching artifacts and controlled load. RPC client
wall time alone cannot establish device kernel time. Missing equipment blocks
those claims while permitting independent host-side attribution.

Finish with `<run-dir>/handoff.md`: protocol, raw-data references, correctness,
absolute before/after results, uncertainty, original-workload validation and
missing evidence. Honor branch/commit constraints; do not relax correctness to
claim an optimization.
