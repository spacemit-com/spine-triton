---
description: Implement a spine-triton language, binding, dialect, lowering or backend change.
argument-hint: "<change and success criteria>"
---

# Compiler Development

Apply this workflow to `$ARGUMENTS`. Read `.agents/shared/run.md` and
`.agents/shared/delegation.md`; create a unique run at
`.agents/workspace/dev-<slug>-<yyyymmdd>/`.

1. Define scope, affected contracts, success criteria and user constraints.
   Inspect parent/submodule status. Answer explanation-only requests from
   sources; use [compiler-perf](../skills/compiler-perf/SKILL.md) for measured
   regressions or optimization.
2. Follow [codebase-scout](../agents/codebase-scout.md) and record evidence in
   `<run-dir>/scout.md`. Read actual consumers and test/build integration.
3. Follow [compiler-engineer](../agents/compiler-engineer.md). Local fixes may
   proceed directly. For language/IR/ABI boundaries, mixed/RPC semantics,
   memory/synchronization or stage-order changes, first record invariants and
   verification in `<run-dir>/design.md` and apply
   [compiler-review](compiler-review.md). Resolve blocking questions; do not
   repeat approval for decisions already authorized by the task.
4. Implement the scoped change and related docs. Record `<run-dir>/impl.md` and
   apply [build-verify](../skills/build-verify/SKILL.md).
5. Apply [code-review](code-review.md), using an independent reviewer when
   warranted and available. Recheck affected contracts, fix evidenced defects
   and rerun invalidated checks.

End with `<run-dir>/handoff.md`, preserving current-branch/no-commit constraints.
A design/review result does not authorize a push or unrelated change.
