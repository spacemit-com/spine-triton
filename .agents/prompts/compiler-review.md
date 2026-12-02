---
description: Review spine-triton architecture, cross-tool IR and execution ABI in a design or diff.
argument-hint: "<design, files or diff>"
---

# Compiler Architecture Review

Review `$ARGUMENTS` using `.agents/shared/run.md` and
`.agents/shared/delegation.md`. Create a unique run at
`.agents/workspace/arch-review-<slug>-<yyyymmdd>/`.

Apply [compiler-architect](../agents/compiler-architect.md) to the actual design
or diff. Focus on ownership, producer/consumer contracts, pipeline choices,
memory spaces and allocation, native/mixed/RPC ABI and package compatibility.
Read each boundary's source before judging. Separate violations from preference.

For designs, name contract questions that block implementation. For diffs,
compare against intended invariants. Use [code-review](code-review.md) for
ordinary correctness/test evidence; architecture PASS proves neither numerical
correctness nor performance.

Write `<run-dir>/arch-review.md` with blocking issues, follow-ups, evidence and
unresolved questions; use shared PASS/FAIL/BLOCKED vocabulary. Finish with
`<run-dir>/handoff.md`, preserving source, branch and index. Disclose when the
implementer performed self-review because an independent reviewer was unavailable.
