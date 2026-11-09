---
description: Review a spine-triton diff for correctness, boundary consistency and test evidence.
argument-hint: "<files, revision range or diff>"
---

# Code Review

Review `$ARGUMENTS` using `.agents/shared/run.md` and
`.agents/shared/delegation.md`. Create a unique run at
`.agents/workspace/review-<slug>-<yyyymmdd>/`.

Confirm scope; when unspecified, inspect status, staged/unstaged diffs and
relevant untracked files, including scoped submodule changes. Supply the actual
diff, user constraints and evidence to
[qa-inspector](../agents/qa-inspector.md). Do not expand static review into
expensive builds or device runs without task need.

Check actual APIs, bindings, registrations, rewrite invariants, callers and
tests. Use [compiler-review](compiler-review.md) for cross-tool or ABI questions.
Parallel review must avoid conflicting source/build output writes.

Write `<run-dir>/review.md`: actionable issues first, with file/line, trigger,
impact and evidence; then checked scope, commands/results and limits. No static
findings does not imply runtime PASS. End with `<run-dir>/handoff.md`. Do not
fix code unless fixes were requested; do not stage, commit or push review records.
