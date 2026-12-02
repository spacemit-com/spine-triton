# Run Lifecycle

A run is one execution of a workflow. Use
`.agents/workspace/<prefix>-<slug>-<yyyymmdd>/` with a short English slug.
Use the current date; add a suffix to the slug if the name already exists.
Never reuse another active run's directory or overwrite an older run.

| Prefix | Work |
| --- | --- |
| `dev` | Compiler implementation |
| `review` | Correctness and boundary review |
| `arch-review` | Architecture review |
| `verify` | Standalone build and test verification |
| `perf` | Performance investigation |
| `cleanup` | Inventory, archive and cleanup |
| `docs` | Documentation or harness maintenance |

## Records and resumption

Create only records needed for the task. Source changes belong in the project;
these records and ad hoc reproductions belong in the run directory.

| Artifact | Contents |
| --- | --- |
| `scout.md` | Locations, interfaces, registration and evidence |
| `design.md` | Proposed rules, affected contracts, alternatives and verification |
| `impl.md` | Actual changes, deviations and implementation status |
| `verify.md` | Commands, artifact identities, selected cases and observed results |
| `review.md` | Correctness findings with file/line and reproduction evidence |
| `arch-review.md` | Contract/boundary findings and design decisions |
| `perf.md` | Measurement protocol, raw-data references, attribution and before/after |
| `cleanup.md` | Inventory, archive mapping, deletion receipts and retained candidates |
| `handoff.md` | Current outcome, evidence, unresolved items and next action |

Keep raw logs, IR and experiment data in this directory alongside the reports.
Record branch, base commit, dirty state, scope, build directories and relevant
toolchain versions. A local report can record observed paths; reusable checked-in
files must remain portable. Exclude credentials from reports.
On resume, compare the current worktree and artifacts with those records before
reusing conclusions. Historical PASS is not fresh verification.

## Result vocabulary and ending

- `PASS`: the declared checks actually ran and met their success criteria.
- `FAIL`: observed evidence violates a required criterion; include the cause.
- `BLOCKED`: a required check or decision could not be completed; name what is
  missing. A mix of passes and missing required checks is not an overall PASS.
- `HANDOFF`: delivery state, not a verification verdict. A user-requested
  uncommitted review can finish with HANDOFF plus PASS, FAIL or BLOCKED.

Record skipped, unsupported and out-of-scope checks separately. Unsupported or
zero-selected tests provide no evidence for the intended behavior. Review findings
can be valid without a build; distinguish a static review result from runtime
validation. Write `handoff.md` at task end or interruption, including changed
files, commands/results, limits, remaining work and commit/index state.
Follow [Rule 10](../../AGENTS.md) for commits, honoring the user's current-branch
and no-commit constraints. Do not commit merely because a workflow ended.
Summarize merge-relevant evidence in the user response or MR, not only local logs.

## Retention and history

Workspace and history are ignored and must never be staged. History is local
recovery data, not a shared project document or an automatic backup guarantee.
Promote enduring contract decisions into normal project documentation.

When cleanup is requested, consider completed runs older than 14 days while
retaining at least the newest 3 runs of each prefix, counted across all dates.
Age/count are selection guidelines, not authorization to delete. A user may set
a different scope. Unknown names, unfinished runs, active jobs, symlinks, mount
points and dirty/locked worktrees require inspection and retention when uncertain.
This repository has no automatic retention or forced worktree-removal job.

Use [workspace-cleanup](../skills/workspace-cleanup/SKILL.md) to archive important
conclusions and unique work under `.agents/history/<dated-slug>/` before removing
their sources. Do not expire history in an ordinary workspace sweep.
An ignore rule does not untrack files: check both `git check-ignore --no-index`
and `git ls-files`. Report accidentally tracked records; do not silently alter
the user's index or rewrite history.

Concurrent writers need isolated worktrees or serialized edits and Git index
operations; a separate log directory alone is not isolation. See
[delegation](delegation.md). Stop and report a blocker when further attempts need
new input or environment changes; retries without new evidence do not count as
progress. Continue independent authorized work when possible.
