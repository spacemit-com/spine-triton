---
name: workspace-cleanup
description: Use when archiving historical spine-triton agent runs or cleaning local workspace records and scoped experiment outputs.
---

# Workspace Cleanup

Read [run lifecycle](../../shared/run.md). Create a unique inventory run at
`.agents/workspace/cleanup-<slug>-<yyyymmdd>/`. Cleanup is a separate task, not
an automatic side effect of finishing development. Respect the user's requested
scope; a migration or review request does not authorize deleting old work.
Remote deployments, shared datasets and normal build trees are outside ordinary
workspace cleanup unless explicitly included by the user.

## Inventory before mutation

From the repository root, begin with read-only inspection:

```bash
git status --short --branch
git worktree list --porcelain
git ls-files -- .agents/workspace/ .agents/history/
git check-ignore --no-index .agents/workspace/probe .agents/history/probe
find -P .agents/workspace -mindepth 1 -maxdepth 1 -printf '%y %f -> %l\n'
```

If workspace does not exist, there are no runs to sweep. Inspect each candidate's
reports, dates, size, active jobs, nested repositories/worktrees and mount points
without following symlinks or traversing copied build trees unnecessarily.
An old date, stale PID or directory name alone does not prove inactivity.

Apply the lifecycle's 14-day/newest-3-per-prefix retention guidance only to
completed, inactive runs. Count the newest three across all dates, not only old
candidates. Keep the current cleanup run, unfinished tasks, dirty/locked worktrees
and uncertain candidates. Show the proposed deletion set and exclusions before
mutation; proceed only within an explicit cleanup request's scope. A dry-run-only
request ends at the inventory, regardless of age or available disk space.

## Archive and verify recovery

Create a unique `.agents/history/<dated-slug>/` without overwriting prior history.
Record a run-to-archive index, base commits, decisions, verification commands and
limits, unresolved work and source paths. Preserve primary reports and unique
experiment code, data and selected logs; do not mistake scratch source for
reproducible build output. Label historical results as historical.

Dirty worktrees stay in place during ordinary retention cleanup. If the user
explicitly requests their removal, first preserve base commit identity, binary
patches against HEAD, staged changes separately, untracked files and symlink
metadata. Identify unique ignored files and deliberately omitted reproducible
outputs. A patch alone does not preserve untracked work. Retain any otherwise
unreferenced base commit needed for recovery. Verify archive readability, member
hashes and recovery completeness before removing sources; if recovery cannot be
established, retain that candidate and explain the limitation.

Archiving does not make a dirty worktree clean or authorize discarding its
changes. Resolving those changes is a separate, explicitly authorized step.
If it remains dirty, retain it and report removal incomplete; do not reset or
force-remove it to finish the cleanup.

Do not silently untrack historical files or rewrite Git history. An existing
tracked record is a boundary violation to report and resolve within the user's
authorization. Keep credentials out of summaries and protect local recovery data.

## Apply the scoped cleanup

Recheck activity and Git state immediately before removal. Delete only the
inventoried, archived, inactive set. Use Git to unregister an explicitly selected
clean worktree; do not use force-removal, broad `git clean`, or filesystem deletion
as a fallback when Git refuses. Do not prune unrelated worktrees or follow symlink
targets. Keep ambiguous candidates while completing independent safe cleanup.

Verify archive readability, retained directories and worktree registration. Save
receipts in `<run-dir>/cleanup.md` and `<run-dir>/handoff.md`; if an empty workspace
was explicitly requested, preserve receipts in history before removing this run.
Report removed items, archives, exclusions and incomplete actions. Directory
checks are not compiler or hardware verification, and cleanup alone does not
authorize a commit or publication.
