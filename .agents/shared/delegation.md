# Delegation

Roles under `agents/` are portable instruction files. Read the chosen role and
provide its contents with the concrete task; do not assume the runtime discovers
role files or that a worker inherits the conversation, user constraints or rules.

Use delegation when requested or when an applicable workflow calls for an
independent review and the runtime permits it. Small, tightly coupled work can
stay local. Inspect the available tools; use the actual spawn/status/message
interfaces exposed by that environment. No common cross-runtime API is assumed.
If delegation is unavailable or prohibited, perform the steps sequentially and
identify the review as self-review rather than claiming independence.

## Worker contract

Supply:

- Goal, scope, success criteria and relevant user constraints, including branch
  and commit instructions.
- Checkout, base revision/diff, relevant project rules and selected role text.
- Owned files and whether source edits, verification commands or only reads are
  allowed; reports may be written only to the assigned run directory.
- Needed interfaces, prior evidence, expected report and unresolved questions.

Role metadata does not enforce filesystem or tool permissions. State access
limits explicitly. A read-only scout cannot run formatting or build commands.
A verifier may write build outputs and its assigned report but cannot change
source files; hooks that fix files belong to the coordinating agent.
Do not set model overrides unless the user or applicable instructions require it.

## State and verification

Read-only workers may share a checkout. Serialize source/build writers or give
them separate worktrees and build trees; parallel tests must not race on the same
outputs. An isolated Git index alone does not isolate filesystem edits.
Workers never stage, commit, push, reset or clean shared files. The coordinator
owns integration and obeys the original user authorization.

Keep independent review separate from the implementing worker. Reports must
include concrete file/line evidence or commands and observed results. Inspect the
actual diff and artifacts; a worker's summary alone does not establish a PASS.
Preserve user changes when applying fixes, and rerun checks invalidated by them.
Handle approval/environment blockers in the coordinator; delegation does not
grant extra authority. End using the [run lifecycle](run.md).
