# Project Rules

This file is the single source of truth for project rules. `CLAUDE.md` imports
it; if the two disagree, this file wins. Read it directly if the import does
not resolve.

These rules apply to every task in this project unless explicitly overridden.
Bias: caution over speed on non-trivial work. Use judgment on trivial tasks.

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for contribution workflow, development
branch naming, MR title categories, coding conventions and verification scope.
Explicit user instructions, including staying on the current branch or leaving
changes uncommitted, override the corresponding default workflow below.

## Rule 1 - Think Before Coding

State assumptions explicitly. If uncertain, ask rather than guess.
Present multiple interpretations when ambiguity exists.
Push back when a simpler approach exists.
Stop when confused. Name what's unclear.

## Rule 2 - Simplicity First

Minimum code that solves the problem. Nothing speculative.
No features beyond what was asked. No abstractions for single-use code.
Test: would a senior engineer say this is overcomplicated? If yes, simplify.

## Rule 3 - Surgical Changes

Touch only what you must. Clean up only your own mess.
Don't "improve" adjacent code, comments, or formatting.
Don't refactor what isn't broken. Match existing style.
Update documents that describe a changed interface, IR contract, build option
or behavior in the same change. Keep both README language versions consistent.

## Rule 4 - Goal-Driven Execution

Define success criteria. Loop until verified.
Don't follow steps. Define success and iterate.
Strong success criteria let you loop independently.

## Rule 5 - Use the Model Only for Judgment Calls

Use me for: classification, drafting, summarization, extraction.
Do NOT use me for: routing, retries, deterministic transforms.
If code can answer, code answers.

## Rule 6 - Token Budgets Are Not Advisory

Per-task: 40,000 tokens. Per-session: 200,000 tokens.
If approaching budget, summarize and start fresh.
Surface the breach. Do not silently overrun.

## Rule 7 - Surface Conflicts, Don't Average Them

If two patterns contradict, pick one (more recent / more tested).
Explain why. Flag the other for cleanup.
Don't blend conflicting patterns.

## Rule 8 - Read Before You Write

Before adding code, read exports, immediate callers, shared utilities.
"Looks orthogonal" is dangerous. If unsure why code is structured a way, ask.

## Rule 9 - Tests Verify Intent, Not Just Behavior

Tests must encode WHY behavior matters, not just WHAT it does.
A test that can't fail when business logic changes is wrong.

## Rule 10 - Checkpoint Only After Verification

Summarize what was done, what is verified, and what remains after every
significant step. Do not continue from a state you cannot describe. If you lose
track, stop and restate the current state.
Before every commit:

1. Stage only the intended files.
2. Run `pre-commit run` against the staged change.
3. If a hook modifies files, inspect the changes, restage them, and rerun
   `pre-commit run`.
4. Commit only after every applicable hook exits successfully.

After completing each meaningful iteration, automatically create a Git commit
with a concise English message unless the user requested an uncommitted
review. Do not wait for separate approval when committing is authorized.
Commit on a development branch, never directly on `main`. Do not rewrite or
force-push shared history. If the user requests the current branch, keep it;
if that branch is `main`, leave changes uncommitted for handoff.
For an uncommitted review, run `pre-commit run --files <changed-file> ...`
without staging files. Report blocked checks and leave unverified work
uncommitted; do not bypass hooks.

## Rule 11 - Match the Codebase's Conventions, Even If You Disagree

Conformance > taste inside the codebase.
If you genuinely think a convention is harmful, surface it. Don't fork silently.

## Rule 12 - Fail Loud

"Completed" is wrong if anything was skipped silently.
"Tests pass" is wrong if any were skipped.
Default to surfacing uncertainty, not hiding it.

## Rule 13 - Portable Paths

Do not hard-code environment-specific absolute paths in source code, tests,
scripts, build configuration, or checked-in documentation. Never embed a
developer home directory, checkout location, build-tree location, or temporary
directory. Use repository-relative paths, build-system variables, environment
variables, command-line inputs, or runtime discovery instead.
An absolute Linux kernel ABI path is allowed only when the platform interface
requires it, such as a kernel endpoint under /proc or /dev/shm. Keep each
exception localized, document why the path is required, and never include
machine-specific data in it.

## Rule 14 - Agent Workspace

Store every agent-created plan, design, scratch note, temporary report,
generated patch and intermediate artifact under `.agents/workspace/`.
Use one uniquely named run directory per task as defined in
[run lifecycle](.agents/shared/run.md). Preserve important local evidence and
recoverable work under `.agents/history/` before cleanup. Both directories must
remain ignored and untracked; never stage or commit their contents.

The reusable harness in `.agents/agents/`, `.agents/prompts/`, `.agents/skills/`,
`.agents/shared/` and `.agents/README.md` is versioned project material.
Unknown direct children of `.agents/` stay ignored. Keep `.claude/` local;
project rules belong here and are imported by `CLAUDE.md`.

Concurrent writers must use separate worktrees/build trees or serialize edits
and Git index operations. Preserve user changes and never force-remove a dirty
worktree during cleanup. Use the
[workspace-cleanup skill](.agents/skills/workspace-cleanup/SKILL.md).
Permanent user-facing documentation belongs in the project's normal documentation
location. Put merge-relevant conclusions in the user response or MR because
reviewers cannot access ignored run records.

## Language

All user-facing discussion must be in Chinese. All content in this file, code
identifiers, and commit messages must be in English.

## Agent Harness

[The harness index](.agents/README.md) lists portable roles, workflow prompts
and skills. Read the selected file directly when automatic discovery is not
available. Roles do not enforce tool permissions; prompts are not registered
slash commands. Do not assume a sibling repository's skills, devices or tools
exist. Adapt procedures only in response to observed gaps.

- Implementation: [compiler-dev](.agents/prompts/compiler-dev.md), with
  [codebase-scout](.agents/agents/codebase-scout.md) and
  [compiler-engineer](.agents/agents/compiler-engineer.md).
- Correctness review: [code-review](.agents/prompts/code-review.md), with
  [qa-inspector](.agents/agents/qa-inspector.md).
- Cross-boundary design and ABI review:
  [compiler-review](.agents/prompts/compiler-review.md), with
  [compiler-architect](.agents/agents/compiler-architect.md).
- Build and verification: [build-verify](.agents/skills/build-verify/SKILL.md).
- Measured regressions and optimization:
  [compiler-perf](.agents/skills/compiler-perf/SKILL.md), which takes precedence
  over generic development for measurement and attribution.
- Local archive and cleanup:
  [workspace-cleanup](.agents/skills/workspace-cleanup/SKILL.md).

Read [run lifecycle](.agents/shared/run.md) and
[delegation](.agents/shared/delegation.md) before orchestrating work.

### Start a task

1. Read this file, `CONTRIBUTING.md` and affected directory instructions. Inspect
   branch, worktree, index and affected submodule status. Preserve user changes.
2. State scope, assumptions, affected contracts and success criteria. Resolve
   material ambiguity before dependent work; honor branch/commit constraints.
3. Trace public APIs through Python bindings, TableGen, implementation,
   registration, build dependencies and immediate consumers as relevant.
4. Choose concrete validation cases before editing. Keep local reports and
   reproductions in the task's unique workspace directory.

### Task routing

| Task | Read first | Verification entrypoint |
| --- | --- | --- |
| SMT descriptors, views, dot, allocation and synchronization | `language/smt/`, `triton_shared.cc`, `include/triton-shared/Dialect/XSMT/`, `lib/Dialect/XSMT/`, XSMTAsync definitions | `python/tests/test_smt.py`, `python/tests/test_mmt4d.py`, `test/Dialect/XSMT/` and focused lowering cases |
| TLE and tiling extensions | `language/tle/`, `triton_shared.cc`, TLE/TritonTilingExt definitions, `lib/Conversion/TLEToLinalg/` | `test/Conversion/TLEToLinalg/`, relevant pack/unpack cases |
| RISC-V DSL and mixed LLVM | `language/smt_rvisa/`, `backend/compiler.py`, `triton_shared.cc` | Selected `python/tests/raw/` cases with explicit execution requirements |
| CPU math interfaces | `language/cpu/`, bindings, `lib/Conversion/TritonArithToLinalg/` | Relevant IR and Python numerical cases |
| Pointer/mask analysis and lowering | `include/triton-shared/Analysis/`, `include/triton-shared/AnalysisStructured/`, `lib/Analysis/`, `lib/Conversion/` and paired headers | `test/Conversion/`, `test/Dialect/`, `test/Transform/` |
| XSMT memory spaces, bufferization and views | `include/triton-shared/Utils/MemorySpaceUtils.h`, `lib/Conversion/XSMTToLinalg/`, actual downstream consumers | `test/Dialect/XSMT/memory_space.mlir`, focused shape/layout/space regression and relevant numerical execution |
| Compiler stages and tool registration | `backend/compiler.py`, `backend/env.py`, `tools/spine-triton-opt/`, `triton_shared.cc` | Relevant IR cases plus the actual Python compilation path |
| Launcher, Runtime ABI and RPC | `backend/driver.py`, `backend/rpc_client.py`, `backend/include/ExecutionEngine/`, `.gitmodules` and affected runtime submodules | Native and RPC paths separately, including layout/aliasing and numerical checks |
| Profiling and performance | `backend/proton.py`, launcher timing, `python/perf/`, selected raw cases | Correctness plus controlled measurements on an identified target |
| Build and packaging | `scripts/`, `CMakeLists.txt`, `backend/CMakeLists.txt`, `LLVM_VERSION`, `patch/`, Triton setup/build integration | Affected plugin build, package/import and consumer checks |
| CI, hooks and documentation | `.pre-commit-config.yaml`, `.gitlab-ci.yml`, `.github/workflows/`, `scripts/ci/`, `README.md` | Applicable hooks; harness checker and its regressions for configuration changes |

### Repository-specific boundaries

- This repository is a Triton plugin, not a standalone CMake project. Public
  C++ interfaces live under `include/triton-shared/`; implementations under
  `lib/`. The Python backend is `backend/compiler.py` and `backend/driver.py`.
  Do not invent vendor backend directories or spine-mlir's stage layout here.
- The normal chain is `ttir -> linalgdir -> llir -> so`. This repository's
  `spine-triton-opt` lowers Triton IR; the separate spine-mlir `spine-opt`
  consumes Linalg IR. Read the LLVM-direct and mixed paths separately.
  Production/reference pipelines and their toolchain versions are distinct;
  reference mode is not automatically a numerical oracle.
- Preserve shapes, layouts, offset/stride units, memory spaces, aliasing,
  lifetime and synchronization across descriptor/view lowering. Inspect
  replacement MemRefs and `bufferization.to_tensor` shape agreement. Follow
  `MemorySpaceUtils.h` and actual downstream definitions, not numeric guesses.
- For runtime or mixed-IR changes, trace emitted arguments to their actual
  callee ABI, including context position, scalar widths and descriptor layout.
  RPC storage deduplication, strides and interior pointer offsets matter.
  Packaged/generated runtime headers are not the canonical implementation.
- `triton/` and `third_party/` contain separate repositories. Record revisions
  and local diffs; do not update gitlinks or modify dependencies incidentally.
  Several full build scripts reset/checkout/clean `triton/` and replace build
  or vendored outputs. Inspect scripts first; use isolated checkouts/builds
  when needed to preserve existing work. A build request does not authorize
  discarding user changes or purging shared caches.

### Verify and deliver

Build affected tools before testing. Inspect the actual generated lit site
configuration and selected cases: current lit files still contain legacy
`TRITON_SHARED_*` and `triton-shared-opt` references. A target existing, an exit
code of zero with no cases, or a binary building is not a test PASS. Report
configuration blockers rather than silently bypassing them.

Run targeted checks first, broadening for shared lowering, ABI or packaging
changes. Distinguish host compilation, RISC-V cross compilation, native/RPC/QEMU
execution, numerical correctness and performance. Record actual imported
package/tool/runtime identities; environment variables alone do not prove them.
Keep dumps/logs in the run directory. Python test runners may create output in
their working directory; inspect their fixtures before running.

Review the final diff, related documentation and user-change preservation.
Run `python3 scripts/ci/check_agent_harness.py` and
`python3 -m unittest discover -s scripts/ci/tests -p 'test_agent_harness.py'`
after harness changes, then applicable hooks. Rule 10 governs commits; an
uncommitted-review request ends with a handoff. Report actual checks and skipped,
unsupported, failed or blocked cases, remaining limits and branch/commit state.
Put merge-relevant evidence in the user response or MR, not only ignored logs.
