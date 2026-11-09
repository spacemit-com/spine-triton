# Agent Harness

Read [project rules](../AGENTS.md) and [contribution requirements](../CONTRIBUTING.md)
first. This harness adapts the role/workflow/run structure used by spine-mlir
to this repository's Triton plugin, language APIs, backend and execution paths.
Commands and contracts come from this checkout, not a sibling project's setup.

## Layout and discovery

| Path | Purpose | Versioned |
| --- | --- | --- |
| `agents/` | Instructions for a worker or a locally performed role | Yes |
| `prompts/` | Workflows applied to a concrete request | Yes |
| `skills/` | Task-specific procedures with SKILL.md metadata | Yes |
| `shared/` | Run lifecycle and delegation contracts | Yes |
| `workspace/` | Per-task plans, reports, logs and experiments | No |
| `history/` | Local recovery archives | No |

Unknown direct children stay ignored. Do not force-add run records. Roles are
instructions, not permission enforcement; prompts are not registered slash
commands. No installer is required: read the selected file directly if the
runtime does not discover it. Do not assume a model, MCP service or device setup.

## Choose a workflow

| Request | Entry |
| --- | --- |
| Implement a language, binding, dialect, lowering or backend change | [compiler-dev](prompts/compiler-dev.md) |
| Review correctness and test evidence | [code-review](prompts/code-review.md) |
| Review cross-tool IR, ABI or architecture | [compiler-review](prompts/compiler-review.md) |
| Build, test or verify a package/change | [build-verify](skills/build-verify/SKILL.md) |
| Investigate compile-time or generated-code performance | [compiler-perf](skills/compiler-perf/SKILL.md) |
| Inventory, archive or clean local run records | [workspace-cleanup](skills/workspace-cleanup/SKILL.md) |

Roles: [codebase-scout](agents/codebase-scout.md),
[compiler-engineer](agents/compiler-engineer.md),
[qa-inspector](agents/qa-inspector.md),
[compiler-architect](agents/compiler-architect.md).
Shared contracts: [run lifecycle](shared/run.md), [delegation](shared/delegation.md).

For example: ask an agent to read `prompts/compiler-dev.md` and investigate a
descriptor-view shape mismatch, supplying the reproducer, expected behavior
and branch/commit constraints in place of `$ARGUMENTS`. Explanation-only work
does not start implementation. Small tasks can stay local; measured performance
work uses the performance skill before generic implementation.

## Maintenance and checks

Add reusable instructions only after an observed gap. Update the index,
references and affected workflows together. Keep machine paths, credentials,
deployment addresses and per-run measurements out of shared configuration.

From the repository root, with Python 3.9+ and Git:

```bash
python3 scripts/ci/check_agent_harness.py
python3 -m unittest discover -s scripts/ci/tests -p 'test_agent_harness.py'
```

The checker verifies discovery links, role/skill metadata, shared workflow
references and ignore/index boundaries. It does not verify rule semantics,
branch/MR naming, runtime permissions or compiler correctness. The pre-commit
hook always runs the checker, including changes that only delete configuration;
CI also runs its regressions. Applicable hooks must run
before commits. See the contribution guide for actual lint exclusions and
verification scope. CI triggers do not guarantee device or performance coverage.
