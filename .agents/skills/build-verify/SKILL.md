---
name: build-verify
description: Use when building or verifying spine-triton language, lowering, backend, runtime or packaging changes.
---

# Build and Verify

Read [contribution requirements](../../../CONTRIBUTING.md) and
[run lifecycle](../../shared/run.md). Reuse the task run or create
`.agents/workspace/verify-<slug>-<yyyymmdd>/`; record commands, artifact identities,
selected cases and results in `<run-dir>/verify.md`.

## Select a safe build

This is a Triton plugin loaded through `TRITON_PLUGIN_DIRS`, not a standalone
CMake project. Inspect `LLVM_VERSION`, `triton/CMakeLists.txt`, its setup/build
integration, the actual `CMakeCache.txt`, and selected scripts. Record plugin,
Triton, spine-mlir, spine-runtime and MLIR bindings versions and host/target
architecture. Their LLVM generations are not necessarily identical.

Inspect parent and submodule status first. Full `scripts/build.sh`,
`build_native.sh`, `build_whl.sh` and `build_x86_rpc.sh` reset/checkout/clean
`triton/`; some also remove build/dist trees. `scripts/common.sh` replaces
vendored bindings/headers. Use an isolated checkout/build for such operations
when needed; do not discard existing work or overwrite shared installations.
`build.sh` sets a RISC-V toolchain even with an arch argument; use actual script
behavior rather than the README's historical generic invocation.

For an existing compatible parent build, set `TRITON_BUILD_DIR` to the verified
directory and build affected targets, for example:

```bash
cmake --build "$TRITON_BUILD_DIR" --target spine-triton-opt --parallel
```

Do not hard-code platform/Python suffixes under `triton/build/`. For a fresh
build, inspect the chosen script's required LLVM, spine-mlir, spine-runtime,
bindings and target Python/toolchain inputs. Packaging checks must inspect the
actual tools, libraries, headers and bindings installed into the package.

## Choose executable evidence

| Change | Read and verify |
| --- | --- |
| IR/Pass | `test/CMakeLists.txt`, generated lit site, relevant `test/Conversion/`, `test/Dialect/` or `test/Transform/` case |
| Python/API/launcher | Selected `python/tests/` or examples and their fixtures, actual imported package and runtime |
| Mixed/LLVM-direct | Selected `python/tests/raw/` case, bindings loader, compilation and execution path |
| Harness/docs | Checker, checker regressions, local links and applicable hooks; no compiler rebuild |

The lit target is `check-spine-triton-lit-tests`, but current source/site files
still use `TRITON_SHARED_*` and `triton-shared-opt`; the produced tool is
`spine-triton-opt`. Inspect the generated site under the plugin's parent build
directory, source root, tools and RUN lines before claiming runnable coverage.
Report broken configuration as BLOCKED; do not silently rename tools, skip
cases or expand a task into test-infrastructure repair. Zero selected/all
unsupported cases and a successful build alone are not execution PASS.

Python CPU tests may load `libspert` and require actual hardware or an explicitly
configured RPC target. Inspect collection and fixtures. `test_pack.py` uses a
script entrypoint; pytest collection is not equivalent to execution.
`python/tests/conftest.py` writes `result.json` in cwd. For a verified runtime,
an existing example node can be run from the task directory:

```bash
REPO_ROOT=$(git rev-parse --show-toplevel)
# RUN_DIR is this task's existing absolute workspace directory.
(
  cd "$RUN_DIR"
  python3 -m pytest "$REPO_ROOT/python/tests/test_smt.py::test_descriptor_load" -v
)
```

Confirm package/tool provenance, not just environment settings.
`SPINE_TRITON_OPT_PATH` is only a fallback when the packaged tool is absent;
`SPINE_MLIR_OPT_PATH` selects downstream spine-opt. Inspect `backend/env.py` for
resolution. Create `SPINE_TRITON_DUMP_PATH` under the run before requesting dumps.

Report host/cross compilation, native/RPC/QEMU execution, numerical checks and
performance separately. Use fresh artifacts and a stated target supplied by the
environment; never invent device access. Missing dependencies/devices block only
the affected claims. Run applicable hooks, record skipped/failing checks, and
finish with `<run-dir>/handoff.md` within the user's branch/commit constraints.
