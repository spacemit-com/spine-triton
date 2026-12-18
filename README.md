## spine-triton

spine-triton is forked from [microsoft/triton-shared](https://github.com/microsoft/triton-shared), which is a Shared Middle-Layer for Triton Compilation.

## QuickStart

1. env setup

```
apt update

apt install gcc g++ gdb libsleef-dev libnuma-dev libomp5 libgomp1 python3-dev

pip install PyYAML sympy torch opencv-python pybind11 --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple
```

2. prebuild whl

```
pip install triton --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple
```

3. mm demo

```
# python/examples/test_smt_mm.py
# export SPINE_TRITON_DUMP_PATH=./ir_dumps # for ir dump
python3 python/examples/test_smt_mm.py
```

## Build

Run from the repository root on an x86-64 Ubuntu 24.04 host.

### Build LLVM from source (optional)

Skip this section when using a prebuilt LLVM SDK. Otherwise, prepare steps 1–4 below first.

```bash
git clone --branch llvm23-spacemit https://github.com/spacemit-os/llvm-project.git
git -C llvm-project checkout "$(cat LLVM_VERSION)"

export RISCV_ROOT_PATH="$PWD/toolchain"
cmake -G Ninja -S llvm-project/llvm -B build-llvm-riscv64 \
   -DLLVM_ENABLE_PROJECTS="mlir;lld" \
   -DLLVM_TARGETS_TO_BUILD="X86;RISCV;NVPTX;AMDGPU" \
   -DLLVM_ENABLE_ASSERTIONS=ON \
   -DCMAKE_BUILD_TYPE=Release \
   -DLLVM_ENABLE_RTTI=ON \
   -DLLVM_BUILD_UTILS=ON \
   -DLLVM_ENABLE_LIBEDIT=OFF \
   -DLLVM_INSTALL_UTILS=ON \
   -DLLVM_INCLUDE_TESTS=OFF \
   -DLLVM_BUILD_TESTS=OFF \
   -DLLVM_ENABLE_LLD=OFF \
   -DLLVM_NATIVE_TOOL_DIR="$PWD/llvm-$(cat LLVM_VERSION)-20261215-release-x86/bin" \
   -DLLVM_HOST_TRIPLE=riscv64-unknown-linux-gnu \
   -DLLVM_DEFAULT_TARGET_TRIPLE=riscv64-unknown-linux-gnu \
   -DCMAKE_INSTALL_PREFIX="$PWD/build-llvm-riscv64/installed" \
   -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/linux_riscv64.toolchain.cmake"

cmake --build build-llvm-riscv64 --target install --parallel 40
LLVM_CROSS="$PWD/build-llvm-riscv64/installed"
```

1. build dependencies

```bash
sudo apt-get update
sudo apt-get install -y build-essential wget cmake ninja-build python3.12-dev python3.12-venv qemu-user-static binfmt-support
python3.12 -m venv .venv-build
source .venv-build/bin/activate
python -m pip install setuptools wheel cmake ninja pybind11
```

2. download LLVM

Download and extract the LLVM SDK and MLIR Python bindings matching
`LLVM_VERSION`, your architecture and Python version from
[spine-mlir GitHub Releases](https://github.com/spacemit-com/spine-mlir/releases).

3. download spine-mlir, runtime and target Python

```bash
PYTHON_VERSION=312
for arch in x86_64 riscv64; do
    wget "https://github.com/spacemit-com/spine-mlir/releases/download/0.8.1/spine-mlir.${arch}.0.8.1.tar.gz"
    tar -xzf "spine-mlir.${arch}.0.8.1.tar.gz"
done
wget https://github.com/spacemit-com/spine-runtime/releases/download/0.7.6/spine-runtime.riscv64.0.7.6.tar.gz
tar -xzf spine-runtime.riscv64.0.7.6.tar.gz
wget "https://github.com/spacemit-com/spine-mlir/releases/download/pyenv/py-riscv64-${PYTHON_VERSION}.tar.gz"
tar -xzf "py-riscv64-${PYTHON_VERSION}.tar.gz"

SPINE_MLIR_X86="$PWD/spine-mlir.x86_64.0.8.1"
SPINE_MLIR_RISCV64="$PWD/spine-mlir.riscv64.0.8.1"
SPINE_RUNTIME="$PWD/spine-runtime.riscv64.0.7.6"
PY_RISCV_ROOT="$PWD/py-riscv64-${PYTHON_VERSION}"
```

4. cross toolchain

```bash
wget https://github.com/spacemit-com/toolchain/releases/download/v1.1.2/spacemit-toolchain-linux-glibc-x86_64-v1.1.2.tar.xz
mkdir -p toolchain
tar -xf spacemit-toolchain-linux-glibc-x86_64-v1.1.2.tar.xz -C toolchain --strip-components=1
export RISCV_ROOT_PATH="$PWD/toolchain"
bash .github/scripts/build_rv_zlib.sh
```

5. build triton

```bash
LLVM_PACKAGE="llvm-$(cat LLVM_VERSION)-20261215-release"
LLVM_X86="$PWD/${LLVM_PACKAGE}-x86"
LLVM_CROSS="${LLVM_CROSS:-$PWD/${LLVM_PACKAGE}-cross}"
MLIR_BINDINGS_X86="$PWD/${LLVM_PACKAGE}-x86-python312"
MLIR_BINDINGS_RISCV64="$PWD/${LLVM_PACKAGE}-riscv64-python${PYTHON_VERSION}"

git submodule update --init triton
bash scripts/build_x86_rpc.sh "$LLVM_X86" "$SPINE_MLIR_X86" "$SPINE_RUNTIME" "$MLIR_BINDINGS_X86"

python3.${PYTHON_VERSION#3} -m venv ".venv-${PYTHON_VERSION}"
source ".venv-${PYTHON_VERSION}/bin/activate"
python -m pip install setuptools wheel cmake ninja pybind11
bash scripts/build_whl.sh "$LLVM_CROSS" riscv64 "$SPINE_MLIR_RISCV64" \
    "$SPINE_RUNTIME" "$MLIR_BINDINGS_RISCV64" "$PY_RISCV_ROOT"
```


## Code Style

Use the same pre-commit checks as CI before sending a PR.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip pre-commit

# check only staged files
pre-commit run

# check all tracked files covered by the hooks
pre-commit run --all-files
```

## Contributing and Agent Workflows

Read [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, MR titles, coding
conventions, verification and commit requirements. [AGENTS.md](AGENTS.md) is the
shared project-rule entrypoint; [CLAUDE.md](CLAUDE.md) imports it.

The [Agent Harness](.agents/README.md) indexes implementation/review roles,
workflow prompts, build/performance/cleanup skills and shared run/delegation
contracts. Read the selected file directly when runtime discovery is unavailable.
Reusable configuration is versioned; local plans, logs and recovery archives in
`.agents/workspace/` and `.agents/history/` remain ignored.

Before building in an existing checkout, read the
[build verification skill](.agents/skills/build-verify/SKILL.md): full build
scripts can reset/clean the Triton submodule, and legacy lit configuration needs
inspection before claiming test coverage. Preserve existing work and use the
actual scripts/configuration for current dependency inputs.

## License

spine-triton is licensed under the [MIT license](/LICENSE).
