# 贡献指南

本指南适用于开发者和 Agent。项目通用规则以 [AGENTS.md](AGENTS.md) 为准，
角色、工作流与技能入口见 [Agent Harness](.agents/README.md)。

## 工作范围与分支

一个分支和一个 MR 对应一个明确任务，保留用户已有改动，不混入无关重构或依赖更新。
先读接口、调用方、注册和构建规则，定义成功标准。跨语言接口、IR、Runtime ABI 或
Pipeline 顺序变化应先明确兼容性和不变量，再实现依赖它们的改动。

新开发分支使用 `agent/<type>/<topic>` 或 `<user_name>/<type>/<topic>`。
Agent 完成的工作使用 `agent/`；个人名字用完整小写拼音。`topic` 使用小写英文、数字和
单个连字符，可带 Issue 编号。`type` 为 `feat`、`fix`、`refactor`、`perf`、`test`、
`docs`、`build`、`ci`、`chore`、`revert`。

不直接向 `main` 提交开发改动，不改写或强推共享历史。已有分支无需追溯改名。
用户明确要求当前分支或不提交时遵从；要求留在 `main` 时，改动保留为未提交状态交付。
Agent 默认在有意义的迭代验证完成后提交，具体遵循 AGENTS.md 的 Rule 10。

## MR 标题与内容

标题为 `[MODULE] English summary`，一个模块标签后加一个空格，英文动词开头，建议不超过
72 字符，末尾不加句号。未完成工作使用 Draft 状态；范围变化时更新标题与描述。

| MODULE | 主要范围 |
| --- | --- |
| `LANGUAGE` | SMT、TLE、CPU、smt_rvisa 的 Python API 与语义 |
| `DIALECT` | 方言、类型、属性、verifier 与接口 |
| `LOWERING` | Analysis、Conversion、Transform 和 Triton 到 Linalg 转换 |
| `BACKEND` | Python 编译阶段、选项、工具和绑定集成 |
| `RUNTIME` | Launcher、Runtime ABI、RPC 和运行时集成 |
| `TOOLS` | spine-triton-opt 及开发工具 |
| `ARCH` | 跨语言、跨工具 IR/ABI 和模块边界 |
| `BUILD` | 工具链、构建、依赖、wheel 与打包 |
| `CI` | 流水线与自动检查 |
| `TEST` | 专门的测试与测试设施 |
| `DOCS` | 文档、贡献指南和 Agent 规范 |

例如 `agent/fix/descriptor-view-shape` 对应
`[LOWERING] Preserve descriptor view shapes during conversion`。
分支 type 表示变更类型，MR 标签表示主要模块；不使用姓名或 Agent 标识作为标题内容。
这些命名是团队约定，当前检查器不会自动校验分支或 MR 标题。

MR 正文说明问题和最终行为、影响范围与兼容性、实际验证命令及结果、未验证范围。
设备相关结论注明实际目标、部署产物和运行方式；本地忽略目录不能作为唯一审阅证据。
合并前应通过适用 CI 并由维护者审阅。

## 代码与依赖边界

- C/C++ 遵循现有 LLVM/MLIR 风格和 `.clang-format`；Python 遵循 `pyproject.toml`
  中的 Ruff/YAPF 设置。格式版本和排除范围以 `.pre-commit-config.yaml` 为准。
- C++ 公开声明在 `include/triton-shared/`，实现位于 `lib/`；Python 语言 API 在
  `language/`，编译和执行后端在 `backend/`，绑定在 `triton_shared.cc`。
- 新 Pass 类沿用 `Pass` 后缀，同步 TableGen、注册、CMake 依赖与调用方。
  优化使用可解释的语义/布局/资源条件，不为单个模型添加无依据的特殊分支。
- descriptor/view 改动检查 shape、layout、offset、stride、aliasing、memory space 和
  lifetime；内存空间依据 `include/triton-shared/Utils/MemorySpaceUtils.h` 及下游契约。
- 普通 lowering、LLVM-direct、mixed、native 和 RPC 路径按实际受影响范围验证。
  Runtime 与 MLIR bindings 来源、主机与目标架构不能混用。
- `triton/` 与 `third_party/` 是独立子模块。修改子模块或 `patch/` 时说明基线、补丁
  应用和集成结果，不在无关任务更新 gitlink 或修复用户已有修改。
- 接口、选项、依赖和包布局变化在同一改动更新文档。可复用文件不嵌入开发机路径、
  设备地址或凭据；通过环境变量、参数和运行时发现配置。

## 构建与验证

本仓库由 Triton 通过 `TRITON_PLUGIN_DIRS` 加载，根目录不是独立 CMake 项目。
先检查 `LLVM_VERSION`、Triton 构建缓存、下游 spine-mlir、spine-runtime 和 MLIR bindings
的实际身份与兼容性。不要将别的仓库的构建目标复制到这里。

完整构建脚本有清理副作用：`scripts/build.sh`、`build_native.sh`、`build_whl.sh`、
`build_x86_rpc.sh` 会重置和清理 Triton 子模块，部分脚本还替换构建目录和 vendored 文件。
运行前读脚本并检查子模块状态，有现存工作时使用隔离环境。具体流程见
[build-verify](.agents/skills/build-verify/SKILL.md)。

| 改动 | 所需证据 |
| --- | --- |
| 文档、Agent 配置 | 本地链接、规则一致性、harness 检查、检查器回归及适用 hooks |
| 方言、分析、局部转换 | 构建受影响工具，运行相应 `test/Conversion/`、`test/Dialect/` 或 `test/Transform/` 用例 |
| 语言 API 或绑定 | 核对 Python 到 C++/IR 路径，执行相关 Python 用例和必要的 IR 回归 |
| 跨阶段 IR/ABI、执行路径 | 扩大到受影响的生产/参考、native/RPC 或 mixed 路径，执行相关数值验证 |
| 构建、打包 | 受影响的主机/交叉构建、包内工具/库/header/bindings、安装和导入验证 |
| 性能 | 相同输入和环境下的正确性与重复测量，区分编译、kernel、传输、端到端时间 |

已有父构建树通过检查后，可设置 `TRITON_BUILD_DIR` 为真实目录并构建工具：

```bash
cmake --build "$TRITON_BUILD_DIR" --target spine-triton-opt --parallel
```

lit 目标是 `check-spine-triton-lit-tests`。当前配置仍引用旧 `TRITON_SHARED_*` 变量和
`triton-shared-opt`，而实际工具叫 `spine-triton-opt`；先检查生成的 site 配置与 RUN 行，
配置问题应报告 BLOCKED，不将 target 存在或零用例当作通过。配置修复属于单独的明确改动。
测试应表达关键 IR/数值契约和触发问题的条件，不能只验证“不崩溃”。

Python 用例依赖实际安装的 backend/runtime，有些脚本仅在 `__main__` 中运行，不能一律
用 pytest 代替。`python/tests/conftest.py` 会在 cwd 写 `result.json`，应在任务目录运行并
传入测试的绝对路径。记录导入路径，避免使用旧安装包而误报新源码通过。
交叉编译成功、QEMU、RPC、真实设备执行、数值正确和性能分别报告。

## hooks 与交付

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pre-commit
.venv/bin/python -m pre_commit install
```

每次提交只暂存预期文件，运行 `pre-commit run`。hook 修改文件后检查、重新暂存并重跑，
所有适用检查成功后才提交，使用简洁英文消息。需要不提交交付时用
`pre-commit run --files <changed-file> ...`，不为检查而操作用户暂存区。
hook 源可能需要网络访问；不可用时明确报告阻塞，不跳过检查并称为通过。
`default_stages` 不等于已安装 pre-push hook，若需要还须显式安装该类型。

Agent 的可复用配置纳入版本管理；计划、日志、补丁等任务材料放入忽略的
`.agents/workspace/`，恢复归档放入 `.agents/history/`，均不暂存或提交。
永久文档放正常文档目录。交付前检查最终 diff、验证范围、临时产物和用户改动保留情况。

配置变更运行：

```bash
python3 scripts/ci/check_agent_harness.py
python3 -m unittest discover -s scripts/ci/tests -p 'test_agent_harness.py'
```

检查器需要 Python 3.9+ 和 Git，只验证配置结构、导航、元数据和本地记录边界。
检查器回归通过不代表编译器测试、硬件验证或 Agent 的全部行为已获验证。
