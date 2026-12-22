# PiLab Coding Agent

> **课程作业声明 / Coursework Notice**  
> 本仓库基于课程 **AI 305 · 智能体系统及编程** 的累积型课程大作业（Assignment 1–3，Labs 1–10）构建，并在 `v0.2.0` 中升级为整合了 **Lab 11（可观测轨迹与归因）**、**Lab 12（静态安全扫描与沙箱策略）**、`ripgrep`、`tree-sitter` / AST 符号索引与 `git worktree` 隔离的 Agent Harness。  
> - **核心实现**：`src/pilab/`（工具系统、上下文压缩、记忆与技能、会话恢复、规划审批工作流、仓库 Harness、MCP 客户端、子智能体编排、轨迹归因、符号索引、工作树隔离与安全策略）。  
> - **课程提供组件**：`wheels/pilab_support-0.2.0-py3-none-any.whl`（CLI/TUI/Batch 运行框架与 LLM 适配接口）及 `examples/` 中的示例任务与检查脚本均来自课程材料。  
> - **学术诚信提示**：本项目仅用于个人学习存档与工程交流，请勿直接复制用于课程提交。若计划设为 Public 仓库，请先确认课程政策是否允许公开相关课程材料。

---

## 项目简介

PiLab 是一个使用 Python 构建的命令行 **Coding Agent Harness**，按四个阶段演进，完整覆盖了现代编程智能体的核心工程能力：

1. **Assignment 1（基础智能体与评测）**
   - 工具调用协议、Pydantic 参数校验、`is_error` 错误闭环反馈。
   - 交互式 TUI、单提示词（`-p`）与 JSONL 批处理（`batch`）运行模式。
   - 基于轨迹的自动化评估脚本（`src/pilab/evaluation.py`）。

2. **Assignment 2（上下文、记忆、会话与规划审批）**
   - **上下文预算与压缩（Context Compaction）**：统计 System、规则、技能、消息与工具定义的 Token，超过 `--compact-at` 时调用模型生成摘要并保留最近完整交互，超硬预算安全终止；支持 `/compact` 与 `/clear`。
   - **项目记忆与技能（Memory & Skills）**：启动时自动加载工作区 `AGENTS.md`；自动发现 `.agents/skills/*/SKILL.md`，通过 `--skill NAME` 按需注入完整技能说明。
   - **会话持久化与恢复（Session Recovery）**：通过 `--session PATH` 以 JSONL 记录会话头、完整消息与压缩 Checkpoint，恢复时严格校验 `tool_call` / `tool_result` 配对。
   - **只读规划与显式审批工作流**：
     - `/plan PATH`：只读模式探测项目并生成计划至 `.pilab/plan.md`。
     - `/execute`：未传 `--approve` 时立即拒绝（0 次模型调用、0 次工具调用）。
     - `/execute --approve`：授权执行已审阅计划并保存执行报告。
     - `/revise PATH`：结合变更需求、旧计划与历史报告生成新的只读计划。

3. **Assignment 3（仓库工具、MCP 客户端与子智能体协作）**
   - **仓库工具与 Harness（Lab 8）**：`find_files`、`search_code`、`read`、`edit`、`write`、`bash`；路径越界防护、精确单次编辑校验、`.py` 修改前 `ast.parse` 语法校验、敏感 API Key 屏蔽与超时进程树清理；自动生成 `.pilab/delivery_report.json` 与 `.pilab/changes.diff`。
   - **MCP 客户端（Lab 9）**：全局 `--mcp-url URL` 连接 Streamable HTTP MCP 服务端，兼容 Direct 与 Code Mode，支持工具、Resources 与 Prompts，端点不可用时自动降级。
   - **子智能体编排（Lab 10）**：提供 `spawn_subagent`、`get_subagent_result`、`steer_subagent`、`cancel_subagent`、`resume`、`send_message` 与子端 `ask_parent`；独立历史、轮次与时间上限、基于父端模式的权限边界。

4. **Harness v0.2.0 工程升级（Labs 11–12 + 工业级基础设施）**
   - **`ripgrep` 极速搜索**：`search_code` 自动优先调用 `rg`（排除无关目录并返回 `"engine": "ripgrep"`），未安装时无缝回退纯 Python 实现。
   - **符号级代码导航（`tree-sitter` / AST）**：新增只读工具 `outline(path)` 与 `find_symbol(name, kind, exact)`；安装可选依赖 `.[ast]` 时使用 `tree-sitter` 解析 Python，未安装时自动回退标准库 `ast`，其他语言（JS/TS/Go/Rust/C/C++）使用正则提取。
   - **`git worktree` 隔离**：`--worktree` 或 `spawn_subagent(..., isolate=True)` 可在 `.pilab/worktrees/<id>` 创建独立分支工作树，支持 `diff` 与退出自动清理；非 Git 目录自动降级运行。
   - **结构化轨迹与归因（Lab 11）**：`--trace PATH` 记录兼容 Lab 11 格式的 JSONL 事件。通过 `pilab trace <file.jsonl> --html viewer.html` 输出首停归因（`execution` / `decomposition` / `verification`）并生成离线交互式 HTML 轨迹可视化页面（热力图、轨迹符号流与泳道时间线）。
   - **静态安全扫描与沙箱策略（Lab 12）**：新增只读工具 `security_scan(path)` 与 `pilab scan [target]` 命令（检测硬编码密钥、`shell=True`、`eval`/`exec`、`pickle.load`、`yaml.load` 及 C 语言重复 `goto fail;` 模式）。`--sandbox {workspace-write,strict,read-only}` 在 `bash` 执行前进行命令风险拦截。

---

## 系统架构

```mermaid
flowchart TD
    CLI["CLI / TUI / Batch / Trace / Scan"] --> Agent["Agent (src/pilab/core/agent.py)"]
    Agent --> Context["Context Budgeting & Compaction<br/>(context.py)"]
    Agent --> Memory["Project Memory & Skills<br/>(memory.py)"]
    Agent --> Session["Session Persistence<br/>(session.py)"]
    Agent --> Trace["Lab 11 Trace & Attribution<br/>(tracing.py / tools/trace-viewer)"]
    Agent --> Tools["Repo Tools & Dispatcher<br/>(tools.py · ripgrep / harness.py)"]
    Tools --> Symbols["Symbol Indexing<br/>(symbols.py · tree-sitter / AST)"]
    Tools --> Safety["Lab 12 Scan & Sandbox<br/>(safety.py)"]
    Agent --> MCP["MCP Client Manager<br/>(mcp_client.py · FastMCP)"]
    Agent --> Sub["Subagent Manager<br/>(subagents.py)"]
    Sub --> WT["Git Worktree Isolation<br/>(worktree.py)"]
    Sub --> Child["Background Subagents<br/>(isolated history / ask_parent)"]
    Child --> Tools
    Child --> MCP
```

---

## 目录结构

```text
.
├── pyproject.toml            # 项目元数据、依赖、可选 .[ast] 与 ruff 配置
├── uv.lock                   # uv 跨平台锁文件
├── requirements.txt          # 导出的 pip 依赖清单（含环境标记）
├── wheels/
│   └── pilab_support-0.2.0-py3-none-any.whl  # 课程提供的支持库
├── src/pilab/
│   ├── __init__.py
│   ├── app.py                # AppConfig 与 Agent 工厂
│   ├── cli.py                # CLI 参数解析与子命令（batch / trace / scan）
│   ├── evaluation.py         # A1 轨迹评估脚本
│   └── core/
│       ├── agent.py          # 核心 Agent 循环、Slash 命令与权限调度
│       ├── context.py        # Token 统计、分组与模型摘要压缩
│       ├── harness.py        # 工作区快照、Diff 与交付记录
│       ├── mcp_client.py     # Streamable HTTP MCP 客户端管理
│       ├── memory.py         # AGENTS.md 与 .agents/skills 加载
│       ├── safety.py         # Lab 12 静态安全扫描与沙箱策略
│       ├── session.py        # JSONL 会话持久化与配对校验
│       ├── subagents.py      # 后台子智能体编排与父子通信
│       ├── symbols.py        # tree-sitter / AST / 正则符号索引
│       ├── tools.py          # 仓库级工具定义、ripgrep 搜索与执行
│       ├── tracing.py        # Lab 11 JSONL 轨迹记录与首停归因
│       └── worktree.py       # git worktree 隔离与非 git 降级
├── tests/
│   └── test_harness_v2.py    # Harness v0.2.0 确定性测试套件
├── tools/
│   └── trace-viewer/
│       └── index.html        # 离线 HTML 轨迹可视化查看器
└── examples/
    ├── budget/               # Assignment 1 示例工作区
    ├── check_budget.py       # Assignment 1 检查脚本
    ├── tasks.jsonl           # Assignment 1 批处理示例
    └── assignment2/          # Assignment 2/3 示例工作区、任务与检查脚本
```

---

## 环境要求与安装

- **Python**: `>= 3.11`
- **Shell**: Linux / macOS 下使用 `/bin/bash`；Windows 下推荐使用 **Git Bash** 或 **WSL Ubuntu**。

### 方式一：使用 `uv`（推荐）

```bash
# 基础安装
uv sync --reinstall-package pilab-support

# 启用 tree-sitter Python 解析（可选）
uv sync --extra ast --reinstall-package pilab-support

uv run pilab --help
```

### 方式二：使用 `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps wheels/*.whl
pilab --help
```

---

## 配置环境变量

```bash
export PILAB_MODEL="qwen3.8-flash"
export PILAB_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
export PILAB_API_KEY="<your-api-key>"

# 在 Windows Git Bash 中使用 /plan、/execute、/revise 时建议关闭路径自动转换：
export MSYS_NO_PATHCONV=1
```

---

## 快速上手

### 1. 代码编辑与 Harness（Assignment 3 · Lab 8）

```bash
run_dir=$(mktemp -d)
cp -R examples/assignment2/workspace "$run_dir/workspace"

uv run pilab --cwd "$run_dir/workspace" --session "$run_dir/session.jsonl" \
  --trace "$run_dir/trace.jsonl" \
  -p "Add --count to print only the number of tasks. Keep the usual listing. Change only todo_cli.py. Run it with and without --count."
```

### 2. 只读规划、显式审批与修订（Assignment 2 · Lab 7）

```bash
uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/plan examples/assignment2/task.md"

uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/execute"

uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/execute --approve"

uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/revise examples/assignment2/change.md"
```

### 3. 连接 MCP 服务（Assignment 3 · Lab 9）

```bash
uv run pilab --mcp-url "http://127.0.0.1:8000/mcp" --session "$run_dir/mcp.jsonl" \
  -p "Use the railway service to find the remaining seats on G1003."

uv run pilab --mcp-url "http://127.0.0.1:8000/mcp" \
  batch --input INPUT.jsonl --output "$run_dir/batch.jsonl"
```

### 4. 子智能体协作与 Worktree 隔离（Lab 10 + v0.2.0）

```bash
uv run pilab --cwd "$run_dir/workspace" --worktree --trace "$run_dir/trace.jsonl" \
  -p "Give task_store.py and tasks.json to separate readers with the read tool. Report the loader function name and the title of task 1."
```

### 5. 轨迹分析与静态安全扫描（v0.2.0）

```bash
# 运行 Lab 11 首停归因并导出离线 HTML 轨迹查看器
uv run pilab trace "$run_dir/trace.jsonl" --html "$run_dir/trace-report.html"

# 静态安全扫描工作区或单文件
uv run pilab scan .
```

### 6. 常用启动参数

| 参数 | 说明 |
| :--- | :--- |
| `-p, --print PROMPT` | 单提示词非交互模式运行 |
| `--cwd PATH` | 工具操作的工作区目录 |
| `--session PATH` | JSONL 会话持久化与恢复文件路径 |
| `--skill NAME` | 按需加载 `.agents/skills/NAME/SKILL.md`（可重复指定） |
| `--context-limit N` | 上下文总窗口上限（默认 `32000`） |
| `--output-reserve N` | 模型输出预留上限（默认 `4000`） |
| `--compact-at N` | 触发历史摘要压缩的阈值（默认 `20000`） |
| `--mcp-url URL` | Streamable HTTP MCP 服务端地址 |
| `--trace PATH` | 输出兼容 Lab 11 的 JSONL 轨迹事件文件 |
| `--sandbox MODE` | Shell 沙箱策略：`workspace-write`（默认）、`strict`、`read-only` |
| `--worktree` | 在 Git 仓库中为子智能体启用 `git worktree` 隔离 |

---

## 测试与代码检查

```bash
uv run pytest -v
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```

---

## 致谢与许可

- 本项目遵循仓库根目录下的 [LICENSE](LICENSE)（MIT License）。
- 仅包含项目源码、依赖锁文件、测试套件、离线查看器与示例工作区；`.venv/`、`.pilab/`、`output/`、`dist/` 与 API Key 等运行期文件已通过 `.gitignore` 排除。
