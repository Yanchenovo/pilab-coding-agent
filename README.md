# PiLab Coding Agent

> **课程作业声明 / Coursework Notice**  
> 本仓库是课程 **AI 305 · 智能体系统及编程** 的累积型课程大作业（Assignment 1–3，涵盖 Labs 1–10）。  
> - **核心实现**：`src/pilab/`（工具系统、上下文压缩、记忆与技能、会话恢复、规划审批工作流、仓库 Harness、MCP 客户端与子智能体编排）。  
> - **课程提供组件**：`wheels/pilab_support-0.2.0-py3-none-any.whl`（CLI/TUI/Batch 运行框架与 LLM 适配接口）及 `examples/` 中的示例任务与检查脚本均来自课程材料。  
> - **学术诚信提示**：本项目仅用于个人学习存档与工程交流，请勿直接复制用于课程提交。若计划设为 Public 仓库，请先确认课程政策是否允许公开相关课程材料。

---

## 项目简介

PiLab 是一个使用 Python 构建的轻量级命令行 **Coding Agent**，按三个阶段演进，完整覆盖了现代编程智能体的核心工程能力：

1. **Assignment 1（基础智能体与评测）**
   - 工具调用协议、Pydantic 参数校验、`is_error` 错误闭环反馈。
   - 交互式 TUI、单提示词（`-p`）与 JSONL 批处理（`batch`）运行模式。
   - 基于轨迹的自动化评估脚本（`src/pilab/evaluation.py`）。

2. **Assignment 2（上下文、记忆、会话与规划审批）**
   - **上下文预算与压缩（Context Compaction）**：统计 System、规则、技能、消息与工具定义的 Token，超过 `--compact-at` 时调用模型生成摘要并保留最近完整交互，超硬预算（`context_limit - output_reserve - safety_margin`）安全终止；支持 `/compact` 与 `/clear`。
   - **项目记忆与技能（Memory & Skills）**：启动时自动加载工作区 `AGENTS.md`；自动发现 `.agents/skills/*/SKILL.md`，通过 `--skill NAME` 按需注入完整技能说明。
   - **会话持久化与恢复（Session Recovery）**：通过 `--session PATH` 以 JSONL 记录会话头（格式版本与 `cwd` 校验）、完整消息与压缩 Checkpoint，恢复时严格校验 `tool_call` / `tool_result` 配对。
   - **只读规划与显式审批工作流**：
     - `/plan PATH`：只读模式探测项目并生成计划至 `.pilab/plan.md`。
     - `/execute`：未传 `--approve` 时立即拒绝（0 次模型调用、0 次工具调用）。
     - `/execute --approve`：授权执行已审阅计划并保存执行报告。
     - `/revise PATH`：结合变更需求、旧计划与历史报告生成新的只读计划。

3. **Assignment 3（仓库工具、MCP 客户端与子智能体协作）**
   - **仓库工具与 Harness（Lab 8）**：
     - `find_files(pattern)`、`search_code(query)`、`read(path, offset=1, limit=60)`、`edit(path, old_text, new_text)`、`write(path, content)`、`bash(command)`。
     - 拒绝绝对路径与越界路径；`edit` 仅允许精确单次匹配并返回 `match_count`；`.py` 文件修改前执行 `ast.parse` 语法校验，失败不落盘；`bash` 屏蔽敏感 API Key 环境变量、10 秒超时清理进程树并返回 `timed_out` / `truncated`。
     - 自动记录变更文件清单、统一 diff 与检查记录到 `.pilab/delivery_report.json` 与 `.pilab/changes.diff`。
   - **MCP 客户端（Lab 9）**：
     - 全局选项 `--mcp-url URL` 连接 Streamable HTTP MCP 服务端（支持交互、`-p` 与 `batch` 模式）。
     - 后台事件循环持久维持 `fastmcp.Client` 连接：发现工具（同名自动重命名防冲突）、`jsonschema` 参数校验、透传 `is_error`，支持读取 Resources（`mcp_read_resource`）与 Prompts（`mcp_get_prompt`），兼容 Direct 与 Code Mode；端点不可用时输出可读提示并保持本地工具可用。
   - **子智能体编排（Lab 10）**：
     - 提供 `spawn_subagent`、`get_subagent_result`、`steer_subagent`、`cancel_subagent`、`resume`、`send_message` 与子端 `ask_parent`。
     - 独立上下文、默认 6 轮次上限与 90 秒截止时间、会话隔离身份校验、基于父端当前模式的工具权限边界；`Agent.close()` 统一关闭活跃子任务与 MCP 连接。

---

## 系统架构

```mermaid
flowchart TD
    CLI["CLI / TUI / Batch Runner (pilab-support)"] --> Agent["Agent (src/pilab/core/agent.py)"]
    Agent --> Context["Context Budgeting & Compaction<br/>(context.py)"]
    Agent --> Memory["Project Memory & Skills<br/>(memory.py)"]
    Agent --> Session["Session Persistence & Recovery<br/>(session.py)"]
    Agent --> Tools["Repo Tools & Dispatcher<br/>(tools.py / harness.py)"]
    Agent --> MCP["MCP Client Manager<br/>(mcp_client.py · FastMCP)"]
    Agent --> Sub["Subagent Manager<br/>(subagents.py)"]
    Sub --> Child["Background Subagents<br/>(isolated history / ask_parent)"]
    Child --> Tools
    Child --> MCP
```

---

## 目录结构

```text
.
├── pyproject.toml            # 项目元数据、依赖与 ruff 配置
├── uv.lock                   # uv 跨平台锁文件
├── requirements.txt          # 导出的 pip 依赖清单（含环境标记）
├── wheels/
│   └── pilab_support-0.2.0-py3-none-any.whl  # 课程提供的支持库
├── src/pilab/
│   ├── __init__.py
│   ├── app.py                # AppConfig 与 Agent 工厂
│   ├── cli.py                # CLI 参数解析与入口
│   ├── evaluation.py         # A1 轨迹评估脚本
│   └── core/
│       ├── agent.py          # 核心 Agent 循环、Slash 命令与权限调度
│       ├── context.py        # Token 统计、分组与模型摘要压缩
│       ├── harness.py        # 工作区快照、Diff 与交付记录
│       ├── mcp_client.py     # Streamable HTTP MCP 客户端管理
│       ├── memory.py         # AGENTS.md 与 .agents/skills 加载
│       ├── session.py        # JSONL 会话持久化与配对校验
│       ├── subagents.py      # 后台子智能体编排与父子通信
│       └── tools.py          # 仓库级工具定义、校验与执行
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
uv sync --reinstall-package pilab-support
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
  -p "Add --count to print only the number of tasks. Keep the usual listing. Change only todo_cli.py. Run it with and without --count."
```

### 2. 只读规划、显式审批与修订（Assignment 2 · Lab 7）

```bash
uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/plan examples/assignment2/task.md"

# 未带 --approve 会直接拒绝执行
uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/execute"

# 显式授权执行
uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/execute --approve"

# 需求变更后重新规划
uv run pilab --cwd "$run_dir/workspace" --skill todo-check --session "$run_dir/a2.jsonl" \
  -p "/revise examples/assignment2/change.md"
```

### 3. 连接 MCP 服务（Assignment 3 · Lab 9）

```bash
# 单提示词模式
uv run pilab --mcp-url "http://127.0.0.1:8000/mcp" --session "$run_dir/mcp.jsonl" \
  -p "Use the railway service to find the remaining seats on G1003."

# Batch 模式（注意 --mcp-url 放在 batch 之前）
uv run pilab --mcp-url "http://127.0.0.1:8000/mcp" \
  batch --input INPUT.jsonl --output "$run_dir/batch.jsonl"
```

### 4. 子智能体协作（Assignment 3 · Lab 10）

```bash
uv run pilab --cwd "$run_dir/workspace" --session "$run_dir/parent.jsonl" \
  -p "Give task_store.py and tasks.json to separate readers with the read tool. Report the loader function name and the title of task 1."
```

### 5. 常用启动参数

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

---

## 代码检查

```bash
uv run ruff check src/
uv run ruff format --check src/
```

---

## 致谢与许可

- 本项目遵循仓库根目录下的 [LICENSE](LICENSE)（MIT License）。
- 仅包含项目源码、依赖锁文件与示例工作区；`.venv/`、`.pilab/`、`output/`、`dist/` 与 API Key 等运行期文件已通过 `.gitignore` 排除。
