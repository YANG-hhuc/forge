# Forge 项目深度学习指南

> 本文档回答三个核心问题：**要不要深度了解？**、**还缺什么？**、**怎么自测？**

---

## 一、是否需要深度了解每个模块？

### 简短回答：不需要全部，但核心 4 个文件必须吃透。

面试官问的不是"你项目有多少行代码"，而是"你能说清楚它怎么运转的"。以下分三级：

### ⭐⭐⭐ 必须吃透（面试必问）

| 文件 | 行数 | 为什么必须吃透 |
|------|------|---------------|
| `forge/core/agent.py` | ~259 行 | **最核心文件**。ReAct 循环的完整实现——observe→think→act 怎么转的、工具调用怎么分发的、错误怎么恢复的、什么时候停止的。面试 90% 技术问题从这里出 |
| `forge/tools/base.py` | ~140 行 | **工具系统的心脏**。BaseTool 抽象类 + ToolRegistry 注册表——这是 MCP 兼容的，面试官会问"你的工具定义和 MCP 有什么关系"、"工具怎么注册和调用的" |
| `forge/core/memory.py` | ~407 行 | **三层记忆架构**。Working / Short-term / Long-term 怎么分工、LongTermMemory 的搜索和淘汰策略、build_context() 怎么把记忆注入 system prompt——这是"Agent 怎么记住东西"的答案 |
| `forge/core/storage.py` | ~503 行 | **SQLite 持久化**。4 张表的 schema 设计、WAL 模式为什么、连接管理怎么做的——这是"Agent 的数据怎么存、怎么查"的答案 |

### ⭐⭐ 建议理解（面试加分）

| 文件 | 行数 | 面试可能怎么问 |
|------|------|---------------|
| `forge/core/orchestrator.py` | ~169 行 | "多 Agent 怎么协同的？Plan→Code→Review 的流程是什么？" |
| `forge/core/context.py` | ~254 行 | "上下文工程怎么做的？repo map 怎么构建的？文件选择策略是什么？" |
| `forge/skills/registry.py` | ~209 行 | "技能系统怎么设计的？声明式工具怎么执行的？" |
| `forge/cli.py` | ~498 行 | "CLI 怎么把所有模块串起来的？" |

### ⭐ 了解即可

| 文件 | 说明 |
|------|------|
| `forge/core/types.py` | 数据类型定义，看一眼知道有哪些字段就行 |
| `forge/agents/planner.py, coder.py, reviewer.py` | Agent 子类，核心逻辑在基类，子类只是配置 system_prompt 和 available_tools |
| `forge/tools/file_ops.py, terminal.py, search.py` | 具体工具实现，面试不深问 |
| `forge/skills/definition.py, loader.py` | 技能系统的辅助模块，理解 YAML 加载流程即可 |
| `forge/config.py` | 配置管理，读一下就懂 |

---

## 二、各核心模块实现细节讲解

### 2.1 Agent 基类与 ReAct 循环 (`forge/core/agent.py`)

#### 核心数据流

```
用户输入 task
      │
      ▼
┌─────────────────────────┐
│  _build_system_message  │ ← 拼装 system prompt（角色 + 项目上下文 + 记忆 + 指令）
└──────────┬──────────────┘
           │
           ▼
┌──────────────────────────────────────┐
│         ReAct 循环 (最多 max_steps 轮) │
│                                      │
│  1. THINK: 调用 LLM (_call_llm)       │
│     ├─ 有 tool_calls → ACT            │
│     │   ├─ _execute_tools()           │
│     │   ├─ 结果加入 messages           │
│     │   └─ → 回到 THINK               │
│     └─ 无 tool_calls → FINISHED       │
│                                      │
└──────────────────────────────────────┘
           │
           ▼
┌─────────────────────┐
│  _persist_run()      │ ← 保存对话+trace 到 SQLite
│  save_session_insights│ ← 保存经验到长期记忆
└─────────────────────┘
```

#### 关键实现细节

**1. System Prompt 的构建** (`_build_system_message`)

```python
parts = [
    self.system_prompt,                    # 1. Agent 角色（子类覆盖）
    context_manager.build_system_context(), # 2. 项目上下文（repo map + 相关文件）
    memory_manager.build_context(),         # 3. 记忆（长期 + 工作记忆）
    "Think step by step..."                 # 4. 通用指令
]
```

面试时说清楚：**往模型塞什么、以什么顺序塞、塞多少——这就是上下文工程**。

**2. 工具调用的解析** (`_parse_response`)

```python
# LLM 返回的 tool_calls 格式：
# {"function": {"name": "read_file", "arguments": '{"path": "foo.py"}'}}
# 我们解析成内部的 ToolCall 数据类
```

注意这行：`json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments`
——因为 OpenAI API 的 arguments 是 JSON 字符串，需要反序列化。

**3. 工具执行的耗时追踪** (`_execute_tools`)

每次工具调用都记录了 `duration_ms`，并且：
- 成功/失败判断：`not output.startswith("Error:")` 
- 同时写入 SQLite 的 `tool_calls` 表
- 这个数据后面用 `forge stats` 可以看

**4. 自动持久化** (`_persist_run`)

Agent 跑完后自动做两件事：
1. 把整个对话 + trace 写入 SQLite
2. 把经验教训写入长期记忆（成功的不写，失败的会写一条 ERROR_LESSON）

---

### 2.2 工具系统 (`forge/tools/base.py`)

#### MCP 兼容性

```python
@dataclass
class ToolDefinition:
    """MCP-compatible tool definition."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema

    def to_api_format(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,  # 这就是 JSON Schema
            },
        }
```

**和 MCP 的关系**：MCP 协议里的 tool 定义也是 `name + description + inputSchema (JSON Schema)`。我们的 `ToolDefinition` 直接对齐了这个格式。区别是 MCP 通过 stdio/SSE 通信，我们是本地函数调用——但 schema 是兼容的。

#### ToolRegistry 的设计

```python
class ToolRegistry:
    _tools: dict[str, BaseTool]  # name → tool instance

    def register(tool)           # 注册
    def execute(name, kwargs)    # 执行（带错误处理）
    def get_api_format()         # 转成 OpenAI tools 格式
```

**面试回答模板**：
> "ToolRegistry 是一个中心化的工具注册表，每个工具实现 BaseTool 抽象类（name/description/parameters_schema/execute），注册后 Agent 通过名字调用。工具定义用 JSON Schema，和 MCP 协议兼容。"

---

### 2.3 三层记忆系统 (`forge/core/memory.py`)

#### 架构

```
┌──────────────────────────────────────────────────┐
│                 WorkingMemory                      │
│   生命周期：单次任务运行                             │
│   内容：当前任务描述、活跃文件、最近操作               │
│   存储：内存 dict（不持久化）                         │
│   淘汰策略：LRU（超过 max_entries 删除最久未访问的）  │
├──────────────────────────────────────────────────┤
│              LongTermMemory                        │
│   生命周期：跨会话持久                              │
│   内容：项目约定、用户偏好、经验教训                   │
│   存储：SQLite（memories 表）+ 内存缓存              │
│   搜索：关键词匹配 + confidence×access_count 排序   │
│   特殊能力：从 FORGE.md 文件批量导入                 │
└──────────────────────────────────────────────────┘
         ↑ 统一门面
    MemoryManager
         ↓
    build_context(task) → 拼装成 system prompt 的一个 section
```

#### 记忆类型（5 种）

| 类型 | 含义 | 示例 |
|------|------|------|
| `FACT` | 项目事实 | "This project uses Poetry for dependency management" |
| `PREFERENCE` | 用户偏好 | "User prefers type hints on all function signatures" |
| `PATTERN` | 代码模式 | "In this codebase, services are in src/services/" |
| `CONVENTION` | 项目约定 | "Commit messages follow Conventional Commits" |
| `ERROR_LESSON` | 错误教训 | "Don't use os.path, use pathlib here" |

#### `build_context()` 的注入逻辑

```python
def build_context(self, task: str = "") -> str:
    # 1. 长期记忆：总是包含 CONVENTION 和 PREFERENCE
    #    + 根据任务描述搜索相关的 FACT 和 PATTERN
    # 2. 工作记忆：当前任务上下文
    # → 拼成一个 Markdown block，注入 system prompt
```

面试关键点：**为什么 CONVENTION 和 PREFERENCE 总是注入？因为它们是"项目级约束"，不管任务是什么都必须遵守。**

#### FORGE.md 批量导入

格式和 CLAUDE.md 完全兼容：
```markdown
# Conventions
- linting: Use Ruff
- typing: Full type hints required

# Preferences  
- test_runner: pytest
- commit_style: Conventional Commits
```

`load_from_project_file()` 会解析这个文件，按 `#` 标题识别类型，按 `- key: value` 解析条目。

---

### 2.4 SQLite 持久化 (`forge/core/storage.py`)

#### 4 张表

```sql
conversations  -- 完整对话历史（id, task, agent, model, success, tokens, steps, messages_json）
traces         -- 执行追踪（conversation_id, step, state, thought, action, observation）
tool_calls     -- 工具调用日志（conversation_id, tool_name, arguments, output, duration_ms）
memories       -- 长期记忆（key, content, scope, memory_type, confidence, access_count）
```

#### WAL 模式

```python
conn.execute("PRAGMA journal_mode=WAL")
```

**为什么用 WAL？** SQLite 默认用 DELETE 模式——写操作会锁住整个数据库。WAL（Write-Ahead Logging）模式下，读和写可以并发进行，不会互相阻塞。这对于 Agent 系统很重要——Agent 在运行时可能一边读历史、一边写新数据。

#### 连接管理

```python
@contextmanager
def _connect(self):
    conn = sqlite3.connect(...)
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()    # 成功就提交
    except:
        conn.rollback()  # 失败就回滚
    finally:
        conn.close()
```

**面试时说**："我用 context manager 管理数据库连接，确保异常时回滚，正常时提交。配合 WAL 模式支持并发读写。"

---

### 2.5 多 Agent 编排 (`forge/core/orchestrator.py`)

#### Plan → Execute → Review 流水线

```
用户输入 task
      │
      ▼
   PlannerAgent.plan(task)
      │ 返回 Plan(steps=[...])
      ▼
   for step in plan.steps:
      │
      ├── CoderAgent.run(step)
      │       │
      │       ▼
      ├── ReviewerAgent.review(task, step, result)
      │       │
      │       ├── approved → 标记 DONE
      │       └── not approved → CoderAgent.run(带反馈重试)
      │
      ▼
   汇总结果，返回 OrchestratorResult
```

**面试回答**：
> "Planner 是只读的——它只用搜索工具了解项目，然后输出步骤列表。Coder 是全量的——它可以读写文件、跑命令。Reviewer 也是只读的——它审查 Coder 的输出，不直接改代码。这个权限分离是关键设计。"

---

### 2.6 上下文工程 (`forge/core/context.py`)

#### Repo Map 构建

扫描整个项目目录，为每个文件记录：
- `path`：相对路径
- `size`：文件大小
- `lines`：行数
- `language`：语言（根据扩展名推断）
- `summary`：第一行内容（≤80 字符）

跳过的目录：`.git`, `__pycache__`, `node_modules`, `.venv` 等
跳过的扩展：`.pyc`, `.so`, `.dll`, `.png` 等

#### 文件选择策略

给每个文件打分，按分数排序选择：
- 任务关键词在文件路径中出现 → +3.0 分
- 入口文件（main.py, cli.py 等）→ +2.0 分
- 重要配置文件（README, pyproject.toml 等）→ +1.5 分
- 大文件（>500 行）→ -0.5 分（惩罚）
- 代码文件（Python/TS/JS）→ +0.3 分
- 任务关键词在文件内容前 20 行出现 → +1.0 分

**面试回答**：
> "上下文工程的核心问题是：上下文窗口有限，往里面塞什么？我用了启发式打分：路径关键词匹配、入口文件加权、大文件惩罚。最终在 token 预算内选择最相关的文件。"

---

### 2.7 技能系统 (`forge/skills/`)

#### 技能包结构

```
.forge/skills/my-skill/
├── skill.yaml       # 元数据 + 声明式工具定义
├── prompt.md        # 注入到 system prompt 的模板
└── tools.py         # 可选：编程式工具（Python BaseTool 子类）
```

#### skill.yaml 示例

```yaml
name: git-workflow
version: "1.0"
description: Git workflow automation
author: forge
tags: [git, vcs]

tools:
  - name: git_commit
    description: Create a git commit
    type: declarative        # 声明式：直接跑命令
    command: "git commit -m '{message}'"
    parameters:
      type: object
      properties:
        message:
          type: string
          description: Commit message
      required: [message]
```

#### 声明式工具 vs 编程式工具

| | 声明式（YAML） | 编程式（Python） |
|---|---|---|
| 定义位置 | `skill.yaml` 的 `command` 字段 | `tools.py` 里的 BaseTool 子类 |
| 执行方式 | 模板替换 + subprocess | 直接调 Python 函数 |
| 适用场景 | 简单的 CLI 命令封装 | 需要复杂逻辑的工具 |
| 示例 | `git commit -m '{message}'` | 一个带 AST 解析的代码重构工具 |

---

## 三、项目还缺什么？

### 🔴 必须补的（面试高频问点，没做 = 被动）

| # | 缺什么 | 为什么必须补 | 难度 | 建议实现 |
|---|--------|-------------|------|---------|
| 1 | **GitHub 仓库** | 没有仓库 = 简历上只能写描述不能放链接，面试官看不到代码 | ⭐ | 初始化 git + 推到 GitHub |
| 2 | **`.gitignore`** | 没有的话会把 `__pycache__`、`.env`、`storage.db` 全推上去 | ⭐ | 写一份标准 Python .gitignore |
| 3 | **FORGE.md 示例** | 记忆系统写了但没有示例文件来演示"项目知识导入" | ⭐ | 在项目根目录创建 FORGE.md |
| 4 | **流式输出** | 面试官用 Cursor/Claude Code 都有打字机效果，你的没有，体验差 | ⭐⭐ | 在 agent.py 的 `_call_llm` 加 `stream=True` |

### 🟡 建议补的（加分项）

| # | 缺什么 | 为什么值得补 | 难度 | 建议实现 |
|---|--------|-------------|------|---------|
| 5 | **MCP Server 模式** | 现在 Forge 只能"用工具"，不能"被调用"。如果支持 MCP Server，别的 Agent 可以调 Forge 的工具 | ⭐⭐⭐ | 用 `mcp` Python 包暴露 ToolRegistry |
| 6 | **SWE-Bench 评测** | 有一个基准分数，简历上可以写"在 SWE-Bench Verified 上达到 X%" | ⭐⭐⭐ | 跑 SWE-Bench Lite 子集 |
| 7 | **异步执行** | 现在全是同步的，实际 Agent 系统都需要异步（并发工具调用） | ⭐⭐ | `async def run()` + `await` |
| 8 | **更多内置技能** | 只有 2 个示例，加到 4-5 个更显完整 | ⭐ | 加 `refactor`, `test-gen` 技能 |
| 9 | **Docker 支持** | 终端工具的沙箱安全，目前只是工作目录限制 | ⭐⭐ | `RunCommandTool` 用 Docker 容器执行 |

### 🟢 锦上添花（有余力再做）

| # | 缺什么 | 说明 |
|---|--------|------|
| 10 | Web UI | 用 Gradio/Streamlit 搭个简单的对话界面 |
| 11 | 多模型路由 | 根据任务复杂度自动选择模型（简单用 GPT-4o-mini，复杂用 GPT-4o） |
| 12 | 插件市场 | 类似 MCP Registry 的技能分享平台 |

---

## 四、怎么自测？

### 4.1 运行现有测试

```bash
# 激活虚拟环境
C:\Users\fzyyang\.workbuddy\binaries\python\envs\forge-env\Scripts\activate

# 进入项目目录
cd D:\workbuddy_users\automation-2026-06-15-21-50-59

# 运行全部测试
pytest tests/ -v

# 运行单个测试模块
pytest tests/test_forge.py::TestMemoryManager -v
```

### 4.2 不需要 API Key 的测试（重点！）

以下命令不需要任何 API Key，直接能跑：

```bash
# 1. 扫描项目结构
forge scan

# 2. 查看统计信息（需要先有 storage.db）
forge stats

# 3. 记忆管理
forge memory add "style" "Use Ruff for linting" -t convention
forge memory add "test" "Use pytest" -t preference
forge memory list
forge memory search "linting"
forge memory forget "style"

# 4. 技能管理
forge skill list
forge skill info git-workflow
```

### 4.3 需要 API Key 的测试

```bash
# 设置环境变量
set OPENAI_API_KEY=sk-your-key-here

# 1. 交互式编程
forge chat

# 2. 单任务执行
forge run "List all Python files in the project and count their lines"

# 3. 多智能体编排
forge run --multi "Add a hello() function to a new file app.py"

# 4. 仅规划不执行
forge plan "Refactor the tool registry to support async tools"
```

### 4.4 编写自己的测试

在 `tests/` 目录下新增文件，仿照 `test_forge.py` 的风格：

```python
# tests/test_my_feature.py
import pytest
from pathlib import Path
from forge.core.memory import MemoryManager, MemoryType

def test_my_memory_workflow():
    """测试：记忆的完整生命周期"""
    mm = MemoryManager()  # 不传 storage = 内存模式

    # 1. 存入记忆
    mm.long_term.remember("style", "Use Ruff", MemoryType.CONVENTION)

    # 2. 检索记忆
    entry = mm.long_term.recall("style")
    assert entry is not None
    assert entry.content == "Use Ruff"

    # 3. 构建上下文
    context = mm.build_context("Fix the linting errors")
    assert "Ruff" in context
```

运行：
```bash
pytest tests/test_my_feature.py -v
```

### 4.5 端到端测试思路

手动测试 Agent 的完整流程：

1. **准备**：设置 API Key，进入一个真实项目目录
2. **简单任务**：`forge run "List all TODO comments in the codebase"`
3. **文件操作任务**：`forge run "Create a file called hello.py with a main function"`
4. **多 Agent 任务**：`forge run --multi "Add unit tests for the MemoryManager class"`
5. **验证**：`forge stats` 查看统计、`forge memory list` 查看是否积累了经验

---

## 五、面试时怎么展示这个项目

### 5.1 一句话介绍

> "Forge 是我独立开发的多智能体编程助手框架，从零实现了 ReAct 循环引擎、三层记忆系统、SQLite 持久化和动态技能扩展，49 个单元测试全部通过。"

### 5.2 面试高频问题及参考答案

**Q1: 你的 ReAct 循环和 LangChain 的有什么区别？**

> LangChain 的 AgentExecutor 是通用框架，工具调用用回调链处理。我的 ReAct 循环是自研的：
> 1. 工具调用直接在循环体内同步执行，不需要回调链
> 2. 错误恢复是模型感知的——把错误信息加入上下文，让模型决定怎么重试
> 3. 每步都记录 TraceEntry（thought/action/observation），可以完整回放
> 4. 自带 token 预算和步数上限，防止无限循环

**Q2: 你的记忆系统和 Claude Code 的 CLAUDE.md 有什么关系？**

> 设计理念完全一致——都是"项目级知识注入 Agent 上下文"。区别在于：
> 1. Claude Code 的 CLAUDE.md 是单层文件，我的系统分三层（Working/Short-term/Long-term）
> 2. Claude Code 的记忆只从文件读，我的系统还能自动从失败任务中学到 ERROR_LESSON
> 3. 我的 `load_from_project_file()` 方法可以解析 FORGE.md 格式（和 CLAUDE.md 兼容），同时支持 CLI 手动增删查

**Q3: 为什么用 SQLite 而不是 Redis/MongoDB？**

> 1. 零配置——SQLite 是单文件，不需要起服务
> 2. Agent 是单用户本地工具，不需要分布式存储
> 3. WAL 模式下并发读写性能足够
> 4. 如果未来需要迁移，Storage 类是抽象层，换个后端只需要改实现

**Q4: 你的上下文工程策略有什么局限？**

> 1. 文件选择是关键词匹配 + 启发式打分，不是语义搜索。未来可以用 embedding 做向量检索
> 2. repo map 是静态快照，文件修改后需要手动 refresh
> 3. Token 预算是固定值，没有根据任务复杂度动态调整

**Q5: 多 Agent 编排的瓶颈在哪？**

> 1. 每个 Agent 是独立的 OpenAI 调用，Planner→Coder→Reviewer 三次 API 调用串行，延迟高
> 2. Agent 之间只能通过文本传递信息，不能共享内存指针
> 3. Reviewer 的审查是 LLM 生成的，可能漏掉实际错误

### 5.3 简历上的写法（更新版）

参见 `RESUME_GUIDE.md`，核心更新：加上 GitHub 链接和测试数据。

---

## 六、推荐学习路线（4 周计划）

### 第 1 周：吃透核心代码

- Day 1-2：精读 `agent.py`，画 ReAct 循环的流程图
- Day 3-4：精读 `tools/base.py` + `memory.py`，理解工具注册和记忆注入
- Day 5-7：精读 `storage.py` + `context.py`，自己写 3-5 个新测试

### 第 2 周：补充 GitHub 仓库 + 必须补的功能

- Day 1-2：初始化 Git 仓库，推到 GitHub，写好 README
- Day 3-4：实现流式输出（`stream=True`）
- Day 5-7：创建 FORGE.md 示例 + 完善测试覆盖率

### 第 3 周：实现一个加分功能

- 选一个：MCP Server 支持 / SWE-Bench 评测 / 异步执行
- 实现过程写笔记，后面可以作为博客文章或面试谈资

### 第 4 周：面试准备

- 背诵核心模块的数据流和设计决策
- 准备 3 个"我遇到了什么问题、怎么解决的"故事
- 模拟面试：对镜子讲一遍项目，控制在 3 分钟内

---

## 七、项目文件速查表

```
D:\workbuddy_users\automation-2026-06-15-21-50-59\
│
├── pyproject.toml              项目配置
├── README.md                   项目说明
├── RESUME_GUIDE.md             简历写法 + 面试指南
├── DEEP_DIVE_GUIDE.md          ← 本文件
│
├── forge/
│   ├── __init__.py
│   ├── cli.py                  CLI 入口（8 个命令）
│   ├── config.py               配置管理
│   │
│   ├── core/
│   │   ├── types.py            核心数据类型
│   │   ├── agent.py            ⭐ ReAct 循环引擎
│   │   ├── context.py          上下文管理器
│   │   ├── memory.py           ⭐ 三层记忆系统
│   │   ├── orchestrator.py     多 Agent 编排器
│   │   └── storage.py          ⭐ SQLite 持久化
│   │
│   ├── tools/
│   │   ├── base.py             ⭐ MCP 兼容工具基类 + 注册表
│   │   ├── file_ops.py         文件读写工具
│   │   ├── terminal.py         终端命令工具
│   │   └── search.py           代码搜索工具
│   │
│   ├── agents/
│   │   ├── planner.py          规划 Agent（只读）
│   │   ├── coder.py            编码 Agent（全量）
│   │   └── reviewer.py         审查 Agent（只读）
│   │
│   └── skills/
│       ├── definition.py        技能定义
│       ├── loader.py           技能加载器
│       ├── registry.py         技能注册表
│       └── builtin/
│           ├── git-workflow/    Git 工作流技能
│           └── code-review/     代码审查技能
│
├── examples/
│   └── demo.py                 示例脚本
│
└── tests/
    └── test_forge.py           49 个单元测试
```

---

*文档版本：v1.0 | 更新时间：2026-06-16 | 代码行数：~4249 行 Python*
