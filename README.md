# Forge — A Lightweight Multi-Agent Coding Assistant Framework

> 自研 ReAct 循环引擎 · 三层记忆系统 · SQLite 持久化 · 技能扩展 · 多智能体协同 · 流式输出 · 上下文工程

Forge 是一个轻量级的 AI 编程助手框架，核心卖点：

- **自研 ReAct 循环引擎** — 不是套 LangChain，从零实现 Observe → Think → Act 循环，含工具调用、错误恢复、执行追踪
- **流式输出** — `run_stream()` 实时推送文本增量、工具调用、执行进度，CLI 打字机效果
- **三层记忆系统** — 工作记忆（当前任务）、短期记忆（会话历史）、长期记忆（跨会话知识库，类似 CLAUDE.md）
- **SQLite 持久化** — 对话记录、执行追踪、工具调用日志、长期记忆全部持久化，可查询可回放
- **技能系统** — 动态加载技能包（YAML 定义 + Python 工具），支持声明式和编程式两种工具扩展
- **多 Agent 协同** — Planner → Coder → Reviewer 三阶段流水线，模拟真实开发团队分工
- **上下文工程** — 自动构建 Repo Map、关键词匹配选择相关文件、Token 预算分配
- **MCP 兼容** — 工具定义遵循 Model Context Protocol 规范，可直接对接 MCP 生态

## 架构概览

```
┌─────────────────────────────────────────────────────────┐
│                     Agent Kernel                         │
├─────────────────────────────────────────────────────────┤
│  记忆层         │ 工作记忆 │ 短期记忆 │ 长期记忆(SQLite) │
├─────────────────────────────────────────────────────────┤
│  技能层         │ 动态技能加载 │ 声明式/编程式工具扩展     │
├─────────────────────────────────────────────────────────┤
│  LLM 适配层    │ 模型调用 · 长上下文 · 多提供商支持       │
├─────────────────────────────────────────────────────────┤
│  任务编排层     │ Plan → Execute → Review → Fix          │
├─────────────────────────────────────────────────────────┤
│  工具层        │ 上下文管理 │ 文件读写 │ 终端执行 │ 搜索   │
├─────────────────────────────────────────────────────────┤
│  存储层        │ 对话 │ 追踪 │ 工具日志 │ 记忆 (SQLite)   │
├─────────────────────────────────────────────────────────┤
│  多智能体层    │ Planner │ Coder │ Reviewer               │
└─────────────────────────────────────────────────────────┘
```

## 快速开始

### 安装

```bash
git clone https://github.com/yourname/forge.git
cd forge
pip install -e ".[dev]"
```

### 配置

```bash
# 设置 API Key（支持 OpenAI / DeepSeek / 智谱 / Moonshot）
export OPENAI_API_KEY="sk-..."

# 或使用其他提供商
export FORGE_PROVIDER="deepseek"
export DEEPSEEK_API_KEY="sk-..."
```

### 使用

```bash
# 交互式编程会话（默认流式输出，打字机效果）
forge chat

# 关闭流式输出
forge chat --no-stream

# 执行单个任务
forge run "Add a hello() function to forge/__init__.py"

# 多智能体编排（Planner → Coder → Reviewer）
forge run --multi "Refactor the tool registry to support async tools"

# 仅生成执行计划
forge plan "Add unit tests for the context manager"

# 扫描项目结构
forge scan

# 查看使用统计
forge stats

# 记忆管理
forge memory list
forge memory add "style" "Use Ruff for linting" --type convention
forge memory search "linting"
forge memory forget "style"

# 技能管理
forge skill list
forge skill info git-workflow
```

### Python API

```python
from openai import OpenAI
from forge.config import ForgeConfig
from forge.core.agent import Agent
from forge.core.orchestrator import Orchestrator
from forge.core.context import ContextManager
from forge.core.memory import MemoryManager, MemoryType
from forge.core.storage import Storage
from forge.skills import SkillRegistry
from forge.tools.base import ToolRegistry
from forge.tools.file_ops import ReadFileTool, WriteFileTool, ListFilesTool
from forge.tools.search import SearchCodeTool
from forge.tools.terminal import RunCommandTool

# 初始化
config = ForgeConfig.from_env()
client = OpenAI(**config.to_openai_client_kwargs())
storage = Storage()  # SQLite 持久化

registry = ToolRegistry()
registry.register(ReadFileTool(workspace=config.workspace))
registry.register(WriteFileTool(workspace=config.workspace))
registry.register(ListFilesTool(workspace=config.workspace))
registry.register(SearchCodeTool(workspace=config.workspace))
registry.register(RunCommandTool(workspace=config.workspace))

ctx_mgr = ContextManager(workspace=config.workspace)
memory_mgr = MemoryManager(storage=storage)

# 加载技能
skill_reg = SkillRegistry()
skill_reg.discover_and_load(workspace=config.workspace, tool_registry=registry)

# 保存项目知识到长期记忆
memory_mgr.long_term.remember(
    "style", "Use Ruff for linting", MemoryType.CONVENTION, source="user"
)
memory_mgr.long_term.remember(
    "test", "Use pytest with fixtures", MemoryType.CONVENTION, source="user"
)

# 单 Agent 模式（带记忆和持久化）
agent = Agent(name="Forge", client=client, model="gpt-4o",
              tool_registry=registry, context_manager=ctx_mgr,
              memory_manager=memory_mgr, storage=storage)

# 非流式执行（等待完整结果）
result = agent.run("Add error handling to the search tool")

# 流式执行（实时推送事件）
from forge.core.types import StreamEventType
for event in agent.run_stream("Add error handling to the search tool"):
    if event.type == StreamEventType.TEXT_DELTA:
        print(event.data["text"], end="", flush=True)
    elif event.type == StreamEventType.TOOL_CALL_START:
        print(f"\n🔧 Calling {event.data['name']}...")
    elif event.type == StreamEventType.TOOL_RESULT:
        print(f"  ✅ {event.data['name']}: {'OK' if event.data['success'] else 'FAIL'}")
    elif event.type == StreamEventType.DONE:
        print(f"\n✅ Done in {event.data['total_steps']} steps")

# 多 Agent 模式
orchestrator = Orchestrator(client=client, tool_registry=registry,
                            context_manager=ctx_mgr, memory_manager=memory_mgr,
                            storage=storage, model="gpt-4o")
result = orchestrator.run("Refactor the tool registry to support async tools")
print(result.final_output)

# 查询历史
recent = storage.list_conversations(limit=5)
stats = storage.get_stats()
```

## 项目结构

```
forge/
├── core/
│   ├── types.py          # 核心数据类型 + 流式事件（StreamEvent）
│   ├── agent.py          # Agent 基类 + ReAct 循环 + 流式执行
│   ├── orchestrator.py   # 多 Agent 编排器（Plan → Code → Review）
│   ├── context.py        # 上下文管理器（Repo Map + 文件选择 + Token 预算）
│   ├── memory.py         # 三层记忆系统（Working + Short-term + Long-term）
│   └── storage.py        # SQLite 持久化（对话、追踪、工具日志、记忆）
├── tools/
│   ├── base.py           # 工具基类 + 注册表（MCP 兼容定义）
│   ├── file_ops.py       # 文件读写工具
│   ├── terminal.py       # 终端执行工具（沙箱化）
│   └── search.py         # 代码搜索工具
├── agents/
│   ├── planner.py        # 规划 Agent（只读，拆解任务）
│   ├── coder.py          # 编码 Agent（全量工具，写代码）
│   └── reviewer.py       # 审查 Agent（只读，验证 + 反馈）
├── skills/
│   ├── definition.py     # 技能定义（元数据 + 工具 + Prompt 模板）
│   ├── loader.py         # 技能加载器（从目录扫描 skill.yaml）
│   ├── registry.py       # 技能注册表 + 声明式工具执行
│   └── builtin/          # 内置技能包
│       ├── git-workflow/ # Git 工作流自动化
│       └── code-review/  # 代码审查辅助
├── cli.py                # CLI 入口（chat / run / plan / scan / memory / skill / stats）
└── config.py             # 配置管理（API Key / Model / Provider / Storage）
```

## 核心设计决策

### 1. 为什么自研 ReAct 而不是用 LangChain？

LangChain 是通用框架，是"最差公约数"——它无法针对特定模型优化推理链路。
Forge 的 ReAct 引擎直接控制：
- 何时调用工具 vs 何时直接回答
- 工具失败后的错误恢复策略
- 上下文窗口中塞什么信息、以什么顺序

### 2. 三层记忆系统

```
┌──────────────────────────────────────────────┐
│  Working Memory   │ 当前任务上下文，每次运行重建 │
├──────────────────────────────────────────────┤
│  Short-term       │ 会话内对话历史，会话结束持久化 │
├──────────────────────────────────────────────┤
│  Long-term (DB)   │ 跨会话知识库，类似 CLAUDE.md  │
│                   │ 支持事实/偏好/模式/约定/教训   │
└──────────────────────────────────────────────┘
```

Agent 每次运行自动注入长期记忆（项目约定、用户偏好、历史教训），不再"从零开始"。
支持从 FORGE.md 文件批量导入项目知识，格式与 CLAUDE.md 兼容。

### 3. 上下文工程 (Context Engineering)

上下文工程 > Prompt Engineering。Forge 的 ContextManager：
1. 自动构建 Repo Map（项目结构索引）
2. 根据任务关键词匹配最相关文件
3. 入口文件/配置文件优先级加成
4. Token 预算硬约束，防止上下文溢出

### 4. 技能扩展系统

技能 = 自包含的能力包，动态加载，无需改核心代码：
- **声明式工具**：在 skill.yaml 中定义 command 模板，自动生成工具
- **编程式工具**：在 tools.py 中写 BaseTool 子类，自动发现注册
- **Prompt 注入**：技能可向 Agent 的系统提示词注入额外指令
- **搜索路径**：项目级（`.forge/skills/`）> 用户级（`~/.forge/skills/`）

### 5. SQLite 持久化

所有运行数据自动持久化：
- **conversations** — 完整对话历史，可回放
- **traces** — 逐步执行记录，可调试
- **tool_calls** — 工具调用日志 + 耗时统计
- **memories** — 长期记忆知识库
- **WAL 模式** — 支持并发读写

### 6. 多 Agent 编排模式

```
Task → Planner(拆解) → Coder(执行) → Reviewer(验证)
         ↓                  ↓               ↓
      Plan: [step1,    step1: code      approved: ✓
            step2,              + verify             ↓
            step3]        step2: code           step2: done
```

Planner 只读不写，Coder 全量工具，Reviewer 只读验证——角色分工明确。

### 7. 可观测性

每次 Agent 运行都有完整的 ExecutionTrace + SQLite 持久化：
- 每步的状态变化（THINKING → ACTING → OBSERVING）
- 工具调用记录（调了什么、返回了什么、耗时多少）
- Token 用量追踪
- 成功/失败标记
- `forge stats` 一键查看全局统计

## 技术栈

- Python 3.10+
- OpenAI Python SDK（兼容所有 OpenAI API 格式的提供商）
- SQLite（WAL 模式，零配置持久化）
- PyYAML（技能定义解析）
- Typer（CLI）
- Rich（终端美化）
- tiktoken（Token 计数）

## 测试

```bash
pytest tests/ -v   # 49 个测试覆盖全部核心模块
```

## License

MIT
