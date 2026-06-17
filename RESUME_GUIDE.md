# 简历项目写法参考

## 项目名称
Forge — 轻量级多智能体编程助手框架

## 简历描述（中文版）

**Forge — 多智能体编程助手框架** | Python, OpenAI API, ReAct, SQLite
- 从零设计并实现基于 ReAct 循环的智能体引擎，支持 Observe-Think-Act 完整推理闭环，含工具调用、错误恢复、执行追踪
- 设计三层记忆系统（工作记忆/短期记忆/长期记忆），Agent 可跨会话记忆项目约定和用户偏好，支持从 FORGE.md 批量导入知识
- 实现 SQLite 持久化存储层，对话记录、执行追踪、工具调用日志、长期记忆全部落盘，支持查询回放和统计
- 设计动态技能扩展系统，支持 YAML 声明式和 Python 编程式两种工具定义方式，实现技能自动发现和热加载
- 实现 Planner → Coder → Reviewer 三阶段多智能体编排架构，模拟真实开发团队分工
- 实现上下文工程模块（ContextManager），含自动 Repo Map 生成、关键词匹配文件选择、Token 预算分配
- 设计 MCP 兼容的工具定义体系，支持文件读写、终端执行、代码搜索等工具，含沙箱安全机制
- 编写 49 个单元测试，全部通过；项目代码约 3500 行，架构清晰，文档完善

## 简历描述（英文版）

**Forge — Multi-Agent Coding Assistant Framework** | Python, OpenAI API, ReAct, SQLite
- Designed and implemented a ReAct loop-based agent engine from scratch, supporting the full Observe-Think-Act reasoning loop with tool dispatch, error recovery, and execution tracing
- Built a three-layer memory system (working/short-term/long-term) enabling agents to persist project conventions and user preferences across sessions, with FORGE.md bulk import support
- Implemented SQLite-backed persistence layer for conversations, execution traces, tool call logs, and long-term memories — enabling query, replay, and analytics
- Designed a dynamic skill extension system supporting both YAML-declarative and Python-programmatic tool definitions, with automatic skill discovery and hot-loading
- Built a Planner → Coder → Reviewer multi-agent orchestration pipeline mirroring real development team workflows
- Implemented Context Engineering module with automatic Repo Map generation, keyword-based file selection, and token budget management
- Designed an MCP-compatible tool definition system with sandbox safety mechanisms
- Wrote 49 unit tests, all passing; ~3500 LOC with clean architecture and comprehensive documentation

## 技术关键词（ATS 优化）
ReAct Loop, Multi-Agent Orchestration, Context Engineering, Tool Use / Function Calling, MCP (Model Context Protocol), Memory System, Persistent Storage, Skill/Plugin Architecture, LLM Application, Agent Architecture

## 面试高频问题准备

### Q: 你的 ReAct 循环和 LangChain 的 Agent 有什么区别？
A: LangChain 的 Agent 是通用框架，对所有模型一视同仁。我的实现可以针对特定模型优化——比如调整上下文填充策略、控制工具调用格式、定制错误恢复逻辑。这和 ZCode 3.0 放弃第三方 Agent 转向自研内核是同一个思路：自研内核能把特定模型的能力用到极致。

### Q: 三层记忆系统怎么设计的？为什么不是一层？
A: 三层对应三种生命周期：(1) 工作记忆——当前任务的临时上下文（当前文件、最近动作），每次运行后丢弃；(2) 短期记忆——本次会话的对话历史，会话内复用但会话结束持久化到 DB；(3) 长期记忆——跨会话的项目知识（约定、偏好、教训），直接存 SQLite。这种设计避免了把所有信息都塞进上下文——工作记忆轻量注入 system prompt，长期记忆按任务相关性检索。

### Q: SQLite 持久化的表结构怎么设计的？
A: 四张核心表：(1) conversations — 完整对话历史 + 元数据（任务、模型、成功与否、token 用量）；(2) traces — 逐步执行记录，关联 conversation_id；(3) tool_calls — 每次工具调用的输入输出 + 耗时；(4) memories — 长期记忆 KV 存储，支持类型/置信度/访问计数索引。用 WAL 模式保证并发安全。这种设计让 `forge stats` 可以直接统计全局数据，调试时可以回放任意一次运行。

### Q: 技能系统和 MCP 的关系是什么？
A: MCP 是 Anthropic 推的 Agent-工具通信协议，Forge 的工具定义格式兼容 MCP 的 JSON Schema。技能系统是在此之上的扩展机制——一个 Skill 包含工具 + Prompt 模板 + 配置，比 MCP 单纯的"工具定义"多了"行为指导"。类似 Claude Code 的 custom instructions + MCP tool servers 的组合。

### Q: 上下文工程具体做了什么？
A: 三个层次：(1) 自动构建 Repo Map 作为项目"目录"，让模型知道有哪些文件；(2) 根据任务关键词匹配最相关的文件，优先放入上下文；(3) Token 预算硬约束，防止上下文溢出。这比简单地把所有代码塞给模型高效得多。

### Q: 多 Agent 编排的难点是什么？
A: 主要三个：(1) 角色分工——Planner 只读不写，Coder 全量工具，Reviewer 只读验证，避免权限混乱；(2) 上下文传递——上一步的输出怎么有效地传给下一步，而不是把整个对话历史丢过去；(3) 错误传播——Reviewer 发现问题后怎么反馈给 Coder 重试，而不是从头开始。

### Q: 如果让你继续迭代，下一步做什么？
A: (1) 接入真正的 MCP Server 传输协议，让 Forge 能直接连接外部 MCP 工具服务器；(2) 实现流式输出，让用户看到 Agent 的思考过程；(3) 语义搜索替代关键词搜索——用 embedding 做记忆和文件检索；(4) 接入 SWE-Bench 评测，量化 Agent 的代码能力。
