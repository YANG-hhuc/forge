"""Core type definitions for the Forge agent framework.

Design principle: Keep types as plain dataclasses / typed dicts — no business logic.
This makes serialization, testing, and reasoning about data flow straightforward.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Role & State enums
# ---------------------------------------------------------------------------

class Role(str, enum.Enum):
    """Message role, mirroring the chat completion API."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class AgentState(str, enum.Enum):
    """Finite-state machine for an agent's lifecycle."""

    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    ERROR = "error"


class StreamEventType(str, enum.Enum):
    """Types of events emitted during streaming execution."""

    STEP_START = "step_start"          # A new ReAct step begins
    TEXT_DELTA = "text_delta"          # Incremental text from the LLM
    TOOL_CALL_START = "tool_call_start"  # A tool call is being parsed
    TOOL_CALL_ARGS = "tool_call_args"    # Incremental tool call arguments
    TOOL_CALL_END = "tool_call_end"      # A tool call is fully parsed
    TOOL_RESULT = "tool_result"          # A tool has finished executing
    THINKING = "thinking"                # Agent is thinking (between steps)
    DONE = "done"                        # The entire run is complete
    ERROR = "error"                      # An error occurred


@dataclass
class StreamEvent:
    """A single event emitted during streaming execution.

    Consumers (CLI, API, tests) can iterate over these events to build
    real-time UIs — typewriter text, tool call spinners, progress bars, etc.
    """

    type: StreamEventType
    data: dict[str, Any] = field(default_factory=dict)
    """Optional payload:
    - TEXT_DELTA:   {"text": "..."}
    - TOOL_CALL_START: {"id": "...", "name": "..."}
    - TOOL_CALL_ARGS: {"id": "...", "args_delta": "..."}
    - TOOL_CALL_END: {"id": "...", "name": "...", "arguments": {...}}
    - TOOL_RESULT: {"name": "...", "output": "...", "success": True}
    - STEP_START:  {"step": N, "state": "thinking"}
    - THINKING:     {"step": N}
    - DONE:         {"success": True, "total_steps": N, "total_tokens": N}
    - ERROR:        {"message": "..."}
    """


class StepStatus(str, enum.Enum):
    """Status of a single planning step."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# Message & conversation types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Result returned by a tool execution."""

    call_id: str
    name: str
    output: str
    success: bool = True
    error: str | None = None


@dataclass
class Message:
    """A single message in the conversation history.

    Supports both plain text messages and tool-call / tool-result messages,
    matching the OpenAI chat completion message format.
    """

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None  # set when role == TOOL
    name: str | None = None  # tool name, set when role == TOOL

    def to_api_format(self) -> dict[str, Any]:
        """Convert to OpenAI-compatible dict for the chat completion API."""
        msg: dict[str, Any] = {"role": self.role.value}

        if self.content is not None:
            msg["content"] = self.content

        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": str(tc.arguments)
                        if isinstance(tc.arguments, str)
                        else __import__("json").dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in self.tool_calls
            ]

        if self.role == Role.TOOL:
            msg["tool_call_id"] = self.tool_call_id
            msg["content"] = self.content or ""

        return msg


# ---------------------------------------------------------------------------
# Planning types (used by the multi-agent orchestrator)
# ---------------------------------------------------------------------------

@dataclass
class Step:
    """A single step in an execution plan."""

    index: int
    description: str
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    agent: str | None = None  # which agent handled this step


@dataclass
class Plan:
    """An execution plan produced by the Planner agent."""

    goal: str
    steps: list[Step] = field(default_factory=list)
    rationale: str | None = None


# ---------------------------------------------------------------------------
# Agent execution trace (for observability / debugging)
# ---------------------------------------------------------------------------

@dataclass
class TraceEntry:
    """A single entry in the agent's execution trace."""

    step: int
    state: AgentState
    thought: str | None = None
    action: str | None = None
    observation: str | None = None
    token_usage: int = 0


@dataclass
class ExecutionTrace:
    """Full execution trace of an agent run."""

    agent_name: str
    entries: list[TraceEntry] = field(default_factory=list)
    total_tokens: int = 0
    total_steps: int = 0
    success: bool = False

    def add_entry(self, entry: TraceEntry) -> None:
        self.entries.append(entry)
        self.total_tokens += entry.token_usage
        self.total_steps = max(self.total_steps, entry.step)
