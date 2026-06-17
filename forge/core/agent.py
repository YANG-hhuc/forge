"""Agent base class with ReAct loop.

The ReAct (Reason + Act) loop is the core execution pattern:

    Observe → Think → Act → Observe → Think → Act → ... → Finish

This implementation adds:
- Tool call dispatch via the ToolRegistry
- Automatic error recovery (retry with error context)
- Execution tracing for observability
- Token budget enforcement
- Streaming execution with real-time event emission
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Generator
from typing import Any

from openai import OpenAI

from .context import ContextManager
from .memory import MemoryManager
from .storage import Storage
from .types import (
    AgentState, ExecutionTrace, Message, Role, StreamEvent, StreamEventType,
    ToolCall, ToolResult, TraceEntry,
)
from ..tools.base import ToolRegistry


class Agent:
    """Base agent with a full ReAct loop.

    Subclass this to create specialized agents (Planner, Coder, Reviewer).
    Override `system_prompt` and optionally `tools` to customize behavior.
    """

    def __init__(
        self,
        name: str,
        client: OpenAI,
        model: str = "gpt-4o",
        tool_registry: ToolRegistry | None = None,
        context_manager: ContextManager | None = None,
        memory_manager: MemoryManager | None = None,
        storage: Storage | None = None,
        max_steps: int = 15,
        max_tokens_per_step: int = 4096,
    ) -> None:
        self.name = name
        self.client = client
        self.model = model
        self.tool_registry = tool_registry or ToolRegistry()
        self.context_manager = context_manager
        self.memory_manager = memory_manager or MemoryManager(storage=storage)
        self.storage = storage
        self.max_steps = max_steps
        self.max_tokens_per_step = max_tokens_per_step

        self.state = AgentState.IDLE
        self.messages: list[Message] = []
        self.trace = ExecutionTrace(agent_name=name)
        self._conversation_id: str = ""

    @property
    def system_prompt(self) -> str:
        """Override this in subclasses to define agent personality and instructions."""
        return "You are a helpful AI coding assistant."

    @property
    def available_tools(self) -> list[str]:
        """Which tools this agent can use. Override to restrict tool access."""
        return list(self.tool_registry._tools.keys())

    def _build_system_message(self, task: str) -> str:
        """Build the full system prompt with context and memory."""
        parts = [self.system_prompt]

        if self.context_manager:
            parts.append("\n--- Project Context ---")
            parts.append(self.context_manager.build_system_context(task))

        # Inject memory context (long-term + working)
        memory_block = self.memory_manager.build_context(task)
        if memory_block:
            parts.append("\n--- Agent Memory ---")
            parts.append(memory_block)

        parts.append("\n--- Instructions ---")
        parts.append("Think step by step. When you need information, use tools. When you have the answer, respond directly.")
        parts.append("If a tool call fails, analyze the error and try a different approach.")
        parts.append("When you are done, end with a clear summary of what was accomplished.")

        return "\n\n".join(parts)

    def run(self, task: str) -> str:
        """Execute the ReAct loop for a given task.

        Returns the final response text.
        """
        self._conversation_id = str(uuid.uuid4())
        self.state = AgentState.THINKING

        # Set working memory for this task
        self.memory_manager.working.set("current_task", task)
        self.memory_manager.working.set("agent_name", self.name)

        self.messages = [
            Message(role=Role.SYSTEM, content=self._build_system_message(task)),
            Message(role=Role.USER, content=task),
        ]
        self.trace = ExecutionTrace(agent_name=self.name)

        for step in range(1, self.max_steps + 1):
            entry = TraceEntry(step=step, state=self.state)

            # --- THINK: Call the LLM ---
            self.state = AgentState.THINKING
            entry.state = AgentState.THINKING

            response = self._call_llm()
            assistant_msg = self._parse_response(response)
            self.messages.append(assistant_msg)
            entry.thought = (assistant_msg.content or "")[:200]
            entry.token_usage = getattr(response, "usage", None) and response.usage.total_tokens or 0

            # --- ACT: Handle tool calls if any ---
            if assistant_msg.tool_calls:
                self.state = AgentState.ACTING
                entry.state = AgentState.ACTING
                entry.action = f"Calling {len(assistant_msg.tool_calls)} tool(s): {[tc.name for tc in assistant_msg.tool_calls]}"

                # Execute all tool calls
                results = self._execute_tools(assistant_msg.tool_calls)

                # Add results to conversation
                for result in results:
                    self.messages.append(Message(
                        role=Role.TOOL,
                        content=result.output,
                        tool_call_id=result.call_id,
                        name=result.name,
                    ))
                    entry.observation = (result.output or "")[:200]

                self.state = AgentState.OBSERVING
            else:
                # No tool calls — the agent is done
                self.state = AgentState.FINISHED
                self.trace.success = True
                self.trace.add_entry(entry)

                # Persist to storage
                self._persist_run(task, assistant_msg.content or "")
                # Save session insights to long-term memory
                self.memory_manager.save_session_insights(task, assistant_msg.content or "", True)
                return assistant_msg.content or ""

            self.trace.add_entry(entry)

        # Reached max steps
        self.state = AgentState.FINISHED
        self.trace.success = False
        self._persist_run(task, f"[Agent reached maximum steps ({self.max_steps}) without completing the task]")
        self.memory_manager.save_session_insights(task, "", False)
        return f"[Agent reached maximum steps ({self.max_steps}) without completing the task]"

    def run_stream(self, task: str) -> Generator[StreamEvent, None, None]:
        """Execute the ReAct loop with streaming — yields StreamEvent objects.

        This is the streaming counterpart of run(). Instead of blocking until
        the agent finishes, it yields events in real-time so the caller can
        render progress (typewriter text, tool spinners, etc.).

        Usage::

            for event in agent.run_stream("Fix the bug"):
                if event.type == StreamEventType.TEXT_DELTA:
                    print(event.data["text"], end="", flush=True)
                elif event.type == StreamEventType.DONE:
                    print("\\nDone!")
        """
        self._conversation_id = str(uuid.uuid4())
        self.state = AgentState.THINKING

        # Set working memory for this task
        self.memory_manager.working.set("current_task", task)
        self.memory_manager.working.set("agent_name", self.name)

        self.messages = [
            Message(role=Role.SYSTEM, content=self._build_system_message(task)),
            Message(role=Role.USER, content=task),
        ]
        self.trace = ExecutionTrace(agent_name=self.name)

        final_text = ""

        for step in range(1, self.max_steps + 1):
            entry = TraceEntry(step=step, state=AgentState.THINKING)
            yield StreamEvent(StreamEventType.STEP_START, {"step": step, "state": "thinking"})

            # --- THINK: Call the LLM in streaming mode ---
            self.state = AgentState.THINKING

            # Accumulate the full response from the stream
            text_chunks: list[str] = []
            tool_call_accumulators: dict[str, dict[str, Any]] = {}
            # Each entry: {"id": ..., "name": ..., "arguments_str": "..."}

            api_messages = [msg.to_api_format() for msg in self.messages]
            tools_api = self.tool_registry.get_api_format() if self.tool_registry else None
            if tools_api and self.available_tools:
                tools_api = [t for t in tools_api if t["function"]["name"] in self.available_tools]

            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": api_messages,
                "max_tokens": self.max_tokens_per_step,
                "stream": True,
            }
            if tools_api:
                kwargs["tools"] = tools_api

            try:
                stream = self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                yield StreamEvent(StreamEventType.ERROR, {"message": str(exc)})
                self.state = AgentState.ERROR
                return

            usage_info = None

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # Capture usage if available (some providers send it on the last chunk)
                if hasattr(chunk, "usage") and chunk.usage:
                    usage_info = chunk.usage

                # --- Text content streaming ---
                if delta.content:
                    text_chunks.append(delta.content)
                    yield StreamEvent(StreamEventType.TEXT_DELTA, {"text": delta.content})

                # --- Tool call streaming ---
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        tc_id = tc_delta.id or ""
                        tc_index = tc_delta.index

                        if tc_index not in tool_call_accumulators:
                            tool_call_accumulators[tc_index] = {
                                "id": tc_id,
                                "name": "",
                                "arguments_str": "",
                            }

                        acc = tool_call_accumulators[tc_index]

                        # New ID (first chunk for this tool call)
                        if tc_id:
                            acc["id"] = tc_id
                            yield StreamEvent(StreamEventType.TOOL_CALL_START, {
                                "id": tc_id,
                                "name": "",  # Name comes in same or later chunk
                            })

                        # Function name
                        if tc_delta.function and tc_delta.function.name:
                            acc["name"] = tc_delta.function.name
                            yield StreamEvent(StreamEventType.TOOL_CALL_START, {
                                "id": acc["id"],
                                "name": tc_delta.function.name,
                            })

                        # Function arguments (incremental)
                        if tc_delta.function and tc_delta.function.arguments:
                            acc["arguments_str"] += tc_delta.function.arguments
                            yield StreamEvent(StreamEventType.TOOL_CALL_ARGS, {
                                "id": acc["id"],
                                "args_delta": tc_delta.function.arguments,
                            })

            # --- Reconstruct the full assistant message ---
            full_text = "".join(text_chunks) or None
            tool_calls_parsed: list[ToolCall] = []

            for idx in sorted(tool_call_accumulators.keys()):
                acc = tool_call_accumulators[idx]
                try:
                    args = json.loads(acc["arguments_str"]) if acc["arguments_str"] else {}
                except json.JSONDecodeError:
                    args = {"_raw": acc["arguments_str"]}

                tc = ToolCall(id=acc["id"], name=acc["name"], arguments=args)
                tool_calls_parsed.append(tc)
                yield StreamEvent(StreamEventType.TOOL_CALL_END, {
                    "id": acc["id"],
                    "name": acc["name"],
                    "arguments": args,
                })

            assistant_msg = Message(
                role=Role.ASSISTANT,
                content=full_text,
                tool_calls=tool_calls_parsed or None,
            )
            self.messages.append(assistant_msg)

            token_usage = usage_info.total_tokens if usage_info else 0
            entry.thought = (full_text or "")[:200]
            entry.token_usage = token_usage

            # --- ACT: Handle tool calls ---
            if tool_calls_parsed:
                self.state = AgentState.ACTING
                entry.state = AgentState.ACTING
                entry.action = f"Calling {len(tool_calls_parsed)} tool(s): {[tc.name for tc in tool_calls_parsed]}"

                results = self._execute_tools(tool_calls_parsed)

                for result in results:
                    self.messages.append(Message(
                        role=Role.TOOL,
                        content=result.output,
                        tool_call_id=result.call_id,
                        name=result.name,
                    ))
                    entry.observation = (result.output or "")[:200]
                    yield StreamEvent(StreamEventType.TOOL_RESULT, {
                        "name": result.name,
                        "output": result.output[:500],  # Cap for streaming
                        "success": result.success,
                    })

                self.state = AgentState.OBSERVING
            else:
                # No tool calls — agent is done
                self.state = AgentState.FINISHED
                self.trace.success = True
                self.trace.add_entry(entry)
                self.trace.total_tokens += token_usage
                self.trace.total_steps = max(self.trace.total_steps, step)

                final_text = full_text or ""
                self._persist_run(task, final_text)
                self.memory_manager.save_session_insights(task, final_text, True)

                yield StreamEvent(StreamEventType.DONE, {
                    "success": True,
                    "total_steps": step,
                    "total_tokens": self.trace.total_tokens,
                    "final_text": final_text,
                })
                return

            self.trace.add_entry(entry)
            self.trace.total_tokens += token_usage
            self.trace.total_steps = max(self.trace.total_steps, step)

        # Reached max steps
        self.state = AgentState.FINISHED
        self.trace.success = False
        self._persist_run(task, f"[Agent reached maximum steps ({self.max_steps})]")
        self.memory_manager.save_session_insights(task, "", False)

        yield StreamEvent(StreamEventType.DONE, {
            "success": False,
            "total_steps": self.max_steps,
            "total_tokens": self.trace.total_tokens,
            "final_text": f"[Agent reached maximum steps ({self.max_steps})]",
        })

    def _call_llm(self) -> Any:
        """Make an LLM API call with the current conversation history."""
        api_messages = [msg.to_api_format() for msg in self.messages]
        tools_api = self.tool_registry.get_api_format() if self.tool_registry else None

        # Filter to only this agent's available tools
        if tools_api and self.available_tools:
            tools_api = [t for t in tools_api if t["function"]["name"] in self.available_tools]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": self.max_tokens_per_step,
        }
        if tools_api:
            kwargs["tools"] = tools_api

        return self.client.chat.completions.create(**kwargs)

    def _parse_response(self, response: Any) -> Message:
        """Parse the LLM response into a Message object."""
        choice = response.choices[0]
        msg = choice.message

        content = msg.content
        tool_calls = None

        if msg.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments,
                )
                for tc in msg.tool_calls
            ]

        return Message(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

    def _execute_tools(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """Execute a batch of tool calls and return results."""
        import time as _time

        results = []
        for tc in tool_calls:
            start = _time.monotonic()
            output = self.tool_registry.execute(tc.name, tc.arguments)
            duration = int((_time.monotonic() - start) * 1000)
            success = not output.startswith("Error:")
            results.append(ToolResult(
                call_id=tc.id,
                name=tc.name,
                output=output,
                success=success,
                error=output if not success else None,
            ))

            # Log tool call to storage
            if self.storage and self._conversation_id:
                self.storage.save_tool_call(
                    conversation_id=self._conversation_id,
                    agent_name=self.name,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    output=output[:2000],  # Cap output length
                    success=success,
                    duration_ms=duration,
                )

        return results

    def _persist_run(self, task: str, result: str) -> None:
        """Save the conversation and trace to storage after a run completes."""
        if not self.storage or not self._conversation_id:
            return

        # Save conversation
        self.storage.save_conversation(
            conv_id=self._conversation_id,
            task=task,
            messages=self.messages,
            agent_name=self.name,
            model=self.model,
            success=self.trace.success,
            total_tokens=self.trace.total_tokens,
            total_steps=self.trace.total_steps,
        )

        # Save execution trace
        self.storage.save_trace(
            conversation_id=self._conversation_id,
            trace=self.trace,
        )
