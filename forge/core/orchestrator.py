"""Multi-agent orchestrator — coordinate Planner → Coder → Reviewer.

The orchestrator implements the "Plan-Execute-Review" pattern:
1. Planner breaks the task into steps
2. Coder executes each step
3. Reviewer checks the result and suggests fixes
4. Loop until done or max iterations reached

This is the same architecture used by Claude Code (nested sub-agents),
Trae (SOLO multi-agent), and ZCode (grouped workspaces).
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .agent import Agent
from .context import ContextManager
from .memory import MemoryManager
from .storage import Storage
from .types import Plan, Step, StepStatus, StreamEvent, StreamEventType
from ..tools.base import ToolRegistry


# ---------------------------------------------------------------------------
# Orchestrator result
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorResult:
    """Result of a full multi-agent orchestration run."""

    task: str
    plan: Plan | None = None
    steps_completed: int = 0
    steps_failed: int = 0
    total_tokens: int = 0
    final_output: str = ""
    success: bool = False
    trace: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Coordinate multiple agents to solve a complex task.

    Usage:
        orch = Orchestrator(client, tool_registry, context_manager)
        result = orch.run("Add a login page to the app")
    """

    def __init__(
        self,
        client: OpenAI,
        tool_registry: ToolRegistry,
        context_manager: ContextManager | None = None,
        memory_manager: MemoryManager | None = None,
        storage: Storage | None = None,
        model: str = "gpt-4o",
        max_iterations: int = 3,
    ) -> None:
        self.client = client
        self.tool_registry = tool_registry
        self.context_manager = context_manager
        self.memory_manager = memory_manager or MemoryManager(storage=storage)
        self.storage = storage
        self.model = model
        self.max_iterations = max_iterations

    def run(self, task: str) -> OrchestratorResult:
        """Execute the full Plan → Code → Review pipeline."""
        result = OrchestratorResult(task=task)

        # Phase 1: Plan
        from ..agents.planner import PlannerAgent

        planner = PlannerAgent(
            client=self.client,
            model=self.model,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            memory_manager=self.memory_manager,
            storage=self.storage,
        )
        plan = planner.plan(task)
        result.plan = plan
        result.trace.append({"phase": "plan", "steps": len(plan.steps), "rationale": plan.rationale})

        # Phase 2: Execute each step with the Coder agent
        from ..agents.coder import CoderAgent

        coder = CoderAgent(
            client=self.client,
            model=self.model,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            memory_manager=self.memory_manager,
            storage=self.storage,
        )

        for step in plan.steps:
            step.status = StepStatus.IN_PROGRESS
            step_output = coder.run(f"Step {step.index + 1}/{len(plan.steps)}: {step.description}\nOverall goal: {task}")
            step.result = step_output

            # Phase 3: Review the step
            if step_output and not step_output.startswith("[Agent reached"):
                from ..agents.reviewer import ReviewerAgent

                reviewer = ReviewerAgent(
                    client=self.client,
                    model=self.model,
                    tool_registry=self.tool_registry,
                    context_manager=self.context_manager,
                    memory_manager=self.memory_manager,
                    storage=self.storage,
                )

                review = reviewer.review(task, step.description, step_output)

                if review.get("approved", False):
                    step.status = StepStatus.DONE
                    result.steps_completed += 1
                else:
                    # Try once more with the review feedback
                    feedback = review.get("feedback", "")
                    retry_output = coder.run(
                        f"Retry step {step.index + 1}: {step.description}\n"
                        f"Previous attempt had issues: {feedback}\n"
                        f"Overall goal: {task}"
                    )
                    step.result = retry_output
                    step.status = StepStatus.DONE if retry_output and not retry_output.startswith("[Agent reached") else StepStatus.FAILED
                    if step.status == StepStatus.DONE:
                        result.steps_completed += 1
                    else:
                        result.steps_failed += 1
            else:
                step.status = StepStatus.FAILED
                result.steps_failed += 1

            result.trace.append({
                "phase": "execute",
                "step": step.index,
                "description": step.description,
                "status": step.status.value,
                "result_length": len(step.result or ""),
            })

        # Aggregate results
        result.success = result.steps_completed > 0 and result.steps_failed == 0
        completed_steps = [s for s in plan.steps if s.status == StepStatus.DONE]
        result.final_output = "\n\n".join(
            f"### Step {s.index + 1}: {s.description}\n{s.result}"
            for s in completed_steps
        )
        result.total_tokens = (
            planner.trace.total_tokens
            + coder.trace.total_tokens
        )

        return result

    def run_stream(self, task: str) -> Generator[StreamEvent, None, None]:
        """Stream the full Plan → Code → Review pipeline.

        Yields StreamEvent objects from each sub-agent, with additional
        orchestration-level events (phase transitions, step progress).
        """
        from ..agents.planner import PlannerAgent
        from ..agents.coder import CoderAgent

        result = OrchestratorResult(task=task)

        # ---- Phase 1: Plan ----
        yield StreamEvent(StreamEventType.STEP_START, {"phase": "planning", "step": 0})

        planner = PlannerAgent(
            client=self.client,
            model=self.model,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            memory_manager=self.memory_manager,
            storage=self.storage,
        )

        # Run planner in streaming mode — forward its events
        plan_text_parts: list[str] = []
        for event in planner.run_stream(task):
            if event.type == StreamEventType.TEXT_DELTA:
                plan_text_parts.append(event.data.get("text", ""))
            yield event  # Forward all planner events to the caller

        # Reconstruct the plan from the planner's final response
        plan = planner.parse_plan("".join(plan_text_parts)) if hasattr(planner, "parse_plan") else planner.plan(task)
        result.plan = plan

        yield StreamEvent(StreamEventType.TOOL_RESULT, {
            "name": "planner",
            "output": f"Plan created with {len(plan.steps)} steps",
            "success": True,
        })

        # ---- Phase 2: Execute each step ----
        coder = CoderAgent(
            client=self.client,
            model=self.model,
            tool_registry=self.tool_registry,
            context_manager=self.context_manager,
            memory_manager=self.memory_manager,
            storage=self.storage,
        )

        for step in plan.steps:
            step.status = StepStatus.IN_PROGRESS
            yield StreamEvent(StreamEventType.STEP_START, {
                "phase": "executing",
                "step": step.index + 1,
                "total_steps": len(plan.steps),
                "description": step.description,
            })

            step_text_parts: list[str] = []
            for event in coder.run_stream(
                f"Step {step.index + 1}/{len(plan.steps)}: {step.description}\nOverall goal: {task}"
            ):
                if event.type == StreamEventType.TEXT_DELTA:
                    step_text_parts.append(event.data.get("text", ""))
                yield event

            step_output = "".join(step_text_parts) or coder.run(
                f"Step {step.index + 1}/{len(plan.steps)}: {step.description}\nOverall goal: {task}"
            )
            step.result = step_output

            # ---- Phase 3: Review ----
            if step_output and not step_output.startswith("[Agent reached"):
                from ..agents.reviewer import ReviewerAgent

                reviewer = ReviewerAgent(
                    client=self.client,
                    model=self.model,
                    tool_registry=self.tool_registry,
                    context_manager=self.context_manager,
                    memory_manager=self.memory_manager,
                    storage=self.storage,
                )

                review = reviewer.review(task, step.description, step_output)
                if review.get("approved", False):
                    step.status = StepStatus.DONE
                    result.steps_completed += 1
                else:
                    # Retry once with feedback
                    feedback = review.get("feedback", "")
                    retry_text_parts: list[str] = []
                    for event in coder.run_stream(
                        f"Retry step {step.index + 1}: {step.description}\n"
                        f"Previous attempt had issues: {feedback}\n"
                        f"Overall goal: {task}"
                    ):
                        if event.type == StreamEventType.TEXT_DELTA:
                            retry_text_parts.append(event.data.get("text", ""))
                        yield event

                    retry_output = "".join(retry_text_parts)
                    step.result = retry_output
                    step.status = StepStatus.DONE if retry_output else StepStatus.FAILED
                    if step.status == StepStatus.DONE:
                        result.steps_completed += 1
                    else:
                        result.steps_failed += 1
            else:
                step.status = StepStatus.FAILED
                result.steps_failed += 1

        # Aggregate
        result.success = result.steps_completed > 0
        completed_steps = [s for s in plan.steps if s.status == StepStatus.DONE]
        result.final_output = "\n\n".join(
            f"### Step {s.index + 1}: {s.description}\n{s.result}"
            for s in completed_steps
        )
        result.total_tokens = planner.trace.total_tokens + coder.trace.total_tokens

        yield StreamEvent(StreamEventType.DONE, {
            "success": result.success,
            "total_steps": len(plan.steps),
            "total_tokens": result.total_tokens,
            "final_text": result.final_output,
            "steps_completed": result.steps_completed,
            "steps_failed": result.steps_failed,
        })
