"""Forge demo — run a coding agent on the current project.

Usage:
    # Set your API key first
    export OPENAI_API_KEY="sk-..."

    # Run with a single agent
    python examples/demo.py "Add a hello() function to forge/__init__.py"

    # Run with multi-agent orchestration
    python examples/demo.py --multi "Refactor the tool registry to support async tools"

    # Plan only (no execution)
    python examples/demo.py --plan "Add unit tests for the context manager"
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from forge.config import ForgeConfig
from forge.core.agent import Agent
from forge.core.context import ContextManager
from forge.core.orchestrator import Orchestrator
from forge.tools.base import ToolRegistry
from forge.tools.file_ops import ListFilesTool, ReadFileTool, WriteFileTool
from forge.tools.search import SearchCodeTool
from forge.tools.terminal import RunCommandTool
from forge.agents.planner import PlannerAgent

from openai import OpenAI


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Forge — AI coding agent demo")
    parser.add_argument("task", help="The coding task to execute")
    parser.add_argument("--workspace", "-w", default=".", help="Project directory")
    parser.add_argument("--model", "-m", default=None, help="LLM model name")
    parser.add_argument("--multi", action="store_true", help="Use multi-agent orchestration")
    parser.add_argument("--plan-only", action="store_true", help="Plan only, no execution")
    args = parser.parse_args()

    # Setup
    config = ForgeConfig.from_env()
    config.workspace = Path(args.workspace).resolve()
    if args.model:
        config.model = args.model

    if not config.api_key:
        print("Error: Set OPENAI_API_KEY or FORGE_API_KEY environment variable")
        sys.exit(1)

    client = OpenAI(**config.to_openai_client_kwargs())

    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=config.workspace))
    registry.register(WriteFileTool(workspace=config.workspace))
    registry.register(ListFilesTool(workspace=config.workspace))
    registry.register(SearchCodeTool(workspace=config.workspace))
    registry.register(RunCommandTool(workspace=config.workspace, timeout=config.command_timeout))

    ctx_mgr = ContextManager(workspace=config.workspace, max_context_tokens=config.max_context_tokens)

    # Print workspace info
    print(f"\n🔨 Forge Agent")
    print(f"   Model: {config.model}")
    print(f"   Workspace: {config.workspace}")
    print(f"   Tools: {registry}")
    print(f"   Files indexed: {ctx_mgr.repo_map.total_files}")
    print()

    if args.plan_only:
        planner = PlannerAgent(
            client=client, model=config.model,
            tool_registry=registry, context_manager=ctx_mgr,
        )
        plan = planner.plan(args.task)
        print(f"\n📋 Execution Plan: {plan.goal}")
        if plan.rationale:
            print(f"   Rationale: {plan.rationale}")
        for step in plan.steps:
            print(f"   {step.index + 1}. {step.description}")
    elif args.multi:
        print("🚀 Running with multi-agent orchestration (Planner → Coder → Reviewer)")
        orchestrator = Orchestrator(
            client=client, tool_registry=registry,
            context_manager=ctx_mgr, model=config.model,
        )
        result = orchestrator.run(args.task)
        print(f"\n{'✅' if result.success else '❌'} Result:")
        print(result.final_output)
        print(f"\n   Steps: {result.steps_completed} completed, {result.steps_failed} failed")
        print(f"   Tokens: {result.total_tokens}")
    else:
        print("🤖 Running with single agent (ReAct loop)")
        agent = Agent(
            name="Forge", client=client, model=config.model,
            tool_registry=registry, context_manager=ctx_mgr,
            max_steps=config.max_steps,
        )
        result = agent.run(args.task)
        print(f"\n📝 Result:\n{result}")
        print(f"\n   Steps: {agent.trace.total_steps} | Tokens: {agent.trace.total_tokens}")


if __name__ == "__main__":
    main()
