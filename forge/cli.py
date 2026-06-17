"""Forge CLI — command-line interface for the agent framework.

Supports both streaming (real-time typewriter) and non-streaming modes.
Streaming is the default for interactive `chat` and `run` commands.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.live import Live
from rich.text import Text
from rich.table import Table
from rich.spinner import Spinner
from rich.columns import Columns

from .config import ForgeConfig
from .core.agent import Agent
from .core.context import ContextManager
from .core.memory import MemoryManager, MemoryType
from .core.orchestrator import Orchestrator
from .core.storage import Storage
from .core.types import StreamEventType
from .skills import SkillRegistry
from .tools.base import ToolRegistry
from .tools.file_ops import ListFilesTool, ReadFileTool, WriteFileTool
from .tools.search import SearchCodeTool
from .tools.terminal import RunCommandTool

app = typer.Typer(
    name="forge",
    help="Forge — A lightweight multi-agent coding assistant framework",
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# Helper: Build shared components
# ---------------------------------------------------------------------------

def _build_storage(config: ForgeConfig) -> Storage:
    """Build a Storage instance (shared across all commands)."""
    return Storage(db_path=config.storage_path)


def _build_registry(config: ForgeConfig) -> ToolRegistry:
    """Build a ToolRegistry with all standard tools."""
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace=config.workspace))
    registry.register(WriteFileTool(workspace=config.workspace))
    registry.register(ListFilesTool(workspace=config.workspace))
    registry.register(SearchCodeTool(workspace=config.workspace))
    registry.register(RunCommandTool(workspace=config.workspace, timeout=config.command_timeout))
    return registry


def _build_context_manager(config: ForgeConfig) -> ContextManager:
    """Build a ContextManager for the workspace."""
    return ContextManager(workspace=config.workspace, max_context_tokens=config.max_context_tokens)


def _build_memory_manager(storage: Storage) -> MemoryManager:
    """Build a MemoryManager backed by storage."""
    return MemoryManager(storage=storage)


def _load_skills(config: ForgeConfig, registry: ToolRegistry) -> SkillRegistry:
    """Discover and load skills, registering their tools."""
    skill_reg = SkillRegistry()
    skill_reg.discover_and_load(workspace=config.workspace, tool_registry=registry)
    return skill_reg


# ---------------------------------------------------------------------------
# Streaming renderer — the heart of the typewriter effect
# ---------------------------------------------------------------------------

def _render_stream(agent: Agent, task: str) -> str:
    """Run an agent with streaming and render events to the console in real-time.

    Returns the final text result.
    """
    collected_text = ""
    current_tool_name = ""
    step_num = 0

    # Use Rich Live for smooth, flicker-free updates
    with Live(console=console, refresh_per_second=15, vertical_overflow="visible") as live:
        for event in agent.run_stream(task):
            etype = event.type
            data = event.data

            if etype == StreamEventType.STEP_START:
                step_num = data["step"]
                live.update(Text(f"  🔵 Step {step_num} — thinking...", style="dim blue"))

            elif etype == StreamEventType.TEXT_DELTA:
                collected_text += data["text"]
                # Render accumulated text as markdown in a panel
                live.update(Markdown(collected_text))

            elif etype == StreamEventType.TOOL_CALL_START:
                name = data.get("name", "")
                if name:
                    current_tool_name = name
                    live.update(Text(f"  🔧 Calling {name}...", style="yellow"))

            elif etype == StreamEventType.TOOL_CALL_ARGS:
                # Silently accumulate — don't show raw args to user
                pass

            elif etype == StreamEventType.TOOL_CALL_END:
                name = data.get("name", "unknown")
                current_tool_name = name

            elif etype == StreamEventType.TOOL_RESULT:
                name = data.get("name", "unknown")
                success = data.get("success", True)
                icon = "✅" if success else "❌"
                output_preview = data.get("output", "")[:150]
                if current_tool_name:
                    live.update(Text(
                        f"  {icon} {current_tool_name}: {output_preview}",
                        style="green" if success else "red",
                    ))

            elif etype == StreamEventType.DONE:
                success = data.get("success", False)
                total_steps = data.get("total_steps", 0)
                total_tokens = data.get("total_tokens", 0)
                final = data.get("final_text", collected_text)

                if not collected_text and final:
                    collected_text = final

                icon = "✅" if success else "⚠️"
                footer = f"\n\n{icon} Done in {total_steps} step(s) | {total_tokens:,} tokens"
                live.update(Markdown(collected_text + footer))

            elif etype == StreamEventType.ERROR:
                live.update(Text(f"  ❌ Error: {data.get('message', 'unknown')}", style="red"))

    return collected_text


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def chat(
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Project directory")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="LLM model name")] = None,
    provider: Annotated[Optional[str], typer.Option("--provider", "-p", help="LLM provider")] = None,
    no_stream: Annotated[bool, typer.Option("--no-stream", help="Disable streaming output")] = False,
) -> None:
    """Start an interactive coding session with a single agent."""
    from openai import OpenAI

    config = ForgeConfig.from_env()
    if workspace:
        config.workspace = Path(workspace).resolve()
    if model:
        config.model = model
    if provider:
        config.provider = provider

    if not config.api_key:
        console.print("[red]Error: No API key found. Set FORGE_API_KEY or OPENAI_API_KEY.[/red]")
        raise typer.Exit(1)

    client = OpenAI(**config.to_openai_client_kwargs())
    storage = _build_storage(config)
    registry = _build_registry(config)
    ctx_mgr = _build_context_manager(config)
    memory_mgr = _build_memory_manager(storage)
    skill_reg = _load_skills(config, registry)

    agent = Agent(
        name="Forge",
        client=client,
        model=config.model,
        tool_registry=registry,
        context_manager=ctx_mgr,
        memory_manager=memory_mgr,
        storage=storage,
        max_steps=config.max_steps,
    )

    # Inject skill prompts into agent's system prompt context
    skill_addon = skill_reg.build_system_addon()

    console.print(Panel(
        f"[bold]Forge Agent[/bold] — Interactive Coding Session\n"
        f"Model: {config.model} | Workspace: {config.workspace}\n"
        f"Tools: {len(registry)} | Skills: {len(skill_reg.list_skills())} | Memory: active\n"
        f"Streaming: {'off' if no_stream else 'on'} | Type 'exit' to quit",
        title="🔨 Forge",
        border_style="blue",
    ))

    while True:
        try:
            user_input = console.input("[bold green]You>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        if no_stream:
            # Non-streaming mode: wait for full response, then display
            console.print("[bold blue]Forge>[/bold blue] ", end="")
            result = agent.run(user_input)
            console.print(Markdown(result))
        else:
            # Streaming mode: real-time typewriter effect
            console.print()
            result = _render_stream(agent, user_input)

        console.print(f"[dim]Steps: {agent.trace.total_steps} | Tokens: {agent.trace.total_tokens}[/dim]\n")


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="The coding task to execute")],
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Project directory")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="LLM model name")] = None,
    multi: Annotated[bool, typer.Option("--multi", help="Use multi-agent orchestration")] = False,
    no_stream: Annotated[bool, typer.Option("--no-stream", help="Disable streaming output")] = False,
) -> None:
    """Run a single task with the agent (or multi-agent orchestrator)."""
    from openai import OpenAI

    config = ForgeConfig.from_env()
    if workspace:
        config.workspace = Path(workspace).resolve()
    if model:
        config.model = model

    if not config.api_key:
        console.print("[red]Error: No API key found. Set FORGE_API_KEY or OPENAI_API_KEY.[/red]")
        raise typer.Exit(1)

    client = OpenAI(**config.to_openai_client_kwargs())
    storage = _build_storage(config)
    registry = _build_registry(config)
    ctx_mgr = _build_context_manager(config)
    memory_mgr = _build_memory_manager(storage)
    skill_reg = _load_skills(config, registry)

    if multi:
        console.print(f"[bold]🔨 Running with multi-agent orchestration...[/bold]")
        orchestrator = Orchestrator(
            client=client,
            tool_registry=registry,
            context_manager=ctx_mgr,
            memory_manager=memory_mgr,
            storage=storage,
            model=config.model,
            max_iterations=config.max_iterations,
        )
        result = orchestrator.run(task)

        console.print(Panel(Markdown(result.final_output), title="Result", border_style="green"))
        console.print(
            f"[dim]Steps: {result.steps_completed} completed, {result.steps_failed} failed | "
            f"Tokens: {result.total_tokens}[/dim]"
        )
    else:
        agent = Agent(
            name="Forge",
            client=client,
            model=config.model,
            tool_registry=registry,
            context_manager=ctx_mgr,
            memory_manager=memory_mgr,
            storage=storage,
            max_steps=config.max_steps,
        )

        if no_stream:
            result = agent.run(task)
            console.print(Panel(Markdown(result), title="Result", border_style="green"))
        else:
            console.print()
            result = _render_stream(agent, task)
            console.print()

        console.print(f"[dim]Steps: {agent.trace.total_steps} | Tokens: {agent.trace.total_tokens}[/dim]")


@app.command()
def plan(
    task: Annotated[str, typer.Argument(help="The task to plan")],
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Project directory")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="LLM model name")] = None,
) -> None:
    """Plan a task without executing it (Planner agent only)."""
    from openai import OpenAI

    from .agents.planner import PlannerAgent

    config = ForgeConfig.from_env()
    if workspace:
        config.workspace = Path(workspace).resolve()
    if model:
        config.model = model

    if not config.api_key:
        console.print("[red]Error: No API key found. Set FORGE_API_KEY or OPENAI_API_KEY.[/red]")
        raise typer.Exit(1)

    client = OpenAI(**config.to_openai_client_kwargs())
    storage = _build_storage(config)
    registry = _build_registry(config)
    ctx_mgr = _build_context_manager(config)
    memory_mgr = _build_memory_manager(storage)

    planner = PlannerAgent(
        client=client,
        model=config.model,
        tool_registry=registry,
        context_manager=ctx_mgr,
        memory_manager=memory_mgr,
        storage=storage,
    )

    plan_result = planner.plan(task)

    console.print(Panel(
        f"[bold]Goal:[/bold] {plan_result.goal}\n\n"
        + (f"[bold]Rationale:[/bold] {plan_result.rationale}\n\n" if plan_result.rationale else "")
        + "\n".join(
            f"  {i + 1}. [{s.status.value}] {s.description}"
            for i, s in enumerate(plan_result.steps)
        ),
        title="Execution Plan",
        border_style="yellow",
    ))


@app.command()
def scan(
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Project directory")] = None,
) -> None:
    """Scan and display the project structure (repo map)."""
    config = ForgeConfig.from_env()
    if workspace:
        config.workspace = Path(workspace).resolve()

    ctx_mgr = _build_context_manager(config)
    repo_map = ctx_mgr.repo_map

    console.print(Panel(
        f"[bold]Root:[/bold] {repo_map.root}\n"
        f"[bold]Files:[/bold] {repo_map.total_files}\n"
        f"[bold]Lines:[/bold] {repo_map.total_lines}",
        title="Repo Map",
        border_style="cyan",
    ))

    console.print(repo_map.summary_text())


# ---------------------------------------------------------------------------
# Memory commands
# ---------------------------------------------------------------------------

mem_app = typer.Typer(help="Manage agent memory and knowledge base")
app.add_typer(mem_app, name="memory")


@mem_app.command("list")
def memory_list(
    memory_type: Annotated[Optional[str], typer.Option("--type", "-t", help="Filter by type: fact, preference, pattern, convention, error_lesson")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max entries to show")] = 20,
) -> None:
    """List all memories in the knowledge base."""
    config = ForgeConfig.from_env()
    storage = _build_storage(config)

    from .core.memory import MemoryScope
    mt = MemoryType(memory_type) if memory_type else None
    entries = storage.list_memories(scope=MemoryScope.LONG_TERM, memory_type=mt, limit=limit)

    if not entries:
        console.print("[dim]No memories stored yet.[/dim]")
        return

    table = Table(title="Agent Memories", show_lines=True)
    table.add_column("Key", style="cyan", max_width=30)
    table.add_column("Type", style="magenta")
    table.add_column("Content", max_width=50)
    table.add_column("Source", style="dim")
    table.add_column("Access", justify="right")

    for entry in entries:
        table.add_row(
            entry.key[:30],
            entry.memory_type.value,
            entry.content[:50],
            entry.source[:20],
            str(entry.access_count),
        )

    console.print(table)


@mem_app.command("add")
def memory_add(
    key: Annotated[str, typer.Argument(help="Memory key")],
    content: Annotated[str, typer.Argument(help="Memory content")],
    memory_type: Annotated[str, typer.Option("--type", "-t", help="Type: fact, preference, pattern, convention, error_lesson")] = "fact",
) -> None:
    """Add a new memory to the knowledge base."""
    from .core.memory import MemoryEntry, MemoryScope

    config = ForgeConfig.from_env()
    storage = _build_storage(config)

    entry = MemoryEntry(
        key=key,
        content=content,
        scope=MemoryScope.LONG_TERM,
        memory_type=MemoryType(memory_type),
        source="cli",
        confidence=1.0,
        created_at=__import__("time").time(),
        updated_at=__import__("time").time(),
    )
    storage.save_memory(entry)
    console.print(f"[green]✓[/green] Memory saved: {key}")


@mem_app.command("search")
def memory_search(
    query: Annotated[str, typer.Argument(help="Search query")],
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max results")] = 10,
) -> None:
    """Search memories by keyword."""
    config = ForgeConfig.from_env()
    storage = _build_storage(config)

    results = storage.search_memories(query, limit=limit)
    if not results:
        console.print(f"[dim]No memories matching '{query}'[/dim]")
        return

    for entry in results:
        console.print(f"[cyan]{entry.key}[/cyan] ({entry.memory_type.value})")
        console.print(f"  {entry.content}")
        console.print()


@mem_app.command("forget")
def memory_forget(
    key: Annotated[str, typer.Argument(help="Memory key to delete")],
) -> None:
    """Delete a memory from the knowledge base."""
    config = ForgeConfig.from_env()
    storage = _build_storage(config)

    if storage.delete_memory(key):
        console.print(f"[green]✓[/green] Memory deleted: {key}")
    else:
        console.print(f"[yellow]Memory not found: {key}[/yellow]")


# ---------------------------------------------------------------------------
# Skills commands
# ---------------------------------------------------------------------------

skills_app = typer.Typer(help="Manage agent skills and extensions")
app.add_typer(skills_app, name="skill")


@skills_app.command("list")
def skill_list(
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Project directory")] = None,
) -> None:
    """List all available skills."""
    config = ForgeConfig.from_env()
    if workspace:
        config.workspace = Path(workspace).resolve()

    skill_reg = SkillRegistry()
    count = skill_reg.discover_and_load(workspace=config.workspace)

    skills = skill_reg.list_skills(enabled_only=False)
    if not skills:
        console.print("[dim]No skills found. Add skills to .forge/skills/ or ~/.forge/skills/[/dim]")
        return

    table = Table(title="Available Skills", show_lines=True)
    table.add_column("Name", style="cyan")
    table.add_column("Version")
    table.add_column("Description", max_width=40)
    table.add_column("Tools", justify="right")
    table.add_column("Status")

    for skill in skills:
        status = "[green]enabled[/green]" if skill.enabled else "[dim]disabled[/dim]"
        table.add_row(
            skill.name,
            skill.version,
            skill.description[:40],
            str(len(skill.tools)),
            status,
        )

    console.print(table)


@skills_app.command("info")
def skill_info(
    name: Annotated[str, typer.Argument(help="Skill name")],
) -> None:
    """Show detailed information about a skill."""
    config = ForgeConfig.from_env()
    skill_reg = SkillRegistry()
    skill_reg.discover_and_load(workspace=config.workspace)

    skill = skill_reg.get(name)
    if not skill:
        console.print(f"[red]Skill not found: {name}[/red]")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold]{skill.name}[/bold] v{skill.version}\n"
        f"Author: {skill.author}\n"
        f"Tags: {', '.join(skill.tags) or 'none'}\n\n"
        f"{skill.description}\n\n"
        f"Tools: {', '.join(skill.tool_names) or 'none'}\n"
        f"Source: {skill.source_path or 'unknown'}",
        title=f"Skill: {name}",
        border_style="green",
    ))


# ---------------------------------------------------------------------------
# Stats command
# ---------------------------------------------------------------------------

@app.command()
def stats() -> None:
    """Show usage statistics and database info."""
    config = ForgeConfig.from_env()
    storage = _build_storage(config)
    data = storage.get_stats()

    console.print(Panel(
        f"[bold]Conversations:[/bold] {data['total_conversations']}\n"
        f"[bold]Success rate:[/bold] {data['success_rate']}%\n"
        f"[bold]Total tokens:[/bold] {data['total_tokens_used']:,}\n"
        f"[bold]Tool calls:[/bold] {data['total_tool_calls']}\n"
        f"[bold]Memories:[/bold] {data['total_memories']}\n"
        f"[bold]DB size:[/bold] {data['db_size_mb']} MB",
        title="Forge Stats",
        border_style="blue",
    ))

    # Also show tool usage stats
    tool_stats = storage.get_tool_stats()
    if tool_stats:
        table = Table(title="Tool Usage")
        table.add_column("Tool", style="cyan")
        table.add_column("Calls", justify="right")
        table.add_column("Failures", justify="right", style="red")
        table.add_column("Avg Duration (ms)", justify="right")

        for stat in tool_stats:
            table.add_row(
                stat["tool_name"],
                str(stat["call_count"]),
                str(stat["fail_count"]),
                str(stat["avg_duration_ms"]),
            )
        console.print(table)


if __name__ == "__main__":
    app()
