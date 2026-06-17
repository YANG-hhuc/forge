"""Skill registry — manage loaded skills and integrate them with the agent.

The SkillRegistry is the runtime manager for skills:
- Registers/disables skills
- Merges skill tools into the ToolRegistry
- Builds combined system prompt addons from skill prompts
- Provides query interface for "what can this agent do?"
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..tools.base import BaseTool, ToolRegistry
from .definition import SkillDefinition, SkillTool
from .loader import SkillLoader


# ---------------------------------------------------------------------------
# Declarative tool — executes shell commands
# ---------------------------------------------------------------------------

class DeclarativeTool(BaseTool):
    """A tool created from a skill's declarative command definition.

    For simple tools that just run a shell command with template substitution.
    Example from skill.yaml:
        command: "git commit -m '{message}'"
    The tool substitutes {message} with the argument value.
    """

    def __init__(self, skill_tool: SkillTool) -> None:
        self._tool = skill_tool

    @property
    def name(self) -> str:
        return self._tool.name

    @property
    def description(self) -> str:
        return self._tool.description

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return self._tool.parameters

    def execute(self, **kwargs: Any) -> str:
        if not self._tool.command:
            return f"Error: Declarative tool '{self.name}' has no command template."

        # Simple template substitution
        import subprocess
        try:
            cmd = self._tool.command.format(**kwargs)
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=30,
            )
            output = result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"
            if result.returncode != 0:
                output = f"Error (exit code {result.returncode}): {output}"
            return output or "(no output)"
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after 30s"
        except KeyError as e:
            return f"Error: Missing parameter {e} for command template"
        except Exception as e:
            return f"Error: {e}"


# ---------------------------------------------------------------------------
# Skill Registry
# ---------------------------------------------------------------------------

class SkillRegistry:
    """Manage loaded skills and integrate them with the agent runtime.

    Usage:
        skill_reg = SkillRegistry()
        skill_reg.discover_and_load(workspace=Path("."))

        # Merge skill tools into the tool registry
        skill_reg.register_tools(tool_registry)

        # Get combined prompt addons
        prompt_block = skill_reg.build_system_addon()
    """

    def __init__(self) -> None:
        self._skills: dict[str, SkillDefinition] = {}
        self._python_tools: dict[str, list[BaseTool]] = {}  # skill_name -> tools

    def register(self, skill: SkillDefinition) -> None:
        """Register a skill definition."""
        self._skills[skill.name] = skill

    def unregister(self, name: str) -> None:
        """Remove a skill by name."""
        self._skills.pop(name, None)
        self._python_tools.pop(name, None)

    def enable(self, name: str) -> None:
        """Enable a skill."""
        skill = self._skills.get(name)
        if skill:
            skill.enabled = True

    def disable(self, name: str) -> None:
        """Disable a skill (keeps it loaded but inactive)."""
        skill = self._skills.get(name)
        if skill:
            skill.enabled = False

    def get(self, name: str) -> SkillDefinition | None:
        """Get a skill by name."""
        return self._skills.get(name)

    def list_skills(self, enabled_only: bool = True) -> list[SkillDefinition]:
        """List all loaded skills."""
        skills = list(self._skills.values())
        if enabled_only:
            skills = [s for s in skills if s.enabled]
        return skills

    def discover_and_load(
        self,
        workspace: Path | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> int:
        """Auto-discover skills and optionally register their tools.

        Args:
            workspace: Project root to search for project-level skills.
            tool_registry: If provided, skill tools are registered here.

        Returns:
            Number of skills loaded.
        """
        loader = SkillLoader()
        if workspace:
            loader.add_search_path(workspace / ".forge" / "skills")
        loader.add_search_path(Path.home() / ".forge" / "skills")

        skills = loader.discover()
        for skill in skills:
            self.register(skill)

            # Load Python tools if available
            if skill.source_path:
                skill_dir = Path(skill.source_path).parent
                try:
                    _, py_tools = loader.load_skill(skill_dir)
                    if py_tools:
                        self._python_tools[skill.name] = py_tools
                except Exception:
                    pass

        # Register tools if a registry was provided
        if tool_registry:
            self.register_tools(tool_registry)

        return len(skills)

    def register_tools(self, tool_registry: ToolRegistry) -> int:
        """Register all skill tools into the given ToolRegistry.

        Returns the number of tools registered.
        """
        count = 0
        for skill in self._skills.values():
            if not skill.enabled:
                continue

            # Declarative tools (from YAML command templates)
            for skill_tool in skill.tools:
                if skill_tool.type == "declarative" and skill_tool.command:
                    tool = DeclarativeTool(skill_tool)
                    tool_registry.register(tool)
                    count += 1

            # Python tools (from tools.py)
            for py_tool in self._python_tools.get(skill.name, []):
                tool_registry.register(py_tool)
                count += 1

        return count

    def build_system_addon(self) -> str:
        """Build a combined system prompt addition from all enabled skills."""
        parts: list[str] = []
        for skill in self._skills.values():
            if skill.enabled:
                parts.append(skill.to_context_block())

        if not parts:
            return ""

        return "# Loaded Skills\n\n" + "\n\n---\n\n".join(parts)

    def get_all_tool_names(self) -> list[str]:
        """Get all tool names from all enabled skills."""
        names: list[str] = []
        for skill in self._skills.values():
            if skill.enabled:
                names.extend(skill.tool_names)
        return names
