"""Skill loader — discover and load skill packages from directories.

Search paths (in order of priority):
1. Project-level: <workspace>/.forge/skills/
2. User-level:    ~/.forge/skills/

Each skill directory must contain a skill.yaml file.
Optional files:
- prompt.md      — system prompt template (alternative to prompts in YAML)
- tools.py       — Python-based tool implementations
- config.yaml    — Default configuration overrides

The loader scans all directories, parses skill.yaml files,
and returns SkillDefinition objects ready for registration.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import yaml  # from PyYAML, already a transitive dep of most Python projects

from .definition import SkillDefinition, SkillTool


# ---------------------------------------------------------------------------
# YAML parsing
# ---------------------------------------------------------------------------

def _parse_skill_yaml(yaml_path: Path) -> SkillDefinition:
    """Parse a skill.yaml file into a SkillDefinition."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # Parse tools
    tools = []
    for tool_data in data.get("tools", []):
        tools.append(SkillTool(
            name=tool_data["name"],
            description=tool_data.get("description", ""),
            parameters=tool_data.get("parameters", {"type": "object", "properties": {}}),
            type=tool_data.get("type", "declarative"),
            python_module=tool_data.get("python_module", ""),
            command=tool_data.get("command", ""),
        ))

    # Parse prompts — check for both inline and file-based
    prompts = data.get("prompts", {})
    skill_dir = yaml_path.parent

    # Load prompt.md if it exists (overrides inline system_addon)
    prompt_md = skill_dir / "prompt.md"
    if prompt_md.exists():
        prompts["system_addon"] = prompt_md.read_text(encoding="utf-8")

    return SkillDefinition(
        name=data.get("name", yaml_path.parent.name),
        version=data.get("version", "0.1.0"),
        description=data.get("description", ""),
        author=data.get("author", ""),
        tags=data.get("tags", []),
        tools=tools,
        prompts=prompts,
        config=data.get("config", {}),
        source_path=str(yaml_path),
        enabled=data.get("enabled", True),
    )


# ---------------------------------------------------------------------------
# Python tool loader
# ---------------------------------------------------------------------------

def _load_python_tools(skill: SkillDefinition, skill_dir: Path) -> list[Any]:
    """Load Python-based tool classes from a skill's tools.py file.

    The tools.py file should export BaseTool subclasses.
    Convention: any class ending in "Tool" or inheriting from BaseTool
    is automatically registered.
    """
    tools_py = skill_dir / "tools.py"
    if not tools_py.exists():
        return []

    # Dynamic import
    module_name = f"forge_skill_{skill.name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, tools_py)
    if spec is None or spec.loader is None:
        return []

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        return []

    # Find all BaseTool subclasses in the module
    from ..tools.base import BaseTool

    tools = []
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if (isinstance(attr, type)
                and issubclass(attr, BaseTool)
                and attr is not BaseTool):
            try:
                tools.append(attr())
            except Exception:
                continue

    return tools


# ---------------------------------------------------------------------------
# Skill Loader
# ---------------------------------------------------------------------------

class SkillLoader:
    """Discover and load skills from filesystem directories.

    Usage:
        loader = SkillLoader()
        loader.add_search_path(Path(".forge/skills"))
        loader.add_search_path(Path.home() / ".forge" / "skills")

        skills = loader.discover()
        for skill in skills:
            print(f"Found: {skill.name} v{skill.version}")
    """

    def __init__(self) -> None:
        self._search_paths: list[Path] = []

    def add_search_path(self, path: Path) -> None:
        """Add a directory to search for skills."""
        if path.is_dir() and path not in self._search_paths:
            self._search_paths.append(path)

    def discover(self) -> list[SkillDefinition]:
        """Scan all search paths and return discovered skills."""
        skills: list[SkillDefinition] = []
        seen_names: set[str] = set()

        for search_path in self._search_paths:
            if not search_path.is_dir():
                continue

            for entry in sorted(search_path.iterdir()):
                if not entry.is_dir():
                    continue

                yaml_path = entry / "skill.yaml"
                if not yaml_path.exists():
                    # Also check skill.yml
                    yaml_path = entry / "skill.yml"
                    if not yaml_path.exists():
                        continue

                try:
                    skill = _parse_skill_yaml(yaml_path)
                    # Deduplicate: first found wins (project-level > user-level)
                    if skill.name not in seen_names:
                        skills.append(skill)
                        seen_names.add(skill.name)
                except Exception:
                    # Skip malformed skills silently
                    continue

        return skills

    def load_skill(self, skill_dir: Path) -> tuple[SkillDefinition, list[Any]]:
        """Load a single skill and its Python tools.

        Returns:
            (SkillDefinition, list of BaseTool instances from tools.py)
        """
        yaml_path = skill_dir / "skill.yaml"
        if not yaml_path.exists():
            yaml_path = skill_dir / "skill.yml"

        if not yaml_path.exists():
            raise FileNotFoundError(f"No skill.yaml found in {skill_dir}")

        skill = _parse_skill_yaml(yaml_path)
        python_tools = _load_python_tools(skill, skill_dir)

        return skill, python_tools

    @staticmethod
    def auto_discover(workspace: Path | None = None) -> list[SkillDefinition]:
        """Convenience method: auto-discover skills from standard paths.

        Checks:
        1. <workspace>/.forge/skills/ (if workspace provided)
        2. ~/.forge/skills/
        """
        loader = SkillLoader()

        if workspace:
            loader.add_search_path(workspace / ".forge" / "skills")

        loader.add_search_path(Path.home() / ".forge" / "skills")

        return loader.discover()
