"""Skill definition — the data model for a skill package.

A SkillDefinition is the "manifest" of a skill. It describes:
- Who made it and what it does
- What tools it adds to the agent
- What prompt templates it injects
- What configuration it accepts

Skills are the dynamic extension mechanism for Forge agents.
Think of them as "plugins" that can be loaded at runtime without
modifying the core agent code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SkillTool:
    """A tool provided by a skill.

    Instead of requiring a Python class, skill tools can be defined
    declaratively via YAML. The skill loader will create BaseTool
    instances from these definitions.

    For simple tools (shell commands, API calls), declarative is enough.
    For complex tools, a Python file can be specified.
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    type: str = "declarative"   # "declarative" or "python"
    python_module: str = ""     # For type="python", the module path
    command: str = ""           # For declarative shell-command tools


@dataclass
class SkillDefinition:
    """Complete definition of a skill — loaded from skill.yaml.

    Example skill.yaml:

        name: git-workflow
        version: "1.0.0"
        description: "Git workflow automation — commit, branch, PR"
        author: "forge-community"
        tags: ["git", "version-control", "workflow"]

        tools:
          - name: git_status
            description: "Show working tree status"
            parameters:
              type: object
              properties:
                short:
                  type: boolean
                  description: "Use short format"

          - name: git_commit
            description: "Create a commit with a message"
            parameters:
              type: object
              properties:
                message:
                  type: string
                  description: "Commit message"
              required: ["message"]
            command: "git commit -m '{message}'"

        prompts:
          system_addon: |
            When working with git:
            - Always use conventional commits format
            - Check status before committing
            - Never force push to main

        config:
          default_branch: "main"
          commit_style: "conventional"
    """

    # --- Identity ---
    name: str
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    tags: list[str] = field(default_factory=list)

    # --- Capabilities ---
    tools: list[SkillTool] = field(default_factory=list)
    prompts: dict[str, str] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    # --- Source info ---
    source_path: str = ""       # Where this skill was loaded from
    enabled: bool = True

    def to_context_block(self) -> str:
        """Format this skill's contribution to the agent's system prompt."""
        parts: list[str] = []

        parts.append(f"## Skill: {self.name} (v{self.version})")
        parts.append(f"Description: {self.description}")

        if self.prompts.get("system_addon"):
            parts.append(f"\n{self.prompts['system_addon']}")

        if self.tools:
            parts.append("\nAvailable skill tools:")
            for tool in self.tools:
                parts.append(f"  - {tool.name}: {tool.description}")

        return "\n".join(parts)

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]
