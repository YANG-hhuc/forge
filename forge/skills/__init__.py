"""Skills system — dynamically extend agent capabilities at runtime.

A "Skill" in Forge is a self-contained capability package that bundles:
1. Metadata (name, description, version)
2. Prompt templates (system/user prompt additions)
3. Tool definitions (new tools this skill provides)
4. Configuration (default parameters)

This is inspired by:
- Claude Code's custom instructions + MCP tool servers
- Cursor's .cursorrules + extensions
- ZCode's Zread knowledge bases

Skills are loaded from:
1. Built-in skills directory (forge/skills/builtin/)
2. Project-level skills (./forge-skills/)
3. User-level skills (~/.forge/skills/)

Each skill is defined by a skill.yaml + optional Python files for tools.
"""

from .loader import SkillLoader
from .definition import SkillDefinition, SkillTool
from .registry import SkillRegistry

__all__ = ["SkillDefinition", "SkillTool", "SkillLoader", "SkillRegistry"]
