"""Tool base class and registry.

The tool system follows the MCP (Model Context Protocol) philosophy:
- Each tool has a JSON schema describing its parameters
- Tools are registered centrally and discoverable by name
- Tool execution is sandboxed (timeout, working directory constraint)
"""

from __future__ import annotations

import json
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Tool definition (MCP-compatible schema)
# ---------------------------------------------------------------------------

@dataclass
class ToolDefinition:
    """MCP-compatible tool definition.

    This is what gets serialized into the LLM's `tools` parameter.
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the parameters

    def to_api_format(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------------
# Abstract base tool
# ---------------------------------------------------------------------------

class BaseTool(ABC):
    """Abstract base class for all Forge tools.

    Subclass this and implement:
      - name (str property)
      - description (str property)
      - parameters_schema (dict property)
      - execute(**kwargs) -> str
    """

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @property
    @abstractmethod
    def parameters_schema(self) -> dict[str, Any]:
        ...

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters_schema,
        )

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """Execute the tool and return the result as a string."""
        ...

    def __repr__(self) -> str:
        return f"Tool({self.name})"


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Central registry for all available tools.

    Agents query the registry to build their tool list;
    the orchestrator uses it to dispatch tool calls.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return [t.definition for t in self._tools.values()]

    def get_api_format(self) -> list[dict[str, Any]]:
        """Return tools in OpenAI function-calling format."""
        return [t.definition.to_api_format() for t in self._tools.values()]

    def execute(self, name: str, kwargs: dict[str, Any]) -> str:
        """Execute a tool by name. Raises KeyError if not found."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: Tool '{name}' not found. Available: {list(self._tools.keys())}"
        try:
            return tool.execute(**kwargs)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __repr__(self) -> str:
        return f"ToolRegistry({list(self._tools.keys())})"
