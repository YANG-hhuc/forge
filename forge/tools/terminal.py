"""Terminal execution tool — run shell commands in a sandboxed environment."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .base import BaseTool


class RunCommandTool(BaseTool):
    """Execute a shell command and return the output."""

    def __init__(
        self,
        workspace: Path | None = None,
        timeout: int = 30,
        blocked_commands: list[str] | None = None,
    ) -> None:
        self.workspace = workspace or Path.cwd()
        self.timeout = timeout
        self.blocked = set(blocked_commands or ["rm -rf /", "mkfs", "dd if="])

    @property
    def name(self) -> str:
        return "run_command"

    @property
    def description(self) -> str:
        return "Execute a shell command and return stdout/stderr. Use this to run tests, install packages, check git status, etc."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": f"Timeout in seconds. Default: {self.timeout}",
                },
            },
            "required": ["command"],
        }

    def execute(self, *, command: str, timeout: int | None = None, **kw: Any) -> str:
        # Basic safety check
        for blocked in self.blocked:
            if blocked in command:
                return f"Error: Command blocked for safety. Contains '{blocked}'"

        actual_timeout = timeout or self.timeout
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=str(self.workspace),
                timeout=actual_timeout,
            )
            output_parts: list[str] = []
            if result.stdout:
                output_parts.append(result.stdout[-3000:])  # truncate long output
            if result.stderr:
                output_parts.append(f"[stderr]\n{result.stderr[-2000:]}")
            output = "\n".join(output_parts) if output_parts else "(no output)"
            exit_info = f"\n[exit code: {result.returncode}]"
            return output + exit_info
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {actual_timeout}s"
        except Exception as e:
            return f"Error executing command: {e}"
