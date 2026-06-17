"""File operation tools — read, write, and edit files within the workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseTool


class ReadFileTool(BaseTool):
    """Read the contents of a file."""

    def __init__(self, workspace: Path | None = None, max_lines: int = 500) -> None:
        self.workspace = workspace or Path.cwd()
        self.max_lines = max_lines

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read the contents of a file. Returns the file content with line numbers. Use this to understand existing code before making changes."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to workspace root",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-indexed). Default: 1",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Line number to stop reading at (inclusive). Default: end of file",
                },
            },
            "required": ["path"],
        }

    def execute(self, *, path: str, start_line: int = 1, end_line: int | None = None, **kw: Any) -> str:
        file_path = self.workspace / path
        if not file_path.exists():
            return f"Error: File '{path}' does not exist."
        if not file_path.is_file():
            return f"Error: '{path}' is not a file."
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            total = len(lines)
            start = max(1, start_line)
            end = min(end_line or total, total)
            selected = lines[start - 1 : end]
            if len(selected) > self.max_lines:
                selected = selected[: self.max_lines]
                end = start + self.max_lines - 1
            numbered = [f"{i:>4} | {line}" for i, line in zip(range(start, end + 1), selected)]
            header = f"File: {path} (lines {start}-{end} of {total})"
            return header + "\n" + "\n".join(numbered)
        except Exception as e:
            return f"Error reading '{path}': {e}"


class WriteFileTool(BaseTool):
    """Create or overwrite a file with the given content."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = workspace or Path.cwd()

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Use this to create new files or make edits."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to workspace root",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
            "required": ["path", "content"],
        }

    def execute(self, *, path: str, content: str, **kw: Any) -> str:
        file_path = self.workspace / path
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            line_count = content.count("\n") + 1
            return f"Successfully wrote {line_count} lines to '{path}'"
        except Exception as e:
            return f"Error writing '{path}': {e}"


class ListFilesTool(BaseTool):
    """List files and directories in the workspace."""

    def __init__(self, workspace: Path | None = None, max_depth: int = 3) -> None:
        self.workspace = workspace or Path.cwd()
        self.max_depth = max_depth

    @property
    def name(self) -> str:
        return "list_files"

    @property
    def description(self) -> str:
        return "List files and directories. Returns a tree view of the project structure. Use this first to understand the codebase layout."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path to list. Default: workspace root",
                },
                "max_depth": {
                    "type": "integer",
                    "description": f"Maximum depth to traverse. Default: {self.max_depth}",
                },
            },
            "required": [],
        }

    def execute(self, *, path: str = ".", max_depth: int | None = None, **kw: Any) -> str:
        target = self.workspace / path
        depth = max_depth or self.max_depth
        if not target.exists():
            return f"Error: Path '{path}' does not exist."
        if not target.is_dir():
            return f"Error: '{path}' is not a directory."

        # Skip common noise directories
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build", ".eggs", "*.egg-info"}

        lines: list[str] = []

        def _walk(dir_path: Path, prefix: str = "", current_depth: int = 0) -> None:
            if current_depth >= depth:
                return
            try:
                entries = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name))
            except PermissionError:
                return

            for i, entry in enumerate(entries):
                is_last = i == len(entries) - 1
                connector = "└── " if is_last else "├── "
                child_prefix = "    " if is_last else "│   "

                if entry.is_dir():
                    if entry.name in skip_dirs or entry.name.startswith("."):
                        continue
                    lines.append(f"{prefix}{connector}{entry.name}/")
                    _walk(entry, prefix + child_prefix, current_depth + 1)
                else:
                    size = entry.stat().st_size
                    size_str = f" ({_fmt_size(size)})" if size > 0 else ""
                    lines.append(f"{prefix}{connector}{entry.name}{size_str}")

        lines.append(f"{path}/")
        _walk(target)
        return "\n".join(lines)


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"
