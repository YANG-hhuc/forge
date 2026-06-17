"""Code search tool — search for patterns across the codebase."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import BaseTool


class SearchCodeTool(BaseTool):
    """Search for text patterns across files in the workspace."""

    def __init__(self, workspace: Path | None = None, max_results: int = 50) -> None:
        self.workspace = workspace or Path.cwd()
        self.max_results = max_results

    @property
    def name(self) -> str:
        return "search_code"

    @property
    def description(self) -> str:
        return "Search for a text pattern (regex supported) across files in the workspace. Returns matching lines with file paths and line numbers."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "The text or regex pattern to search for",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Glob pattern to filter files (e.g. '*.py', '*.ts'). Default: all files",
                },
            },
            "required": ["pattern"],
        }

    def execute(self, *, pattern: str, file_pattern: str = "*", **kw: Any) -> str:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        # Skip binary/noise directories
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build"}
        skip_exts = {".pyc", ".pyo", ".so", ".dll", ".exe", ".png", ".jpg", ".jpeg", ".gif", ".zip", ".tar", ".gz", ".whl"}

        matches: list[str] = []
        files_searched = 0

        for path in self.workspace.rglob(file_pattern):
            if any(skip in path.parts for skip in skip_dirs):
                continue
            if path.suffix in skip_exts or not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                files_searched += 1
                for i, line in enumerate(content.splitlines(), 1):
                    if regex.search(line):
                        rel = path.relative_to(self.workspace)
                        matches.append(f"{rel}:{i}: {line.strip()}")
                        if len(matches) >= self.max_results:
                            return "\n".join(matches) + f"\n... (truncated, {self.max_results} results max, searched {files_searched} files)"
            except (OSError, UnicodeDecodeError):
                continue

        if not matches:
            return f"No matches found for '{pattern}' (searched {files_searched} files)"
        return "\n".join(matches) + f"\n--- {len(matches)} match(es) in {files_searched} files ---"
