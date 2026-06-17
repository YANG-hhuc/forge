"""Context engineering — decide what information goes into the LLM's context window.

This is the #1 differentiator between a toy agent and a production agent.
The ContextManager builds a "repo map" and selects the most relevant files
for any given task, respecting a token budget.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# File metadata for the repo map
# ---------------------------------------------------------------------------

@dataclass
class FileEntry:
    """Metadata about a single file in the workspace."""

    path: str
    size: int
    lines: int
    language: str
    summary: str = ""  # one-line description, filled by scanning


# ---------------------------------------------------------------------------
# Repo map: a lightweight index of the workspace
# ---------------------------------------------------------------------------

@dataclass
class RepoMap:
    """Lightweight workspace index — the 'table of contents' for the agent."""

    root: Path
    files: list[FileEntry] = field(default_factory=list)
    total_files: int = 0
    total_lines: int = 0

    def summary_text(self) -> str:
        """Generate a compact text summary for the system prompt."""
        lines = [f"Project root: {self.root}", f"Files: {self.total_files}, Lines: {self.total_lines}", ""]
        by_lang: dict[str, list[FileEntry]] = {}
        for f in self.files:
            by_lang.setdefault(f.language, []).append(f)

        for lang, entries in sorted(by_lang.items(), key=lambda x: -len(x[1])):
            lines.append(f"[{lang}] ({len(entries)} files)")
            for entry in entries[:20]:  # cap per language
                lines.append(f"  {entry.path} ({entry.lines}L)")

        return "\n".join(lines)

    def file_tree_text(self) -> str:
        """Generate a tree-style file listing."""
        lines: list[str] = []
        for entry in self.files:
            prefix = "  " * entry.path.count("/")
            lines.append(f"{prefix}{Path(entry.path).name} ({entry.lines}L)")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

# Rough token estimate: 1 token ≈ 4 chars for code
CHARS_PER_TOKEN = 4

# Priority boost for files likely to be important
IMPORTANT_FILES = {
    "README", "CHANGELOG", "CONTRIBUTING", "pyproject.toml", "setup.py",
    "package.json", "Cargo.toml", "go.mod", "Makefile", "Dockerfile",
}

ENTRY_POINT_PATTERNS = {"main.py", "app.py", "index.py", "index.ts", "cli.py", "server.py"}


class ContextManager:
    """Manages what goes into the LLM's context window.

    Two responsibilities:
    1. Build and cache a repo map (workspace index)
    2. For any task, select the most relevant files within a token budget
    """

    def __init__(self, workspace: Path, max_context_tokens: int = 8000) -> None:
        self.workspace = workspace
        self.max_context_tokens = max_context_tokens
        self._repo_map: RepoMap | None = None

    @property
    def repo_map(self) -> RepoMap:
        if self._repo_map is None:
            self._repo_map = self._build_repo_map()
        return self._repo_map

    def refresh(self) -> RepoMap:
        """Force-rebuild the repo map."""
        self._repo_map = self._build_repo_map()
        return self._repo_map

    def build_system_context(self, task: str) -> str:
        """Build the system-prompt context block for a given task.

        This is the core of context engineering:
        1. Always include the repo map summary
        2. Heuristically select relevant files based on the task description
        3. Respect the token budget
        """
        parts: list[str] = []

        # Part 1: Repo map (always included, ~200-500 tokens)
        repo_summary = self.repo_map.summary_text()
        parts.append(f"## Project Structure\n{repo_summary}")

        # Part 2: Relevant file contents
        selected = self.select_relevant_files(task)
        remaining_tokens = self.max_context_tokens - len(repo_summary) // CHARS_PER_TOKEN

        for entry in selected:
            content = self._read_file(entry.path)
            if content is None:
                continue
            estimated_tokens = len(content) // CHARS_PER_TOKEN
            if estimated_tokens > remaining_tokens:
                # Include a truncated version
                truncated = content[: remaining_tokens * CHARS_PER_TOKEN]
                parts.append(f"## File: {entry.path} (truncated)\n```\n{truncated}\n... (truncated)\n```")
                break
            parts.append(f"## File: {entry.path}\n```\n{content}\n```")
            remaining_tokens -= estimated_tokens

        return "\n\n".join(parts)

    def select_relevant_files(self, task: str) -> list[FileEntry]:
        """Score and rank files by relevance to the task.

        Uses a simple but effective heuristic:
        - Keyword matching between task and file path/content
        - Priority boost for entry-point files and config files
        - Size penalty for very large files
        """
        scored: list[tuple[float, FileEntry]] = []
        task_lower = task.lower()
        task_words = set(task_lower.split()) - {"the", "a", "an", "in", "of", "to", "for", "and", "or"}

        for entry in self.repo_map.files:
            score = 0.0
            path_lower = entry.path.lower()

            # Keyword match in path
            for word in task_words:
                if word in path_lower:
                    score += 3.0

            # Entry-point boost
            filename = Path(entry.path).name
            if filename in ENTRY_POINT_PATTERNS:
                score += 2.0

            # Important file boost
            stem = Path(entry.path).stem
            if stem in IMPORTANT_FILES or filename in IMPORTANT_FILES:
                score += 1.5

            # Size penalty (prefer smaller, more focused files)
            if entry.lines > 500:
                score -= 0.5

            # Language preference for coding tasks
            if entry.language in {"Python", "TypeScript", "JavaScript"}:
                score += 0.3

            # Quick content scan for keyword presence
            if score > 0 or len(task_words) <= 2:
                content_preview = self._read_file_head(entry.path, max_lines=20)
                if content_preview:
                    for word in task_words:
                        if word in content_preview.lower():
                            score += 1.0

            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda x: -x[0])
        return [entry for _, entry in scored]

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _build_repo_map(self) -> RepoMap:
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache",
                     ".ruff_cache", ".pytest_cache", "dist", "build", ".eggs", "__pypackages__"}
        skip_exts = {".pyc", ".pyo", ".so", ".dll", ".exe", ".png", ".jpg", ".jpeg",
                     ".gif", ".zip", ".tar", ".gz", ".whl", ".ico", ".woff", ".woff2", ".ttf", ".eot"}

        ext_to_lang = {
            ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript",
            ".jsx": "JavaScript", ".go": "Go", ".rs": "Rust", ".java": "Java",
            ".kt": "Kotlin", ".rb": "Ruby", ".cpp": "C++", ".c": "C", ".h": "C/C++",
            ".cs": "C#", ".swift": "Swift", ".toml": "TOML", ".yaml": "YAML",
            ".yml": "YAML", ".json": "JSON", ".md": "Markdown", ".sql": "SQL",
            ".sh": "Shell", ".bash": "Shell", ".html": "HTML", ".css": "CSS",
            ".scss": "SCSS",
        }

        files: list[FileEntry] = []
        for path in self.workspace.rglob("*"):
            if any(skip in path.parts for skip in skip_dirs):
                continue
            if path.suffix in skip_exts or not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                line_count = content.count("\n") + 1
                rel = str(path.relative_to(self.workspace))
                lang = ext_to_lang.get(path.suffix, path.suffix.lstrip(".").upper() or "Unknown")
                files.append(FileEntry(
                    path=rel,
                    size=path.stat().st_size,
                    lines=line_count,
                    language=lang,
                    summary=content.split("\n")[0][:80] if content else "",
                ))
            except (OSError, ValueError):
                continue

        return RepoMap(
            root=self.workspace,
            files=files,
            total_files=len(files),
            total_lines=sum(f.lines for f in files),
        )

    def _read_file(self, rel_path: str) -> str | None:
        full = self.workspace / rel_path
        try:
            return full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None

    def _read_file_head(self, rel_path: str, max_lines: int = 20) -> str | None:
        full = self.workspace / rel_path
        try:
            lines = full.read_text(encoding="utf-8", errors="ignore").splitlines()
            return "\n".join(lines[:max_lines])
        except OSError:
            return None
