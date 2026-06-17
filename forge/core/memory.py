"""Three-layer memory system for persistent agent intelligence.

Architecture:

    ┌──────────────────────────────────────────────────┐
    │                  Working Memory                   │  ← 当前任务的上下文
    │   (task context, current file, recent actions)   │
    ├──────────────────────────────────────────────────┤
    │                 Short-term Memory                 │  ← 本次会话的对话历史
    │   (conversation history, tool call logs)          │
    ├──────────────────────────────────────────────────┤
    │                 Long-term Memory                  │  ← 跨会话的持久知识
    │   (project conventions, user preferences,         │
    │    learned patterns — like CLAUDE.md)             │
    └──────────────────────────────────────────────────┘

This is the same pattern used by Claude Code (CLAUDE.md + conversation context),
Cursor (.cursorrules), and ZCode (Zread knowledge base).

Key design decisions:
- Working memory is rebuilt each run from context manager output
- Short-term memory lives in the agent's message list but is snapshot-able
- Long-term memory persists across sessions via the Storage layer (SQLite)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Memory entry types
# ---------------------------------------------------------------------------

class MemoryScope(str, Enum):
    """Scope of a memory entry — determines its lifecycle."""

    WORKING = "working"       # Current task only, discarded after run
    SHORT_TERM = "short_term" # Current session, persisted to DB on session end
    LONG_TERM = "long_term"   # Cross-session, persisted to DB immediately


class MemoryType(str, Enum):
    """Kind of content stored in memory."""

    FACT = "fact"             # E.g. "This project uses Poetry for dependency management"
    PREFERENCE = "preference" # E.g. "User prefers type hints on all function signatures"
    PATTERN = "pattern"       # E.g. "In this codebase, services are in src/services/"
    CONVENTION = "convention" # E.g. "Commit messages follow Conventional Commits"
    ERROR_LESSON = "error_lesson"  # E.g. "Don't use os.path, use pathlib here"
    CONTEXT = "context"       # Working context: current file, recent action


@dataclass
class MemoryEntry:
    """A single piece of knowledge in the agent's memory."""

    key: str
    content: str
    scope: MemoryScope
    memory_type: MemoryType
    source: str = ""           # Where did this come from? ("user", "agent", "tool", "file")
    confidence: float = 1.0    # 0.0-1.0, how confident are we in this memory
    created_at: float = 0.0    # Unix timestamp
    updated_at: float = 0.0    # Unix timestamp
    access_count: int = 0      # How many times this memory was retrieved
    metadata: dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        """Mark this memory as accessed (for LRU-like eviction)."""
        self.access_count += 1
        self.updated_at = time.time()


# ---------------------------------------------------------------------------
# Working Memory — task-scoped context
# ---------------------------------------------------------------------------

class WorkingMemory:
    """Ephemeral memory for the current task.

    Holds: current task description, active files, recent tool results.
    Rebuilt from ContextManager at the start of each agent run.
    Discarded when the agent finishes a task.
    """

    def __init__(self, max_entries: int = 50) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        self.max_entries = max_entries

    def set(self, key: str, content: str, source: str = "context") -> None:
        now = time.time()
        self._entries[key] = MemoryEntry(
            key=key,
            content=content,
            scope=MemoryScope.WORKING,
            memory_type=MemoryType.CONTEXT,
            source=source,
            created_at=now,
            updated_at=now,
        )
        # Evict oldest if over limit
        if len(self._entries) > self.max_entries:
            oldest_key = min(self._entries, key=lambda k: self._entries[k].updated_at)
            del self._entries[oldest_key]

    def get(self, key: str) -> str | None:
        entry = self._entries.get(key)
        if entry:
            entry.touch()
            return entry.content
        return None

    def search(self, query: str, limit: int = 5) -> list[MemoryEntry]:
        """Simple keyword search over working memory."""
        query_lower = query.lower()
        results = []
        for entry in self._entries.values():
            if query_lower in entry.content.lower() or query_lower in entry.key.lower():
                entry.touch()
                results.append(entry)
        results.sort(key=lambda e: -e.access_count)
        return results[:limit]

    def all_entries(self) -> list[MemoryEntry]:
        return list(self._entries.values())

    def clear(self) -> None:
        self._entries.clear()

    def to_context_block(self) -> str:
        """Format working memory as a context block for the system prompt."""
        if not self._entries:
            return ""
        lines = ["## Working Memory (current task)"]
        for entry in sorted(self._entries.values(), key=lambda e: e.key):
            lines.append(f"- **{entry.key}**: {entry.content}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Long-term Memory — cross-session knowledge base
# ---------------------------------------------------------------------------

class LongTermMemory:
    """Persistent knowledge base that survives across sessions.

    This is the "brain" of the agent — it stores:
    - Project conventions (like .cursorrules / CLAUDE.md)
    - User preferences
    - Learned patterns from past interactions
    - Error lessons (what went wrong and how it was fixed)

    Backed by the Storage layer (SQLite). If no storage is provided,
    falls back to in-memory only (for testing).
    """

    def __init__(self, storage: Any = None) -> None:
        """Initialize with optional storage backend.

        Args:
            storage: A Storage instance (forge.core.storage.Storage).
                     If None, memories are kept in memory only.
        """
        self._storage = storage
        self._cache: dict[str, MemoryEntry] = {}

    def remember(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        source: str = "agent",
        confidence: float = 1.0,
    ) -> None:
        """Store a piece of knowledge for future sessions."""
        now = time.time()
        entry = MemoryEntry(
            key=key,
            content=content,
            scope=MemoryScope.LONG_TERM,
            memory_type=memory_type,
            source=source,
            confidence=confidence,
            created_at=now,
            updated_at=now,
        )

        self._cache[key] = entry

        if self._storage:
            self._storage.save_memory(entry)

    def recall(self, key: str) -> MemoryEntry | None:
        """Retrieve a specific memory by key."""
        # Check cache first
        if key in self._cache:
            self._cache[key].touch()
            return self._cache[key]

        # Fall back to storage
        if self._storage:
            entry = self._storage.load_memory(key)
            if entry:
                self._cache[key] = entry
                entry.touch()
                return entry

        return None

    def search(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        """Search long-term memory by keyword.

        Searches both cache and storage, deduplicates results.
        """
        query_lower = query.lower()
        results: dict[str, MemoryEntry] = {}

        # Search cache
        for entry in self._cache.values():
            if (query_lower in entry.content.lower()
                    or query_lower in entry.key.lower()
                    or query_lower in entry.memory_type.value):
                entry.touch()
                results[entry.key] = entry

        # Search storage (if available and not already found)
        if self._storage:
            for entry in self._storage.search_memories(query, limit=limit * 2):
                if entry.key not in results:
                    results[entry.key] = entry

        ranked = sorted(
            results.values(),
            key=lambda e: (e.confidence * e.access_count, e.updated_at),
            reverse=True,
        )
        return ranked[:limit]

    def recall_by_type(self, memory_type: MemoryType) -> list[MemoryEntry]:
        """Retrieve all memories of a specific type."""
        results = [e for e in self._cache.values() if e.memory_type == memory_type]
        if self._storage:
            for entry in self._storage.search_memories_by_type(memory_type):
                if entry.key not in {e.key for e in results}:
                    results.append(entry)
        return results

    def forget(self, key: str) -> bool:
        """Delete a memory entry. Returns True if it existed."""
        existed = key in self._cache
        self._cache.pop(key, None)
        if self._storage:
            self._storage.delete_memory(key)
        return existed

    def to_context_block(self, task: str = "") -> str:
        """Format the most relevant long-term memories for the system prompt.

        Uses the task description to find relevant memories.
        """
        # Always include conventions and preferences
        always_include: list[MemoryEntry] = []
        task_relevant: list[MemoryEntry] = []

        for entry in self._cache.values():
            if entry.memory_type in (MemoryType.CONVENTION, MemoryType.PREFERENCE):
                always_include.append(entry)
            elif task and (task.lower() in entry.content.lower()
                           or task.lower() in entry.key.lower()):
                task_relevant.append(entry)

        if self._storage and task:
            for entry in self._storage.search_memories(task, limit=5):
                if entry.key not in {e.key for e in always_include + task_relevant}:
                    task_relevant.append(entry)

        if not always_include and not task_relevant:
            return ""

        lines = ["## Long-term Memory (project knowledge)"]

        if always_include:
            lines.append("\n### Conventions & Preferences")
            for entry in sorted(always_include, key=lambda e: e.key):
                lines.append(f"- **{entry.key}**: {entry.content}")

        if task_relevant:
            lines.append("\n### Relevant Past Experience")
            for entry in sorted(task_relevant, key=lambda e: -e.confidence)[:5]:
                lines.append(f"- **{entry.key}**: {entry.content} (confidence: {entry.confidence:.0%})")

        return "\n".join(lines)

    def load_from_project_file(self, content: str, filename: str = "FORGE.md") -> int:
        """Load memories from a project-level memory file (like CLAUDE.md).

        Format:
            # Category
            - key: value
            - another_key: another value

        Returns the number of entries loaded.
        """
        count = 0
        current_type = MemoryType.CONVENTION

        type_mapping = {
            "convention": MemoryType.CONVENTION,
            "preferences": MemoryType.PREFERENCE,
            "preference": MemoryType.PREFERENCE,
            "patterns": MemoryType.PATTERN,
            "pattern": MemoryType.PATTERN,
            "lessons": MemoryType.ERROR_LESSON,
            "lesson": MemoryType.ERROR_LESSON,
            "facts": MemoryType.FACT,
            "fact": MemoryType.FACT,
        }

        for line in content.splitlines():
            line = line.strip()

            # Detect category headers
            if line.startswith("#"):
                header = line.lstrip("#").strip().lower()
                current_type = type_mapping.get(header, MemoryType.CONVENTION)
                continue

            # Parse key-value entries
            if line.startswith("- ") and ":" in line:
                body = line[2:]  # Remove "- "
                key, _, value = body.partition(":")
                key = key.strip()
                value = value.strip()
                if key and value:
                    self.remember(
                        key=f"{filename}:{key}",
                        content=value,
                        memory_type=current_type,
                        source=f"file:{filename}",
                        confidence=0.9,
                    )
                    count += 1

        return count


# ---------------------------------------------------------------------------
# Memory Manager — facade for all three layers
# ---------------------------------------------------------------------------

class MemoryManager:
    """Unified interface to the three-layer memory system.

    Usage:
        mm = MemoryManager(storage=storage)
        mm.working.set("current_file", "forge/core/agent.py")
        mm.long_term.remember("style", "Use Ruff for linting", MemoryType.CONVENTION)

        # Build full context for the agent's system prompt
        context = mm.build_context(task="Fix the bug in agent.py")
    """

    def __init__(self, storage: Any = None) -> None:
        self.working = WorkingMemory()
        self.long_term = LongTermMemory(storage=storage)
        self._storage = storage

    def build_context(self, task: str = "") -> str:
        """Build a combined context block from all memory layers.

        This is what gets injected into the agent's system prompt.
        """
        parts: list[str] = []

        # Long-term first (conventions and project knowledge)
        lt_block = self.long_term.to_context_block(task)
        if lt_block:
            parts.append(lt_block)

        # Working memory (current task context)
        wm_block = self.working.to_context_block()
        if wm_block:
            parts.append(wm_block)

        return "\n\n".join(parts)

    def save_session_insights(self, task: str, result: str, trace_success: bool) -> None:
        """After a task completes, extract and save any learnable insights.

        This is where the agent "learns" from experience:
        - If a task failed, save an error lesson
        - If a pattern was discovered, save it as a pattern
        - Always increment access counts on used memories
        """
        if not trace_success:
            self.long_term.remember(
                key=f"failed:{task[:50]}",
                content=f"Task failed: {task[:200]}. Result: {result[:300]}",
                memory_type=MemoryType.ERROR_LESSON,
                source="agent",
                confidence=0.7,
            )
