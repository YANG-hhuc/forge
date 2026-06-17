"""SQLite-backed storage for persistence across sessions.

What gets persisted:
1. Conversations — full message history per session
2. Execution traces — step-by-step records of agent runs
3. Tool call logs — every tool invocation with input/output
4. Long-term memories — key-value knowledge base

Design principles:
- Zero-config: SQLite file lives in ~/.forge/storage.db by default
- Schema migration: auto-creates tables on first use
- Async-safe: uses WAL mode for concurrent reads
- Queryable: rich query methods for analytics and debugging
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator

from .memory import MemoryEntry, MemoryScope, MemoryType
from .types import AgentState, ExecutionTrace, Message, Role, TraceEntry


# ---------------------------------------------------------------------------
# Default storage location
# ---------------------------------------------------------------------------

DEFAULT_STORAGE_DIR = Path.home() / ".forge"
DEFAULT_DB_PATH = DEFAULT_STORAGE_DIR / "storage.db"


# ---------------------------------------------------------------------------
# Schema — auto-created on first connection
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
-- Conversations: full session history
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    task TEXT NOT NULL,
    agent_name TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    success INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    messages_json TEXT NOT NULL DEFAULT '[]'
);

-- Execution traces: step-by-step records
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    step INTEGER NOT NULL,
    state TEXT NOT NULL,
    thought TEXT,
    action TEXT,
    observation TEXT,
    token_usage INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

-- Tool call logs
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    output TEXT,
    success INTEGER NOT NULL DEFAULT 1,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

-- Long-term memories
CREATE TABLE IF NOT EXISTS memories (
    key TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'long_term',
    memory_type TEXT NOT NULL DEFAULT 'fact',
    source TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_traces_conv ON traces(conversation_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_conv ON tool_calls(conversation_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_name ON tool_calls(tool_name);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);
CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations(created_at);
"""


# ---------------------------------------------------------------------------
# Storage class
# ---------------------------------------------------------------------------

class Storage:
    """SQLite-backed persistence layer for Forge.

    Usage:
        storage = Storage()                         # uses default path
        storage = Storage(Path("/custom/path.db"))   # custom path

        # Save a conversation
        conv_id = storage.save_conversation(...)

        # Query past runs
        recent = storage.list_conversations(limit=10)
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # -----------------------------------------------------------------------
    # Connection management
    # -----------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Get a database connection with WAL mode for better concurrency."""
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # -----------------------------------------------------------------------
    # Conversations
    # -----------------------------------------------------------------------

    def save_conversation(
        self,
        conv_id: str,
        task: str,
        messages: list[Message],
        agent_name: str = "",
        model: str = "",
        success: bool = False,
        total_tokens: int = 0,
        total_steps: int = 0,
    ) -> None:
        """Save a complete conversation session."""
        messages_json = json.dumps(
            [m.to_api_format() for m in messages],
            ensure_ascii=False,
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO conversations
                   (id, created_at, task, agent_name, model, success,
                    total_tokens, total_steps, messages_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conv_id, time.time(), task, agent_name, model,
                    int(success), total_tokens, total_steps, messages_json,
                ),
            )

    @dataclass
    class ConversationSummary:
        id: str
        created_at: float
        task: str
        agent_name: str
        success: bool
        total_tokens: int
        total_steps: int

    def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
        agent_name: str | None = None,
    ) -> list[ConversationSummary]:
        """List recent conversations, newest first."""
        with self._connect() as conn:
            query = "SELECT * FROM conversations"
            params: list[Any] = []

            if agent_name:
                query += " WHERE agent_name = ?"
                params.append(agent_name)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            rows = conn.execute(query, params).fetchall()
            return [
                self.ConversationSummary(
                    id=r["id"],
                    created_at=r["created_at"],
                    task=r["task"],
                    agent_name=r["agent_name"],
                    success=bool(r["success"]),
                    total_tokens=r["total_tokens"],
                    total_steps=r["total_steps"],
                )
                for r in rows
            ]

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        """Get a full conversation by ID, including messages."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "created_at": row["created_at"],
                "task": row["task"],
                "agent_name": row["agent_name"],
                "success": bool(row["success"]),
                "total_tokens": row["total_tokens"],
                "total_steps": row["total_steps"],
                "messages": json.loads(row["messages_json"]),
            }

    # -----------------------------------------------------------------------
    # Execution traces
    # -----------------------------------------------------------------------

    def save_trace(self, conversation_id: str, trace: ExecutionTrace) -> None:
        """Save all entries of an execution trace."""
        now = time.time()
        with self._connect() as conn:
            for entry in trace.entries:
                conn.execute(
                    """INSERT INTO traces
                       (conversation_id, agent_name, step, state, thought,
                        action, observation, token_usage, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        conversation_id,
                        trace.agent_name,
                        entry.step,
                        entry.state.value,
                        entry.thought,
                        entry.action,
                        entry.observation,
                        entry.token_usage,
                        now,
                    ),
                )

    def get_trace(self, conversation_id: str) -> list[dict[str, Any]]:
        """Get all trace entries for a conversation."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces WHERE conversation_id = ? ORDER BY step",
                (conversation_id,),
            ).fetchall()
            return [
                {
                    "step": r["step"],
                    "state": r["state"],
                    "thought": r["thought"],
                    "action": r["action"],
                    "observation": r["observation"],
                    "token_usage": r["token_usage"],
                }
                for r in rows
            ]

    # -----------------------------------------------------------------------
    # Tool call logs
    # -----------------------------------------------------------------------

    def save_tool_call(
        self,
        conversation_id: str,
        agent_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        output: str,
        success: bool = True,
        duration_ms: int = 0,
    ) -> None:
        """Log a single tool invocation."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO tool_calls
                   (conversation_id, agent_name, tool_name, arguments_json,
                    output, success, duration_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    agent_name,
                    tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                    output,
                    int(success),
                    duration_ms,
                    time.time(),
                ),
            )

    def get_tool_stats(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get tool usage statistics across all conversations."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT tool_name, COUNT(*) as call_count,
                          SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) as fail_count,
                          AVG(duration_ms) as avg_duration_ms
                   FROM tool_calls
                   GROUP BY tool_name
                   ORDER BY call_count DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
            return [
                {
                    "tool_name": r["tool_name"],
                    "call_count": r["call_count"],
                    "fail_count": r["fail_count"],
                    "avg_duration_ms": round(r["avg_duration_ms"] or 0, 1),
                }
                for r in rows
            ]

    # -----------------------------------------------------------------------
    # Long-term memories
    # -----------------------------------------------------------------------

    def save_memory(self, entry: MemoryEntry) -> None:
        """Persist a memory entry to the database."""
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO memories
                   (key, content, scope, memory_type, source, confidence,
                    created_at, updated_at, access_count, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.key,
                    entry.content,
                    entry.scope.value,
                    entry.memory_type.value,
                    entry.source,
                    entry.confidence,
                    entry.created_at,
                    entry.updated_at,
                    entry.access_count,
                    json.dumps(entry.metadata, ensure_ascii=False),
                ),
            )

    def load_memory(self, key: str) -> MemoryEntry | None:
        """Load a memory entry by key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE key = ?", (key,)
            ).fetchone()
            if not row:
                return None

            # Increment access count
            conn.execute(
                "UPDATE memories SET access_count = access_count + 1, updated_at = ? WHERE key = ?",
                (time.time(), key),
            )

            return MemoryEntry(
                key=row["key"],
                content=row["content"],
                scope=MemoryScope(row["scope"]),
                memory_type=MemoryType(row["memory_type"]),
                source=row["source"],
                confidence=row["confidence"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                access_count=row["access_count"],
                metadata=json.loads(row["metadata_json"]),
            )

    def search_memories(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        """Search memories by keyword (content LIKE query)."""
        query_lower = f"%{query.lower()}%"
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM memories
                   WHERE LOWER(content) LIKE ? OR LOWER(key) LIKE ?
                   ORDER BY confidence * access_count DESC, updated_at DESC
                   LIMIT ?""",
                (query_lower, query_lower, limit),
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def search_memories_by_type(self, memory_type: MemoryType) -> list[MemoryEntry]:
        """Retrieve all memories of a specific type."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE memory_type = ? ORDER BY updated_at DESC",
                (memory_type.value,),
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def delete_memory(self, key: str) -> bool:
        """Delete a memory entry. Returns True if it existed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE key = ?", (key,)
            )
            return cursor.rowcount > 0

    def list_memories(
        self,
        scope: MemoryScope | None = None,
        memory_type: MemoryType | None = None,
        limit: int = 50,
    ) -> list[MemoryEntry]:
        """List memories with optional filtering."""
        conditions: list[str] = []
        params: list[Any] = []

        if scope:
            conditions.append("scope = ?")
            params.append(scope.value)
        if memory_type:
            conditions.append("memory_type = ?")
            params.append(memory_type.value)

        where = " AND ".join(conditions) if conditions else "1=1"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memories WHERE {where} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    # -----------------------------------------------------------------------
    # Analytics
    # -----------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """Get overall usage statistics."""
        with self._connect() as conn:
            conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            total_tokens = conn.execute("SELECT COALESCE(SUM(total_tokens), 0) FROM conversations").fetchone()[0]
            success_count = conn.execute("SELECT COUNT(*) FROM conversations WHERE success = 1").fetchone()[0]
            tool_call_count = conn.execute("SELECT COUNT(*) FROM tool_calls").fetchone()[0]
            memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

        return {
            "total_conversations": conv_count,
            "total_tokens_used": total_tokens,
            "success_rate": round(success_count / max(conv_count, 1) * 100, 1),
            "total_tool_calls": tool_call_count,
            "total_memories": memory_count,
            "db_size_mb": round(self.db_path.stat().st_size / 1024 / 1024, 2),
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            key=row["key"],
            content=row["content"],
            scope=MemoryScope(row["scope"]),
            memory_type=MemoryType(row["memory_type"]),
            source=row["source"],
            confidence=row["confidence"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            access_count=row["access_count"],
            metadata=json.loads(row["metadata_json"]),
        )
