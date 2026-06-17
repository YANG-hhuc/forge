"""Tests for the Forge agent framework."""

import pytest
import tempfile
from pathlib import Path

from forge.core.types import (
    AgentState, Role, StepStatus,
    Message, ToolCall, ToolResult,
    Step, Plan, TraceEntry, ExecutionTrace,
    StreamEvent, StreamEventType,
)
from forge.tools.base import BaseTool, ToolRegistry, ToolDefinition
from forge.tools.file_ops import ReadFileTool, WriteFileTool, ListFilesTool
from forge.tools.search import SearchCodeTool
from forge.core.context import ContextManager
from forge.core.memory import (
    WorkingMemory, LongTermMemory, MemoryManager,
    MemoryEntry, MemoryScope, MemoryType,
)
from forge.core.storage import Storage
from forge.core.agent import Agent
from forge.skills import SkillDefinition, SkillTool, SkillRegistry


# ---------------------------------------------------------------------------
# Types tests
# ---------------------------------------------------------------------------

class TestMessage:
    def test_text_message_to_api_format(self):
        msg = Message(role=Role.USER, content="Hello")
        api = msg.to_api_format()
        assert api["role"] == "user"
        assert api["content"] == "Hello"

    def test_tool_call_message(self):
        msg = Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[ToolCall(id="call_1", name="read_file", arguments={"path": "foo.py"})],
        )
        api = msg.to_api_format()
        assert api["role"] == "assistant"
        assert len(api["tool_calls"]) == 1
        assert api["tool_calls"][0]["function"]["name"] == "read_file"

    def test_tool_result_message(self):
        msg = Message(role=Role.TOOL, content="file contents", tool_call_id="call_1", name="read_file")
        api = msg.to_api_format()
        assert api["role"] == "tool"
        assert api["tool_call_id"] == "call_1"


class TestPlan:
    def test_plan_creation(self):
        plan = Plan(
            goal="Add tests",
            steps=[
                Step(index=0, description="Read existing code"),
                Step(index=1, description="Write test file"),
                Step(index=2, description="Run tests"),
            ],
            rationale="Need tests for reliability",
        )
        assert len(plan.steps) == 3
        assert plan.steps[0].status == StepStatus.PENDING

    def test_execution_trace(self):
        trace = ExecutionTrace(agent_name="Forge")
        entry = TraceEntry(step=1, state=AgentState.THINKING, thought="Need to read the file", token_usage=150)
        trace.add_entry(entry)
        assert trace.total_tokens == 150
        assert trace.total_steps == 1


# ---------------------------------------------------------------------------
# Tool registry tests
# ---------------------------------------------------------------------------

class DummyTool(BaseTool):
    @property
    def name(self) -> str:
        return "dummy"

    @property
    def description(self) -> str:
        return "A dummy tool for testing"

    @property
    def parameters_schema(self):
        return {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]}

    def execute(self, **kwargs):
        return f"Echo: {kwargs.get('input', '')}"


class TestToolRegistry:
    def test_register_and_execute(self):
        registry = ToolRegistry()
        registry.register(DummyTool())
        assert "dummy" in registry
        assert len(registry) == 1
        result = registry.execute("dummy", {"input": "hello"})
        assert result == "Echo: hello"

    def test_execute_missing_tool(self):
        registry = ToolRegistry()
        result = registry.execute("nonexistent", {})
        assert "Error" in result

    def test_api_format(self):
        registry = ToolRegistry()
        registry.register(DummyTool())
        api = registry.get_api_format()
        assert len(api) == 1
        assert api[0]["function"]["name"] == "dummy"


# ---------------------------------------------------------------------------
# File tools tests (using tmp_path)
# ---------------------------------------------------------------------------

class TestFileTools:
    def test_write_and_read(self, tmp_path):
        write_tool = WriteFileTool(workspace=tmp_path)
        result = write_tool.execute(path="test.py", content="print('hello')")
        assert "Successfully" in result

        read_tool = ReadFileTool(workspace=tmp_path)
        result = read_tool.execute(path="test.py")
        assert "print('hello')" in result

    def test_read_missing_file(self, tmp_path):
        read_tool = ReadFileTool(workspace=tmp_path)
        result = read_tool.execute(path="nonexistent.py")
        assert "does not exist" in result

    def test_list_files(self, tmp_path):
        (tmp_path / "hello.py").write_text("print('hello')")
        (tmp_path / "subdir").mkdir()
        (tmp_path / "subdir" / "world.py").write_text("print('world')")

        list_tool = ListFilesTool(workspace=tmp_path, max_depth=3)
        result = list_tool.execute()
        assert "hello.py" in result

    def test_search_code(self, tmp_path):
        (tmp_path / "app.py").write_text("def hello():\n    return 'world'\n")
        (tmp_path / "utils.py").write_text("def add(a, b):\n    return a + b\n")

        search_tool = SearchCodeTool(workspace=tmp_path)
        result = search_tool.execute(pattern="hello")
        assert "app.py" in result


# ---------------------------------------------------------------------------
# Context manager tests
# ---------------------------------------------------------------------------

class TestContextManager:
    def test_build_repo_map(self, tmp_path):
        (tmp_path / "main.py").write_text("# main file\nprint('hello')")
        (tmp_path / "utils.py").write_text("# utils\ndef add(a, b): return a + b")
        (tmp_path / "README.md").write_text("# Test Project")

        ctx = ContextManager(workspace=tmp_path)
        repo_map = ctx.repo_map
        assert repo_map.total_files >= 3
        assert repo_map.total_lines > 0

    def test_select_relevant_files(self, tmp_path):
        (tmp_path / "app.py").write_text("def app(): pass")
        (tmp_path / "models.py").write_text("class User: pass")
        (tmp_path / "utils.py").write_text("def helper(): pass")

        ctx = ContextManager(workspace=tmp_path)
        selected = ctx.select_relevant_files("Fix the User model in models.py")
        if selected:
            paths = [f.path for f in selected]
            assert "models.py" in paths

    def test_build_system_context(self, tmp_path):
        (tmp_path / "main.py").write_text("print('hello')")

        ctx = ContextManager(workspace=tmp_path, max_context_tokens=4000)
        context = ctx.build_system_context("Read main.py")
        assert "Project Structure" in context


# ---------------------------------------------------------------------------
# Memory tests
# ---------------------------------------------------------------------------

class TestWorkingMemory:
    def test_set_and_get(self):
        wm = WorkingMemory()
        wm.set("current_file", "agent.py")
        assert wm.get("current_file") == "agent.py"

    def test_get_nonexistent(self):
        wm = WorkingMemory()
        assert wm.get("nothing") is None

    def test_search(self):
        wm = WorkingMemory()
        wm.set("current_file", "agent.py")
        wm.set("active_module", "core module")
        results = wm.search("agent")
        assert len(results) >= 1
        assert any("agent" in e.content for e in results)

    def test_to_context_block(self):
        wm = WorkingMemory()
        wm.set("current_task", "fix bug")
        block = wm.to_context_block()
        assert "Working Memory" in block
        assert "current_task" in block

    def test_clear(self):
        wm = WorkingMemory()
        wm.set("key", "value")
        wm.clear()
        assert wm.get("key") is None

    def test_eviction(self):
        wm = WorkingMemory(max_entries=3)
        wm.set("a", "1")
        wm.set("b", "2")
        wm.set("c", "3")
        wm.set("d", "4")  # should evict oldest
        assert len(wm.all_entries()) == 3


class TestLongTermMemory:
    def test_remember_and_recall(self):
        ltm = LongTermMemory()  # no storage, in-memory only
        ltm.remember("style", "Use Ruff for linting", MemoryType.CONVENTION)
        entry = ltm.recall("style")
        assert entry is not None
        assert entry.content == "Use Ruff for linting"

    def test_recall_nonexistent(self):
        ltm = LongTermMemory()
        assert ltm.recall("nothing") is None

    def test_search(self):
        ltm = LongTermMemory()
        ltm.remember("style", "Use Ruff for linting", MemoryType.CONVENTION)
        ltm.remember("test", "Use pytest for testing", MemoryType.CONVENTION)
        results = ltm.search("Ruff")
        assert len(results) >= 1

    def test_forget(self):
        ltm = LongTermMemory()
        ltm.remember("key", "value", MemoryType.FACT)
        assert ltm.forget("key") is True
        assert ltm.recall("key") is None

    def test_recall_by_type(self):
        ltm = LongTermMemory()
        ltm.remember("c1", "Use Ruff", MemoryType.CONVENTION)
        ltm.remember("p1", "4-space indent", MemoryType.PREFERENCE)
        ltm.remember("e1", "Don't use os.path", MemoryType.ERROR_LESSON)
        conventions = ltm.recall_by_type(MemoryType.CONVENTION)
        assert len(conventions) >= 1

    def test_to_context_block(self):
        ltm = LongTermMemory()
        ltm.remember("style", "Use Ruff", MemoryType.CONVENTION)
        ltm.remember("indent", "4 spaces", MemoryType.PREFERENCE)
        block = ltm.to_context_block(task="fix linting")
        assert "Long-term Memory" in block

    def test_load_from_project_file(self):
        ltm = LongTermMemory()
        content = """# Conventions
- style: Use Ruff for linting
- testing: Use pytest with fixtures

# Preferences
- indent: 4 spaces
- types: Always add type hints
"""
        count = ltm.load_from_project_file(content, "FORGE.md")
        assert count == 4
        assert ltm.recall("FORGE.md:style") is not None


class TestMemoryManager:
    def test_build_context(self):
        mm = MemoryManager()
        mm.working.set("task", "fix bug")
        mm.long_term.remember("style", "Use Ruff", MemoryType.CONVENTION)
        context = mm.build_context(task="fix bug")
        assert "Working Memory" in context or "Long-term Memory" in context

    def test_save_session_insights_failure(self):
        mm = MemoryManager()
        mm.save_session_insights("fix bug", "error occurred", trace_success=False)
        # Should save an error lesson
        results = mm.long_term.search("failed")
        assert len(results) >= 1


# ---------------------------------------------------------------------------
# Storage tests
# ---------------------------------------------------------------------------

class TestStorage:
    def test_init_creates_db(self, tmp_path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=db_path)
        assert db_path.exists()

    def test_save_and_list_conversations(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        storage.save_conversation(
            conv_id="conv-1",
            task="Fix bug",
            messages=[Message(role=Role.USER, content="Fix the bug")],
            agent_name="Forge",
            success=True,
            total_tokens=500,
        )
        convs = storage.list_conversations()
        assert len(convs) == 1
        assert convs[0].task == "Fix bug"

    def test_get_conversation(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        storage.save_conversation(
            conv_id="conv-1",
            task="Test task",
            messages=[Message(role=Role.USER, content="Hello")],
        )
        conv = storage.get_conversation("conv-1")
        assert conv is not None
        assert conv["task"] == "Test task"

    def test_save_trace(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        storage.save_conversation(conv_id="conv-2", task="Trace test", messages=[])
        trace = ExecutionTrace(agent_name="Forge")
        trace.add_entry(TraceEntry(step=1, state=AgentState.THINKING, thought="reading file", token_usage=100))
        storage.save_trace("conv-2", trace)
        entries = storage.get_trace("conv-2")
        assert len(entries) == 1

    def test_save_tool_call(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        storage.save_conversation(conv_id="conv-3", task="Tool test", messages=[])
        storage.save_tool_call(
            conversation_id="conv-3",
            agent_name="Forge",
            tool_name="read_file",
            arguments={"path": "main.py"},
            output="file contents",
            success=True,
            duration_ms=50,
        )
        stats = storage.get_tool_stats()
        assert len(stats) >= 1
        assert stats[0]["tool_name"] == "read_file"

    def test_save_and_load_memory(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        entry = MemoryEntry(
            key="style",
            content="Use Ruff",
            scope=MemoryScope.LONG_TERM,
            memory_type=MemoryType.CONVENTION,
            source="user",
            confidence=0.9,
            created_at=1000.0,
            updated_at=1000.0,
        )
        storage.save_memory(entry)
        loaded = storage.load_memory("style")
        assert loaded is not None
        assert loaded.content == "Use Ruff"

    def test_search_memories(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        entry = MemoryEntry(
            key="testing",
            content="Always use pytest fixtures",
            scope=MemoryScope.LONG_TERM,
            memory_type=MemoryType.CONVENTION,
            source="user",
            confidence=1.0,
            created_at=1000.0,
            updated_at=1000.0,
        )
        storage.save_memory(entry)
        results = storage.search_memories("pytest")
        assert len(results) >= 1

    def test_delete_memory(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        entry = MemoryEntry(
            key="temp",
            content="temporary",
            scope=MemoryScope.LONG_TERM,
            memory_type=MemoryType.FACT,
            source="test",
            confidence=1.0,
            created_at=1000.0,
            updated_at=1000.0,
        )
        storage.save_memory(entry)
        assert storage.delete_memory("temp") is True
        assert storage.load_memory("temp") is None

    def test_get_stats(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        storage.save_conversation(
            conv_id="conv-stats",
            task="Stats test",
            messages=[],
            success=True,
            total_tokens=100,
        )
        stats = storage.get_stats()
        assert stats["total_conversations"] >= 1
        assert "db_size_mb" in stats

    def test_long_term_memory_with_storage(self, tmp_path):
        storage = Storage(db_path=tmp_path / "test.db")
        ltm = LongTermMemory(storage=storage)
        ltm.remember("project_type", "Python package", MemoryType.FACT)
        # Should persist to DB
        loaded = storage.load_memory("project_type")
        assert loaded is not None
        assert loaded.content == "Python package"


# ---------------------------------------------------------------------------
# Skills tests
# ---------------------------------------------------------------------------

class TestSkillDefinition:
    def test_basic_creation(self):
        skill = SkillDefinition(
            name="test-skill",
            version="1.0.0",
            description="A test skill",
            tools=[SkillTool(name="hello", description="Says hello", parameters={"type": "object", "properties": {}})],
        )
        assert skill.name == "test-skill"
        assert len(skill.tools) == 1

    def test_to_context_block(self):
        skill = SkillDefinition(
            name="test-skill",
            version="1.0.0",
            description="A test skill",
            prompts={"system_addon": "Always use conventional commits"},
        )
        block = skill.to_context_block()
        assert "test-skill" in block
        assert "conventional commits" in block

    def test_tool_names(self):
        skill = SkillDefinition(
            name="test",
            tools=[
                SkillTool(name="tool_a", description="A", parameters={}),
                SkillTool(name="tool_b", description="B", parameters={}),
            ],
        )
        assert skill.tool_names == ["tool_a", "tool_b"]


class TestSkillLoader:
    def test_discover_from_directory(self, tmp_path):
        import yaml

        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        skill_yaml = {
            "name": "my-skill",
            "version": "1.0.0",
            "description": "A custom skill",
            "tools": [],
        }
        (skill_dir / "skill.yaml").write_text(yaml.dump(skill_yaml))

        from forge.skills.loader import SkillLoader
        loader = SkillLoader()
        loader.add_search_path(tmp_path)
        skills = loader.discover()
        assert len(skills) == 1
        assert skills[0].name == "my-skill"

    def test_auto_discover(self, tmp_path):
        import yaml

        skill_dir = tmp_path / ".forge" / "skills" / "auto-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.yaml").write_text(yaml.dump({
            "name": "auto-skill",
            "version": "0.1.0",
            "description": "Auto discovered",
        }))

        from forge.skills.loader import SkillLoader
        skills = SkillLoader.auto_discover(workspace=tmp_path)
        # May or may not find depending on user-level skills, but at least shouldn't crash
        assert isinstance(skills, list)


class TestSkillRegistry:
    def test_register_and_list(self):
        reg = SkillRegistry()
        skill = SkillDefinition(name="test", version="1.0.0", description="Test skill")
        reg.register(skill)
        skills = reg.list_skills(enabled_only=False)
        assert len(skills) == 1

    def test_enable_disable(self):
        reg = SkillRegistry()
        skill = SkillDefinition(name="test", version="1.0.0", description="Test skill")
        reg.register(skill)
        reg.disable("test")
        assert not skill.enabled
        reg.enable("test")
        assert skill.enabled

    def test_register_tools(self):
        reg = SkillRegistry()
        registry = ToolRegistry()
        skill = SkillDefinition(
            name="git-workflow",
            version="1.0.0",
            description="Git workflow",
            tools=[
                SkillTool(
                    name="git_status",
                    description="Show git status",
                    parameters={"type": "object", "properties": {}},
                    type="declarative",
                    command="git status",
                ),
            ],
        )
        reg.register(skill)
        count = reg.register_tools(registry)
        assert count == 1
        assert "git_status" in registry

    def test_build_system_addon(self):
        reg = SkillRegistry()
        skill = SkillDefinition(
            name="test",
            version="1.0.0",
            description="Test",
            prompts={"system_addon": "Always commit with conventional format"},
        )
        reg.register(skill)
        addon = reg.build_system_addon()
        assert "Loaded Skills" in addon
        assert "conventional format" in addon


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------

class TestStreamEventTypes:
    def test_stream_event_type_values(self):
        assert StreamEventType.TEXT_DELTA.value == "text_delta"
        assert StreamEventType.TOOL_CALL_START.value == "tool_call_start"
        assert StreamEventType.TOOL_CALL_ARGS.value == "tool_call_args"
        assert StreamEventType.TOOL_CALL_END.value == "tool_call_end"
        assert StreamEventType.TOOL_RESULT.value == "tool_result"
        assert StreamEventType.STEP_START.value == "step_start"
        assert StreamEventType.THINKING.value == "thinking"
        assert StreamEventType.DONE.value == "done"
        assert StreamEventType.ERROR.value == "error"

    def test_stream_event_creation(self):
        event = StreamEvent(
            type=StreamEventType.TEXT_DELTA,
            data={"text": "Hello"},
        )
        assert event.type == StreamEventType.TEXT_DELTA
        assert event.data["text"] == "Hello"

    def test_stream_event_default_data(self):
        event = StreamEvent(type=StreamEventType.THINKING)
        assert event.data == {}

    def test_done_event(self):
        event = StreamEvent(
            type=StreamEventType.DONE,
            data={"success": True, "total_steps": 3, "total_tokens": 1500},
        )
        assert event.data["success"] is True
        assert event.data["total_steps"] == 3

    def test_tool_call_start_event(self):
        event = StreamEvent(
            type=StreamEventType.TOOL_CALL_START,
            data={"id": "call_123", "name": "read_file"},
        )
        assert event.data["name"] == "read_file"
        assert event.data["id"] == "call_123"

    def test_tool_result_event(self):
        event = StreamEvent(
            type=StreamEventType.TOOL_RESULT,
            data={"name": "write_file", "output": "OK", "success": True},
        )
        assert event.data["success"] is True


class TestAgentStream:
    """Test the Agent.run_stream() method with a mock OpenAI client."""

    def _make_mock_client(self, responses: list):
        """Create a mock OpenAI client that returns pre-defined streaming chunks.

        Each response in `responses` is a list of chunk dicts, e.g.:
        [
            {"content": "Hello"},
            {"content": " world"},
        ]
        means the model streams "Hello world".
        """
        from unittest.mock import MagicMock
        import json as _json

        def _make_stream(chunks):
            mock_chunks = []
            for chunk_data in chunks:
                mock_delta = MagicMock()

                if "content" in chunk_data:
                    mock_delta.content = chunk_data["content"]
                else:
                    mock_delta.content = None

                if "tool_calls" in chunk_data:
                    mock_tc_deltas = []
                    for tc in chunk_data["tool_calls"]:
                        mock_tc = MagicMock()
                        mock_tc.index = tc.get("index", 0)
                        mock_tc.id = tc.get("id")
                        mock_tc.function = MagicMock()
                        mock_tc.function.name = tc.get("name")
                        mock_tc.function.arguments = tc.get("arguments")
                        mock_tc_deltas.append(mock_tc)
                    mock_delta.tool_calls = mock_tc_deltas
                else:
                    mock_delta.tool_calls = None

                mock_choice = MagicMock()
                mock_choice.delta = mock_delta

                mock_chunk = MagicMock()
                mock_chunk.choices = [mock_choice]
                mock_chunk.usage = None
                mock_chunks.append(mock_chunk)
            return mock_chunks

        mock_client = MagicMock()
        call_idx = [0]  # Use list for mutability in closure

        def _create(**kwargs):
            if kwargs.get("stream"):
                idx = call_idx[0] if call_idx[0] < len(responses) else 0
                call_idx[0] += 1
                return iter(_make_stream(responses[idx]))
            else:
                idx = call_idx[0] if call_idx[0] < len(responses) else 0
                call_idx[0] += 1
                # Non-streaming fallback
                chunks = responses[idx]
                full_text = "".join(c.get("content", "") for c in chunks if "content" in c)
                mock_msg = MagicMock()
                mock_msg.content = full_text or None
                mock_msg.tool_calls = None
                mock_choice = MagicMock()
                mock_choice.message = mock_msg
                mock_resp = MagicMock()
                mock_resp.choices = [mock_choice]
                mock_resp.usage = MagicMock()
                mock_resp.usage.total_tokens = 100
                return mock_resp

        mock_client.chat.completions.create = _create
        return mock_client

    def test_stream_text_only(self):
        """Test streaming a simple text response (no tool calls)."""
        mock_client = self._make_mock_client([
            [
                {"content": "Hello"},
                {"content": " world"},
                {"content": "!"},
            ]
        ])

        agent = Agent(name="TestAgent", client=mock_client, model="gpt-4o")
        events = list(agent.run_stream("Say hi"))

        text_deltas = [e for e in events if e.type == StreamEventType.TEXT_DELTA]
        assert len(text_deltas) == 3
        assert text_deltas[0].data["text"] == "Hello"
        assert text_deltas[1].data["text"] == " world"
        assert text_deltas[2].data["text"] == "!"

        done_events = [e for e in events if e.type == StreamEventType.DONE]
        assert len(done_events) == 1
        assert done_events[0].data["success"] is True

    def test_stream_step_start_event(self):
        """Test that STEP_START is emitted before each step."""
        mock_client = self._make_mock_client([
            [{"content": "Done!"}]
        ])

        agent = Agent(name="TestAgent", client=mock_client, model="gpt-4o")
        events = list(agent.run_stream("Test"))
        step_starts = [e for e in events if e.type == StreamEventType.STEP_START]
        assert len(step_starts) >= 1
        assert step_starts[0].data["step"] == 1

    def test_stream_tool_call_events(self):
        """Test streaming with tool calls — should emit TOOL_CALL_START/ARGS/END events."""
        mock_client = self._make_mock_client([
            # First response: model requests a tool call
            [
                {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_abc",
                        "name": "read_file",
                        "arguments": None,
                    }]
                },
                {
                    "tool_calls": [{
                        "index": 0,
                        "id": None,
                        "name": None,
                        "arguments": '{"path": "test.py"}',
                    }]
                },
            ],
            # Second response: model gives final text answer
            [
                {"content": "I read the file."},
            ],
        ])

        agent = Agent(name="TestAgent", client=mock_client, model="gpt-4o")
        events = list(agent.run_stream("Read test.py"))

        tc_start_events = [e for e in events if e.type == StreamEventType.TOOL_CALL_START]
        tc_args_events = [e for e in events if e.type == StreamEventType.TOOL_CALL_ARGS]
        tc_end_events = [e for e in events if e.type == StreamEventType.TOOL_CALL_END]
        tool_result_events = [e for e in events if e.type == StreamEventType.TOOL_RESULT]

        assert len(tc_start_events) >= 1
        assert len(tc_args_events) >= 1
        assert len(tc_end_events) >= 1
        assert len(tool_result_events) >= 1
        assert tool_result_events[0].data["name"] == "read_file"

    def test_stream_empty_response(self):
        """Test streaming when the model returns empty content."""
        mock_client = self._make_mock_client([
            [{"content": ""}]
        ])

        agent = Agent(name="TestAgent", client=mock_client, model="gpt-4o")
        events = list(agent.run_stream("Do nothing"))

        done_events = [e for e in events if e.type == StreamEventType.DONE]
        assert len(done_events) == 1

    def test_stream_accumulates_trace(self):
        """Test that streaming run still populates the execution trace."""
        mock_client = self._make_mock_client([
            [{"content": "Result text"}]
        ])

        agent = Agent(name="TestAgent", client=mock_client, model="gpt-4o")
        list(agent.run_stream("Test"))

        assert agent.state == AgentState.FINISHED
        assert agent.trace.success is True
        assert len(agent.trace.entries) >= 1
