"""Tests for the memory package (Phase 4).

Uses unittest — sqlite3 (built-in) and tempfile for isolation.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from memory.session import SessionMemory, Message
from memory.persistent import PersistentMemory
from memory.obsidian import ObsidianWriter
from memory.graphify import GraphifyBridge
from memory.injector import MemoryInjector


# =============================================================================
# SessionMemory
# =============================================================================

class TestSessionMemory(unittest.TestCase):

    def setUp(self):
        self.mem = SessionMemory(max_size=5)

    def test_empty_on_init(self):
        self.assertTrue(self.mem.is_empty)
        self.assertEqual(self.mem.message_count, 0)
        self.assertEqual(self.mem.get_history(), [])

    def test_add_user_message(self):
        self.mem.add_user_message("hello")
        self.assertEqual(self.mem.message_count, 1)
        history = self.mem.get_history()
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[0]["content"], "hello")

    def test_add_assistant_message(self):
        self.mem.add_assistant_message("hi there")
        history = self.mem.get_history()
        self.assertEqual(history[0]["role"], "assistant")

    def test_add_system_message(self):
        self.mem.add_system_message("system instruction")
        history = self.mem.get_history()
        self.assertEqual(history[0]["role"], "system")

    def test_add_message(self):
        self.mem.add_message("user", "test")
        history = self.mem.get_history()
        self.assertEqual(len(history), 1)

    def test_ring_buffer_drops_oldest(self):
        for i in range(10):
            self.mem.add_user_message(f"msg_{i}")
        self.assertEqual(self.mem.message_count, 5)
        history = self.mem.get_history()
        self.assertEqual(history[0]["content"], "msg_5")
        self.assertEqual(history[-1]["content"], "msg_9")

    def test_get_history_n(self):
        for i in range(5):
            self.mem.add_user_message(f"msg_{i}")
        history = self.mem.get_history(n=2)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "msg_3")

    def test_clear(self):
        self.mem.add_user_message("hello")
        self.mem.clear()
        self.assertTrue(self.mem.is_empty)
        self.assertEqual(self.mem.message_count, 0)

    def test_to_openai_messages_no_system(self):
        self.mem.add_user_message("hello")
        self.mem.add_assistant_message("world")
        msgs = self.mem.to_openai_messages()
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "assistant")

    def test_to_openai_messages_with_system(self):
        self.mem.add_user_message("hello")
        msgs = self.mem.to_openai_messages(system_prompt="You are Kairos")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "You are Kairos")

    def test_to_openai_messages_n(self):
        for i in range(5):
            self.mem.add_user_message(f"msg_{i}")
        msgs = self.mem.to_openai_messages(n=2)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["content"], "msg_3")

    def test_to_openai_messages_n_with_system(self):
        self.mem.add_user_message("first")
        self.mem.add_user_message("second")
        msgs = self.mem.to_openai_messages(system_prompt="System", n=1)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["content"], "second")

    def test_to_json(self):
        self.mem.add_user_message("hello")
        self.mem.add_assistant_message("world")
        data = json.loads(self.mem.to_json())
        self.assertEqual(len(data), 2)
        self.assertEqual(data[0]["role"], "user")
        self.assertEqual(data[1]["role"], "assistant")

    def test_from_json(self):
        original = SessionMemory(max_size=10)
        original.add_user_message("hi")
        original.add_assistant_message("there")
        data = original.to_json()

        restored = SessionMemory.from_json(data, max_size=10)
        self.assertEqual(restored.message_count, 2)
        self.assertEqual(restored.get_history()[0]["content"], "hi")

    def test_message_has_timestamp(self):
        self.mem.add_user_message("hello")
        ts = self.mem.get_history()[0]["timestamp"]
        self.assertGreater(ts, 0)

    def test_repr(self):
        self.mem.add_user_message("hello")
        r = repr(self.mem)
        self.assertIn("SessionMemory", r)
        self.assertIn("messages=1", r)


# =============================================================================
# PersistentMemory
# =============================================================================

class TestPersistentMemory(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = PersistentMemory(db_path=self.tmp.name)

    def tearDown(self):
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_init_creates_db(self):
        self.assertTrue(Path(self.tmp.name).exists())

    def test_store_and_get_fact(self):
        self.db.store_fact("user_name", "Hiro")
        self.assertEqual(self.db.get_fact("user_name"), "Hiro")

    def test_get_nonexistent_fact(self):
        self.assertIsNone(self.db.get_fact("nothing"))

    def test_update_fact(self):
        self.db.store_fact("theme", "dark")
        self.db.store_fact("theme", "light")
        self.assertEqual(self.db.get_fact("theme"), "light")

    def test_get_all_facts(self):
        self.db.store_fact("a", "1")
        self.db.store_fact("b", "2")
        facts = self.db.get_all_facts()
        self.assertEqual(len(facts), 2)
        self.assertEqual(facts["a"], "1")
        self.assertEqual(facts["b"], "2")

    def test_delete_fact(self):
        self.db.store_fact("temp", "value")
        self.db.delete_fact("temp")
        self.assertIsNone(self.db.get_fact("temp"))

    def test_store_conversation(self):
        cid = self.db.store_conversation("hello", "hi there")
        self.assertGreater(cid, 0)

    def test_get_recent_conversations(self):
        self.db.store_conversation("first", "resp1")
        self.db.store_conversation("second", "resp2")
        convs = self.db.get_recent_conversations(limit=2)
        self.assertEqual(len(convs), 2)
        self.assertEqual(convs[0]["transcript"], "second")

    def test_search_facts_keyword(self):
        self.db.store_fact("favorite_color", "blue", tags=["preference"])
        results = self.db.search_facts("blue")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["key"], "favorite_color")

    def test_search_facts_no_match(self):
        self.db.store_fact("a", "b")
        results = self.db.search_facts("zzz")
        self.assertEqual(len(results), 0)

    def test_search_facts_by_tag(self):
        self.db.store_fact("lang", "python", tags=["dev", "code"])
        results = self.db.search_facts("code")
        self.assertEqual(len(results), 1)

    def test_store_summary(self):
        self.db.store_summary("User asked about weather", scope="session")
        summaries = self.db.get_recent_summaries(limit=5)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["content"], "User asked about weather")

    def test_recent_summaries_ordered(self):
        self.db.store_summary("first")
        self.db.store_summary("second")
        summaries = self.db.get_recent_summaries(limit=2)
        self.assertEqual(summaries[0]["content"], "second")

    def test_get_relevant_context_returns_empty_with_no_data(self):
        ctx = self.db.get_relevant_context("anything")
        self.assertEqual(ctx, "")

    def test_get_relevant_context_returns_facts(self):
        self.db.store_fact("user_name", "Hiro")
        ctx = self.db.get_relevant_context("Hiro")
        self.assertIn("user_name", ctx)
        self.assertIn("Hiro", ctx)

    def test_get_relevant_context_returns_conversations(self):
        self.db.store_conversation("Hello there", "Hi!", summary="Greeting")
        ctx = self.db.get_relevant_context("Hello")
        self.assertIn("Greeting", ctx)

    def test_search_conversations_by_response(self):
        self.db.store_conversation("q", "The answer is 42")
        results = self.db.search_conversations("42")
        self.assertEqual(len(results), 1)

    def test_store_conversation_with_tags(self):
        self.db.store_conversation("test", "resp", tags=["test_tag"])
        convs = self.db.get_recent_conversations(limit=5)
        self.assertIn("test_tag", convs[0]["tags"])

    def test_fact_with_tags(self):
        self.db.store_fact("key", "value", tags=["tag1", "tag2"])
        results = self.db.search_facts("tag1")
        self.assertEqual(len(results), 1)

    def test_multiple_db_instances_independent(self):
        tmp2 = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp2.close()
        db2 = PersistentMemory(db_path=tmp2.name)
        self.db.store_fact("shared", "yes")
        self.assertIsNone(db2.get_fact("shared"))
        Path(tmp2.name).unlink()


# =============================================================================
# ObsidianWriter
# =============================================================================

class TestObsidianWriter(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.vault = Path(self.tmp_dir.name) / "vault"
        self.vault.mkdir(parents=True, exist_ok=True)
        self.writer = ObsidianWriter(vault_path=self.vault)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_not_configured_without_vault(self):
        writer = ObsidianWriter()
        self.assertFalse(writer.is_configured)

    def test_is_configured(self):
        self.assertTrue(self.writer.is_configured)

    def test_write_daily_note(self):
        path = self.writer.write_daily_note("Test entry")
        self.assertIsNotNone(path)
        self.assertTrue(path.exists())
        content = path.read_text()
        self.assertIn("Test entry", content)

    def test_daily_note_append(self):
        self.writer.write_daily_note("First entry")
        self.writer.write_daily_note("Second entry", append=True)
        path = self.writer._daily_note_path()
        content = path.read_text()
        self.assertIn("First entry", content)
        self.assertIn("Second entry", content)

    def test_daily_note_no_vault(self):
        writer = ObsidianWriter()
        result = writer.write_daily_note("test")
        self.assertIsNone(result)

    def test_write_conversation_note(self):
        path = self.writer.write_conversation_note(
            title="Test Chat",
            transcript="Hello",
            response="Hi!",
            summary="A greeting",
        )
        self.assertIsNotNone(path)
        self.assertTrue(path.exists())
        content = path.read_text()
        self.assertIn("Test Chat", content)
        self.assertIn("Hello", content)
        self.assertIn("Hi!", content)
        self.assertIn("A greeting", content)

    def test_write_conversation_note_no_vault(self):
        writer = ObsidianWriter()
        result = writer.write_conversation_note("Title", "Transcript")
        self.assertIsNone(result)

    def test_get_recent_notes(self):
        (self.vault / "note1.md").write_text("# Note 1")
        (self.vault / "note2.md").write_text("# Note 2")
        notes = self.writer.get_recent_notes(limit=5)
        self.assertEqual(len(notes), 2)
        self.assertIn("note1", notes[1]["title"])
        self.assertIn("note2", notes[0]["title"])

    def test_get_recent_notes_no_vault(self):
        writer = ObsidianWriter()
        self.assertEqual(writer.get_recent_notes(), [])

    def test_read_note(self):
        (self.vault / "test.md").write_text("# Test content")
        content = self.writer.read_note("test.md")
        self.assertEqual(content, "# Test content")

    def test_read_nonexistent_note(self):
        content = self.writer.read_note("nonexistent.md")
        self.assertIsNone(content)

    def test_read_note_no_vault(self):
        writer = ObsidianWriter()
        content = writer.read_note("test.md")
        self.assertIsNone(content)

    def test_conversation_note_in_kairos_folder(self):
        path = self.writer.write_conversation_note("Chat", "Hello")
        self.assertIn("Kairos", str(path))

    def test_daily_note_in_daily_folder(self):
        path = self.writer.write_daily_note("Test")
        self.assertIn("Daily", str(path))

    def test_repr_with_vault(self):
        r = repr(self.writer)
        self.assertIn("vault", r)

    def test_repr_without_vault(self):
        writer = ObsidianWriter()
        r = repr(writer)
        self.assertIn("not configured", r)


# =============================================================================
# GraphifyBridge
# =============================================================================

class TestGraphifyBridge(unittest.TestCase):

    def test_not_available_by_default(self):
        bridge = GraphifyBridge()
        self.assertFalse(bridge.is_available)

    def test_query_returns_empty(self):
        bridge = GraphifyBridge()
        self.assertEqual(bridge.query("test"), [])

    def test_get_context_returns_empty(self):
        bridge = GraphifyBridge()
        self.assertEqual(bridge.get_context_for_prompt("test"), "")

    def test_project_dir(self):
        bridge = GraphifyBridge(project_dir="/tmp")
        self.assertEqual(bridge.project_dir, Path("/tmp").resolve())

    def test_repr(self):
        bridge = GraphifyBridge()
        r = repr(bridge)
        self.assertIn("available=False", r)


# =============================================================================
# MemoryInjector
# =============================================================================

class TestMemoryInjector(unittest.TestCase):

    def setUp(self):
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        self.tmp_vault = tempfile.TemporaryDirectory()
        self.vault = Path(self.tmp_vault.name) / "vault"
        self.vault.mkdir(parents=True, exist_ok=True)

        self.session = SessionMemory(max_size=10)
        self.persistent = PersistentMemory(db_path=self.tmp_db.name)
        self.obsidian = ObsidianWriter(vault_path=self.vault)
        self.injector = MemoryInjector(
            session=self.session,
            persistent=self.persistent,
            obsidian=self.obsidian,
        )

    def tearDown(self):
        Path(self.tmp_db.name).unlink(missing_ok=True)
        self.tmp_vault.cleanup()

    def test_build_messages_basic(self):
        msgs = self.injector.build_messages("hello", system_prompt="You are Kairos")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(msgs[1]["content"], "hello")

    def test_build_messages_includes_session_history(self):
        self.session.add_user_message("previous question")
        self.session.add_assistant_message("previous answer")
        msgs = self.injector.build_messages("new question", system_prompt="System")
        # system + 2 history + current user
        self.assertEqual(len(msgs), 4)

    def test_build_messages_excludes_history_when_flag_false(self):
        self.session.add_user_message("old")
        msgs = self.injector.build_messages("new", "System", include_session=False)
        self.assertEqual(len(msgs), 2)

    def test_build_messages_includes_persistent_context(self):
        self.persistent.store_fact("user_name", "Hiro")
        msgs = self.injector.build_messages("tell me about Hiro", "System")
        system = msgs[0]["content"]
        self.assertIn("user_name", system)

    def test_build_messages_excludes_persistent_when_flag_false(self):
        self.persistent.store_fact("secret", "value")
        msgs = self.injector.build_messages("test", "System", include_persistent=False)
        system = msgs[0]["content"]
        self.assertNotIn("secret", system)

    def test_record_interaction_adds_to_session(self):
        self.injector.record_interaction("hello", "world")
        self.assertEqual(self.session.message_count, 2)
        self.assertEqual(self.session.get_history()[0]["role"], "user")
        self.assertEqual(self.session.get_history()[1]["role"], "assistant")

    def test_record_interaction_adds_to_persistent(self):
        self.injector.record_interaction("hello", "world")
        convs = self.persistent.get_recent_conversations(limit=5)
        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0]["transcript"], "hello")

    def test_record_interaction_writes_obsidian_note(self):
        self.injector.record_interaction("hello", "world", summary="Testing")
        notes = self.obsidian.get_recent_notes(limit=5, folder="Kairos")
        self.assertEqual(len(notes), 1)

    def test_store_fact(self):
        self.injector.store_fact("lang", "python")
        self.assertEqual(self.persistent.get_fact("lang"), "python")

    def test_clear_session(self):
        self.session.add_user_message("hello")
        self.injector.clear_session()
        self.assertTrue(self.session.is_empty)

    def test_memory_summary(self):
        self.session.add_user_message("hello")
        summary = self.injector.memory_summary
        self.assertIn("Session", summary)
        self.assertIn("Persistent", summary)

    def test_build_messages_max_history(self):
        for i in range(10):
            self.session.add_user_message(f"msg_{i}")
        msgs = self.injector.build_messages("current", "System", max_history=3)
        # Count non-system messages
        user_msgs = [m for m in msgs if m["role"] == "user"]
        self.assertEqual(len(user_msgs), 4)  # 3 history + 1 current

    def test_build_messages_enriched_with_persistent_context(self):
        self.persistent.store_conversation("I love Python", "Nice!", summary="Programming chat")
        msgs = self.injector.build_messages("tell me about Python", "System", include_persistent=True)
        system = msgs[0]["content"]
        self.assertIn("Programming chat", system)
        self.assertIn("Related past conversations", system)

    def test_empty_injector_defaults(self):
        injector = MemoryInjector()
        self.assertIsNotNone(injector.session)
        self.assertIsNotNone(injector.persistent)
        self.assertIsNotNone(injector.obsidian)
        self.assertIsNotNone(injector.graphify)

    def test_repr(self):
        r = repr(self.injector)
        self.assertIn("MemoryInjector", r)


# =============================================================================
# Pipeline memory integration
# =============================================================================

class TestPipelineMemoryIntegration(unittest.TestCase):
    """Verify that VoicePipeline accepts and uses MemoryInjector."""

    def test_pipeline_accepts_memory_param(self):
        from voice.pipeline import VoicePipeline
        from memory.injector import MemoryInjector

        injector = MemoryInjector()
        pipeline = VoicePipeline(memory=injector)
        self.assertIs(pipeline.memory, injector)

    def test_pipeline_creates_default_memory(self):
        from voice.pipeline import VoicePipeline

        pipeline = VoicePipeline()
        self.assertIsNotNone(pipeline.memory)
        self.assertIsNotNone(pipeline.memory.session)
        self.assertIsNotNone(pipeline.memory.persistent)

    def test_pipeline_records_interaction(self):
        from voice.pipeline import VoicePipeline
        from memory.injector import MemoryInjector

        injector = MemoryInjector()
        pipeline = VoicePipeline(memory=injector)

        class FakeBrain:
            def chat(self, messages, **kw):
                return "this is a test response"

        pipeline.brain = FakeBrain()  # type: ignore[assignment]
        import tempfile
        import json
        # Mock system prompt
        pipeline.system_prompt = "System"
        pipeline._enable_context_injection = True

        response = pipeline._call_brain("hello")
        self.assertEqual(response, "this is a test response")
        # Check session recorded the interaction
        self.assertEqual(pipeline.memory.session.message_count, 2)


if __name__ == "__main__":
    unittest.main()
