"""Memory injector — assembles context from all memory sources for the brain.

Called by the pipeline's _call_brain to enrich messages with:
  - Session conversation history
  - Persistent facts and past conversations
  - Obsidian notes (if configured)
  - Codebase graph context (if available)
"""

from __future__ import annotations

import logging
from typing import Any

from memory.session import SessionMemory
from memory.persistent import PersistentMemory
from memory.obsidian import ObsidianWriter
from memory.graphify import GraphifyBridge

logger = logging.getLogger(__name__)


class MemoryInjector:
    """Orchestrates all memory sources to build enriched brain context.

    Usage:
        injector = MemoryInjector(session, persistent, obsidian, graphify)
        messages = injector.build_messages(user_input, system_prompt)
        response = brain.chat(messages)
    """

    def __init__(
        self,
        session: SessionMemory | None = None,
        persistent: PersistentMemory | None = None,
        obsidian: ObsidianWriter | None = None,
        graphify: GraphifyBridge | None = None,
    ) -> None:
        self.session = session or SessionMemory()
        self.persistent = persistent or PersistentMemory()
        self.obsidian = obsidian or ObsidianWriter()
        self.graphify = graphify or GraphifyBridge()

    def build_messages(
        self,
        user_input: str,
        system_prompt: str,
        *,
        include_session: bool = True,
        include_persistent: bool = True,
        max_history: int = 10,
    ) -> list[dict[str, str]]:
        """Build the full message list for the brain.

        Structure:
          1. System prompt (with memory context injected)
          2. Recent conversation history from session
          3. Current user input

        Args:
            user_input: The user's current utterance.
            system_prompt: Base system prompt.
            include_session: Whether to include session history.
            include_persistent: Whether to include persistent memory context.
            max_history: Max recent messages to include.
        """
        # Build enriched system prompt
        enriched_prompt = self._enrich_system_prompt(
            system_prompt,
            user_input=user_input,
            include_persistent=include_persistent,
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": enriched_prompt},
        ]

        # Add session history (skip system messages, keep last N)
        if include_session and not self.session.is_empty:
            history = self.session.to_openai_messages(n=max_history)
            for msg in history:
                if msg["role"] != "system":
                    messages.append(msg)

        # Add current user input
        messages.append({"role": "user", "content": user_input})

        return messages

    def _enrich_system_prompt(
        self,
        base_prompt: str,
        user_input: str = "",
        include_persistent: bool = True,
    ) -> str:
        """Inject memory context into the system prompt."""
        parts: list[str] = [base_prompt]

        if include_persistent:
            context = self.persistent.get_relevant_context(user_input, max_facts=8, max_convs=3)
            if context:
                parts.append("\n[Memory context from past interactions]")
                parts.append(context)

            facts = self.persistent.get_all_facts()
            if facts:
                parts.append("\n[Known user information]")
                for key, value in facts.items():
                    parts.append(f"  {key}: {value}")

        if self.graphify.is_available:
            gctx = self.graphify.get_context_for_prompt(user_input)
            if gctx:
                parts.append(f"\n[Codebase context]\n{gctx}")

        return "\n".join(parts)

    def record_interaction(
        self,
        transcript: str,
        response: str,
        summary: str = "",
        tags: list[str] | None = None,
    ) -> None:
        """Record a completed interaction in persistent + Obsidian memory."""
        self.session.add_user_message(transcript)
        self.session.add_assistant_message(response)

        self.persistent.store_conversation(
            transcript=transcript,
            response=response,
            summary=summary,
            tags=tags,
        )

        if summary and self.obsidian.is_configured:
            title = summary[:60] if len(summary) > 60 else summary
            self.obsidian.write_conversation_note(
                title=title,
                transcript=transcript,
                response=response,
                summary=summary,
            )

    def store_fact(self, key: str, value: str, tags: list[str] | None = None) -> None:
        """Store a persistent fact (e.g., user preference or learned info)."""
        self.persistent.store_fact(key, value, tags=tags)

    def clear_session(self) -> None:
        self.session.clear()

    @property
    def memory_summary(self) -> str:
        parts = [
            f"Session: {self.session.message_count} messages",
            f"Persistent DB: {self.persistent}",
        ]
        if self.obsidian.is_configured:
            parts.append(f"Obsidian: {self.obsidian.vault_path}")
        if self.graphify.is_available:
            parts.append(f"Graphify: {self.graphify.project_dir}")
        return " | ".join(parts)

    def __repr__(self) -> str:
        return f"MemoryInjector({self.memory_summary})"
