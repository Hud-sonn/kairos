"""Persistent memory — SQLite-backed fact/conversation store with keyword search.

Lightweight alternative to Graphiti/FalkorDB for the T350's RAM constraints.
Uses built-in sqlite3 + simple keyword matching (no external deps).
Embedding-based semantic search can be layered on top later.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent / "kairos_memory.db"


class PersistentMemory:
    """SQLite-backed persistent memory.

    Stores:
      - Facts: key-value pairs with tags (user preferences, learned info)
      - Conversations: transcripts + summaries
      - Summaries: periodic conversation summaries

    Thread-safe via a per-instance lock.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    # ── Schema ───────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transcript TEXT NOT NULL,
                    response TEXT DEFAULT '',
                    summary TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    scope TEXT DEFAULT 'session',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_facts_key ON facts(key);
                CREATE INDEX IF NOT EXISTS idx_facts_tags ON facts(tags);
                CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations(created_at);
                CREATE INDEX IF NOT EXISTS idx_summaries_created ON summaries(created_at);
            """)
            conn.commit()

    # ── Facts ────────────────────────────────────────────────────────────

    def store_fact(self, key: str, value: str, tags: list[str] | None = None) -> None:
        now = _now()
        tag_str = ",".join(tags) if tags else ""
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.execute(
                """INSERT INTO facts (key, value, tags, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                       value = excluded.value,
                       tags = excluded.tags,
                       updated_at = excluded.updated_at""",
                (key, value, tag_str, now, now),
            )
            conn.commit()
        logger.debug("Stored fact: %s = %s", key, value)

    def get_fact(self, key: str) -> str | None:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            row = conn.execute(
                "SELECT value FROM facts WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else None

    def get_all_facts(self) -> dict[str, str]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            rows = conn.execute("SELECT key, value FROM facts ORDER BY updated_at DESC").fetchall()
        return {row[0]: row[1] for row in rows}

    def delete_fact(self, key: str) -> None:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("DELETE FROM facts WHERE key = ?", (key,))
            conn.commit()

    def search_facts(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Keyword search across fact keys, values, and tags (word-level matching)."""
        words = query.strip().split()
        if not words:
            return []
        conditions: list[str] = []
        params: list[str] = []
        for word in words:
            pattern = f"%{word}%"
            conditions.append("(key LIKE ? OR value LIKE ? OR tags LIKE ?)")
            params.extend([pattern, pattern, pattern])
        where = " OR ".join(conditions)
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            rows = conn.execute(
                f"""SELECT key, value, tags, created_at, updated_at FROM facts
                   WHERE {where}
                   ORDER BY updated_at DESC LIMIT ?""",
                (*params, limit),
            ).fetchall()
        return [
            {"key": r[0], "value": r[1], "tags": r[2].split(",") if r[2] else [],
             "created_at": r[3], "updated_at": r[4]}
            for r in rows
        ]

    # ── Conversations ────────────────────────────────────────────────────

    def store_conversation(
        self,
        transcript: str,
        response: str = "",
        summary: str = "",
        tags: list[str] | None = None,
    ) -> int:
        now = _now()
        tag_str = ",".join(tags) if tags else ""
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            cur = conn.execute(
                """INSERT INTO conversations (transcript, response, summary, tags, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (transcript, response, summary, tag_str, now),
            )
            conn.commit()
            return cur.lastrowid or 0

    def get_recent_conversations(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            rows = conn.execute(
                """SELECT id, transcript, response, summary, tags, created_at
                   FROM conversations ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "transcript": r[1], "response": r[2], "summary": r[3],
             "tags": r[4].split(",") if r[4] else [], "created_at": r[5]}
            for r in rows
        ]

    def search_conversations(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        words = query.strip().split()
        if not words:
            return []
        conditions: list[str] = []
        params: list[str] = []
        for word in words:
            pattern = f"%{word}%"
            conditions.append("(transcript LIKE ? OR response LIKE ? OR summary LIKE ?)")
            params.extend([pattern, pattern, pattern])
        where = " OR ".join(conditions)
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            rows = conn.execute(
                f"""SELECT id, transcript, response, summary, tags, created_at
                   FROM conversations
                   WHERE {where}
                   ORDER BY created_at DESC LIMIT ?""",
                (*params, limit),
            ).fetchall()
        return [
            {"id": r[0], "transcript": r[1], "response": r[2], "summary": r[3],
             "tags": r[4].split(",") if r[4] else [], "created_at": r[5]}
            for r in rows
        ]

    # ── Summaries ────────────────────────────────────────────────────────

    def store_summary(self, content: str, scope: str = "session") -> None:
        now = _now()
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.execute(
                "INSERT INTO summaries (content, scope, created_at) VALUES (?, ?, ?)",
                (content, scope, now),
            )
            conn.commit()

    def get_recent_summaries(self, limit: int = 5) -> list[dict[str, str]]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            rows = conn.execute(
                "SELECT content, scope, created_at FROM summaries ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"content": r[0], "scope": r[1], "created_at": r[2]}
            for r in rows
        ]

    # ── Context assembly ─────────────────────────────────────────────────

    def get_relevant_context(self, query: str, max_facts: int = 10, max_convs: int = 5) -> str:
        """Build a human-readable context string from relevant facts + conversations.

        Used by the MemoryInjector to enrich the brain's system prompt.
        """
        parts: list[str] = []

        facts = self.search_facts(query, limit=max_facts)
        if facts:
            parts.append("Known facts:")
            for f in facts:
                parts.append(f"  - {f['key']}: {f['value']}")

        convs = self.search_conversations(query, limit=max_convs)
        if convs:
            parts.append("Related past conversations:")
            for c in convs:
                label = c["summary"] or c["transcript"][:80]
                parts.append(f"  - {label}")

        summaries = self.get_recent_summaries(limit=3)
        if summaries:
            parts.append("Recent session summaries:")
            for s in summaries:
                parts.append(f"  - [{s['scope']}] {s['content']}")

        return "\n".join(parts)

    def __repr__(self) -> str:
        return f"PersistentMemory(db={self._db_path.name})"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
