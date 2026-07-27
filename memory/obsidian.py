"""Obsidian vault writer — reads/writes markdown notes to an Obsidian vault.

Configured via user's vault path in config.yaml.
All operations are file I/O — no Obsidian API needed for basic note management.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DAILY_NOTE_DIR = "Daily"
_CONVERSATIONS_DIR = "Kairos"


class ObsidianWriter:
    """Write and read markdown notes in an Obsidian vault.

    Args:
        vault_path: Absolute path to the Obsidian vault root.
        daily_dir: Subdirectory for daily notes.
        conversations_dir: Subdirectory for conversation summaries.
    """

    def __init__(
        self,
        vault_path: str | Path | None = None,
        daily_dir: str = _DAILY_NOTE_DIR,
        conversations_dir: str = _CONVERSATIONS_DIR,
    ) -> None:
        self._vault_path = Path(vault_path).resolve() if vault_path else None
        self._daily_dir = daily_dir
        self._conversations_dir = conversations_dir

    @property
    def is_configured(self) -> bool:
        return self._vault_path is not None and self._vault_path.exists()

    @property
    def vault_path(self) -> Path | None:
        return self._vault_path

    # ── Daily notes ─────────────────────────────────────────────────────

    def _daily_note_path(self) -> Path | None:
        if not self._vault_path:
            return None
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self._vault_path / self._daily_dir / f"{today}.md"

    def write_daily_note(self, content: str, append: bool = True) -> Path | None:
        """Write or append to today's daily note.

        Returns the file path written to, or None if vault not configured.
        """
        path = self._daily_note_path()
        if not path:
            logger.warning("Obsidian vault not configured — cannot write daily note")
            return None

        path.parent.mkdir(parents=True, exist_ok=True)

        mode = "a" if append and path.exists() else "w"
        with open(path, mode, encoding="utf-8") as f:
            if append and path.exists():
                f.write(f"\n\n---\n{content}\n")
            else:
                f.write(f"# {datetime.now(timezone.utc).strftime('%A, %B %d, %Y')}\n\n{content}\n")

        logger.info("Wrote daily note: %s (append=%s)", path, append)
        return path

    # ── Conversation notes ──────────────────────────────────────────────

    def write_conversation_note(
        self, title: str, transcript: str, response: str = "", summary: str = ""
    ) -> Path | None:
        """Write a conversation summary note to the Kairos folder."""
        if not self._vault_path:
            logger.warning("Obsidian vault not configured")
            return None

        dir_path = self._vault_path / self._conversations_dir
        dir_path.mkdir(parents=True, exist_ok=True)

        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
        safe_title = title.replace(" ", "_").replace("/", "-")[:50]
        filepath = dir_path / f"{date_str}_{safe_title}.md"

        parts = [f"# {title}", f"**Date:** {datetime.now(timezone.utc).isoformat()}", ""]
        if summary:
            parts.extend(["## Summary", summary, ""])
        parts.extend(["## Transcript", transcript])
        if response:
            parts.extend(["", "## Response", response])
        parts.append("")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(parts))

        logger.info("Wrote conversation note: %s", filepath)
        return filepath

    # ── Reading notes ───────────────────────────────────────────────────

    def get_recent_notes(self, limit: int = 10, folder: str | None = None) -> list[dict[str, Any]]:
        """Get recent markdown notes from the vault (or a specific folder)."""
        if not self._vault_path:
            return []

        search_dir = self._vault_path / folder if folder else self._vault_path
        if not search_dir.exists():
            return []

        notes: list[dict[str, Any]] = []
        for fpath in sorted(search_dir.rglob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            notes.append({
                "path": str(fpath.relative_to(self._vault_path)),
                "title": fpath.stem,
                "modified": datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat(),
                "size": fpath.stat().st_size,
            })
            if len(notes) >= limit:
                break
        return notes

    def read_note(self, relative_path: str) -> str | None:
        """Read a note's content by its path relative to vault root."""
        if not self._vault_path:
            return None
        fpath = self._vault_path / relative_path
        if not fpath.exists() or not fpath.is_file():
            return None
        return fpath.read_text(encoding="utf-8")

    def __repr__(self) -> str:
        status = f"vault={self._vault_path}" if self._vault_path else "not configured"
        return f"ObsidianWriter({status})"
