"""Name-based wake word detection.

Listens for the configured wake word (default: "Kairos")
and triggers pipeline activation.

Phase 1: scaffold — real wake word detection comes in Phase 5.
"""

from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """Wake word detection using name-based trigger.

    Phase 1: placeholder that accepts manual activation.
    Phase 5+: real wake-word engine (Porcupine / openWakeWord / similar).
    """

    def __init__(
        self,
        wake_word: str = "kairos",
        on_activate: Callable[[], None] | None = None,
    ) -> None:
        self.wake_word = wake_word.lower()
        self._on_activate = on_activate
        self._listening = False

    def start(self) -> None:
        """Start listening for wake word."""
        self._listening = True
        logger.info(
            "WakeWordDetector started (Phase 1 placeholder). "
            "Say '%s' to activate — manual trigger only for now.",
            self.wake_word,
        )

    def stop(self) -> None:
        """Stop listening for wake word."""
        self._listening = False

    def activate(self) -> None:
        """Manually trigger activation (for Phase 1 testing)."""
        if self._on_activate:
            self._on_activate()
        logger.debug("Wake word activation triggered: '%s'", self.wake_word)

    @property
    def listening(self) -> bool:
        return self._listening

    def __repr__(self) -> str:
        return f"WakeWordDetector(wake_word={self.wake_word!r})"
