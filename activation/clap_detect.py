"""Audio transient / clap detection.

Detects sharp audio transients (claps, snaps) as an
alternative activation trigger.

Phase 1: scaffold — real implementation deferred.
"""

from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger(__name__)


class ClapDetector:
    """Clap/transient detection for hands-free activation.

    Phase 1: placeholder that logs detection events.
    Phase 5+: real audio transient detector.
    """

    def __init__(
        self,
        threshold: float = 0.7,
        on_clap: Callable[[], None] | None = None,
    ) -> None:
        self.threshold = threshold
        self._on_clap = on_clap
        self._listening = False

    def start(self) -> None:
        """Start listening for claps."""
        self._listening = True
        logger.info("ClapDetector started (Phase 1 placeholder)")

    def stop(self) -> None:
        """Stop listening for claps."""
        self._listening = False

    def simulate_clap(self) -> None:
        """Simulate a clap detection event for testing."""
        if self._on_clap:
            self._on_clap()
        logger.debug("Clap detected (simulated)")

    @property
    def listening(self) -> bool:
        return self._listening

    def __repr__(self) -> str:
        return f"ClapDetector(threshold={self.threshold})"
