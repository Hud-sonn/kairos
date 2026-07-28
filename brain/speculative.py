"""Speculative reasoning — fires when endpoint confidence is high.

The brain starts drafting a response before the user fully stops speaking.
If the user resumes, the draft is discarded and the reasoner resets.

Architecture:
  ┌──────────────┐   high confidence    ┌──────────────────┐
  │  Classifier  │ ────────────────────→│  Speculative      │
  │              │                      │  Reasoner         │
  │  80% sure    │                      │  ┌─ draft thread  │
  │  user done   │                      │  └─ cancellation  │
  └──────────────┘                      └────────┬─────────┘
                                                  │
                                     ┌────────────┴────────────┐
                                     │                         │
                                     ▼                         ▼
                               User resumes              User done
                               → cancel draft          → use draft
                                     │                         │
                                     ▼                         ▼
                               Reset state           Return to pipeline
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

logger = logging.getLogger(__name__)


class SpeculativeState(Enum):
    IDLE = auto()
    DRAFTING = auto()
    DRAFT_READY = auto()
    COMMITTED = auto()
    CANCELLED = auto()


@dataclass
class SpeculativeDraft:
    """A speculative response draft."""
    text: str = ""
    confidence: float = 0.0
    elapsed_s: float = 0.0
    cancelled: bool = False
    state: SpeculativeState = SpeculativeState.IDLE


_DEFAULT_CONFIG = {
    "aggressiveness": 0.7,       # 0..1 threshold for firing speculation
    "max_draft_chars": 500,      # truncate drafts to this
    "timeout_s": 5.0,            # abandon speculation after this
    "min_confidence_to_fire": 0.75,  # classifier confidence needed to speculatively fire
}


class SpeculativeReasoner:
    """Manages speculative reasoning with cancellation support.

    Each speculation attempt gets its own threading.Event to prevent
    a late-finishing stale thread from overwriting a newer draft.

    Usage:
        reasoner = SpeculativeReasoner(router, config)

        # Called by pipeline when classifier confidence is high
        draft = reasoner.start_speculation(context_text, confidence)

        # If user resumes speaking:
        reasoner.cancel()

        # If user is done:
        final = reasoner.commit()  # or reasoner.draft if still drafting
    """

    def __init__(
        self,
        brain_router: Any | None = None,   # ReasoningRouter — optional, can be set later
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = {**_DEFAULT_CONFIG, **(config or {})}

        self.brain_router = brain_router
        self.aggressiveness: float = float(cfg["aggressiveness"])
        self.max_draft_chars: int = int(cfg["max_draft_chars"])
        self.timeout_s: float = float(cfg["timeout_s"])
        self.min_confidence_to_fire: float = float(cfg["min_confidence_to_fire"])

        self._draft = SpeculativeDraft()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._on_draft_ready: Callable[[SpeculativeDraft], None] | None = None

    # ── Public API ────────────────────────────────────────────────────

    def should_fire(self, classifier_confidence: float) -> bool:
        """Return True if we should start speculating.

        Threshold is modulated by aggressiveness:
          At aggressiveness=1.0 (max):  threshold = min_confidence_to_fire
          At aggressiveness=0.0 (min):  threshold = 1.0 (never fires)

          effective_threshold = min_confidence + (1 - aggro) * (1 - min_confidence)

        Higher aggressiveness = lower bar to fire.
        """
        effective_threshold = self.min_confidence_to_fire + (1.0 - self.aggressiveness) * (1.0 - self.min_confidence_to_fire)
        should = classifier_confidence >= effective_threshold
        if should:
            logger.debug(
                "Speculative should_fire: confidence=%.2f ≥ threshold=%.2f (aggro=%.1f)",
                classifier_confidence, effective_threshold, self.aggressiveness,
            )
        return should

    def start_speculation(
        self,
        context_text: str,
        confidence: float,
        on_draft_ready: Callable[[SpeculativeDraft], None] | None = None,
    ) -> SpeculativeDraft:
        """Begin speculative response drafting in a background thread.

        Each call creates its own cancellation Event, so a late-finishing
        stale thread from a previous speculation cannot overwrite the
        current draft.

        Args:
            context_text: The partial utterance text so far.
            confidence: Classifier confidence that user is done.
            on_draft_ready: Called (from draft thread) when draft completes.

        Returns:
            The current draft (possibly still drafting).
        """
        # Cancel any existing speculation first
        self.cancel()

        # Create a fresh cancellation Event for THIS speculation
        cancel_event = threading.Event()

        with self._lock:
            self._draft = SpeculativeDraft(
                state=SpeculativeState.DRAFTING,
                confidence=confidence,
            )
            self._cancel_event = cancel_event
            self._on_draft_ready = on_draft_ready

        logger.info("Starting speculation (confidence=%.2f, aggro=%.1f)", confidence, self.aggressiveness)

        self._thread = threading.Thread(
            target=self._draft_worker,
            args=(context_text, cancel_event),
            name="speculative-draft",
            daemon=True,
        )
        self._thread.start()
        return self._draft

    def cancel(self) -> None:
        """Cancel any in-flight speculation. Called when user resumes speaking."""
        cancel_event = getattr(self, '_cancel_event', None)
        if cancel_event:
            cancel_event.set()
        with self._lock:
            if self._draft.state in (SpeculativeState.DRAFTING, SpeculativeState.DRAFT_READY):
                self._draft.state = SpeculativeState.CANCELLED
                self._draft.cancelled = True
                logger.debug("Speculation cancelled — user resumed speaking")

    def commit(self) -> SpeculativeDraft | None:
        """Commit the current draft (user is confirmed done).

        Returns the draft if ready, None if it was cancelled or never started.
        """
        with self._lock:
            if self._draft.cancelled:
                return None
            if self._draft.state == SpeculativeState.DRAFT_READY:
                self._draft.state = SpeculativeState.COMMITTED
                logger.info("Speculative draft committed (%d chars)", len(self._draft.text))
                return self._draft
            if self._draft.state == SpeculativeState.DRAFTING:
                # Still drafting — mark as committed, caller gets what's available
                self._draft.state = SpeculativeState.COMMITTED
                return self._draft
            # IDLE — no speculation was started
            return None

    @property
    def draft(self) -> SpeculativeDraft:
        return self._draft

    @property
    def is_speculating(self) -> bool:
        return self._draft.state in (SpeculativeState.DRAFTING, SpeculativeState.DRAFT_READY)

    @property
    def has_draft(self) -> bool:
        return self._draft.state == SpeculativeState.DRAFT_READY

    def set_brain_router(self, router: Any) -> None:
        self.brain_router = router

    # ── Internal ──────────────────────────────────────────────────────

    def _draft_worker(self, context_text: str, cancel_event: threading.Event) -> None:
        """Background thread: calls the brain router to draft a response.

        Args:
            context_text: The partial utterance to draft from.
            cancel_event: Per-speculation Event — if set, this worker
                discards its result regardless of self._cancel_event.
        """
        start = time.time()
        draft_text = ""

        try:
            if self.brain_router is not None and not cancel_event.is_set():
                messages = [
                    {"role": "system", "content": "You are Kairos, an OS-level voice assistant. Draft a concise response based on what the user has said so far."},
                    {"role": "user", "content": context_text},
                ]
                result = self.brain_router.chat(messages, max_tokens=self.max_draft_chars)
                if result:
                    draft_text = result[:self.max_draft_chars]
            else:
                if not cancel_event.is_set():
                    import time as _time
                    _time.sleep(0.3)
                    draft_text = f"[speculative draft based on: {context_text[:100]}]"
        except Exception as exc:
            logger.warning("Speculative draft failed: %s", exc)
            draft_text = ""

        elapsed = time.time() - start

        # Only commit the draft if THIS speculation's event is not set
        # (not some newer speculation's cleared event)
        if not cancel_event.is_set():
            with self._lock:
                self._draft.text = draft_text
                self._draft.elapsed_s = elapsed
                self._draft.state = SpeculativeState.DRAFT_READY
                logger.info(
                    "Speculative draft ready (%d chars in %.1fs)",
                    len(draft_text), elapsed,
                )
                if self._on_draft_ready:
                    self._on_draft_ready(self._draft)
        else:
            logger.debug("Speculative draft discarded (cancelled after %.1fs)", elapsed)

    def reset(self) -> None:
        """Full reset."""
        self.cancel()
        with self._lock:
            self._draft = SpeculativeDraft()

    def __repr__(self) -> str:
        return (
            f"SpeculativeReasoner(state={self._draft.state.name}, "
            f"aggro={self.aggressiveness})"
        )
