"""Endpoint classifier — determines if the user has finished speaking.

Fires at natural pause points:
  - Punctuation-like breaks (sentence end)
  - Short silence blips (~200–300ms)
  - Every N new characters, whichever comes first

Layered silence handling (also used by pipeline for downstream decisions):
  | Silence | Confidence | Behavior                    |
  |---------|------------|-----------------------------|
  | <~1s    | —          | Normal speech rhythm        |
  | 1.5–2.5s | Low      | Light nudge (cue, not brain)|
  | 4–5s+   | Unresolved | Explicit check-in           |

Usage:
    classifier = EndpointClassifier(config)
    classifier.add_audio(audio_frame)       # continuous feeding
    classifier.add_transcript_chars(text)   # as STT produces them

    if classifier.should_endpoint():
        utterance = classifier.flush()
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── Confidence levels ─────────────────────────────────────────────────────

class Confidence:
    """Normalised confidence that the user has finished speaking (0..1)."""
    LOW = 0.3
    MODERATE = 0.6
    HIGH = 0.85
    VERY_HIGH = 0.95


# ─── Silence tier ─────────────────────────────────────────────────────────

@dataclass
class SilenceTier:
    """One row in the layered-silence table."""
    label: str
    silence_range_s: tuple[float, float]  # (min_s, max_s) — max is exclusive
    confidence_threshold: float  # min confidence to act
    action: str  # "nothing" | "nudge" | "checkin" | "endpoint"


# Table from MVP §3.1
#   <1s:      nothing (normal speech rhythm)
#   1.5-2.5s: nudge (light) — low confidence
#   4-5s+:    check-in — unresolved
_SILENCE_TIERS: list[SilenceTier] = [
    SilenceTier("normal",       (0.0, 0.8),           0.0,                    "nothing"),
    SilenceTier("nudge",        (0.8, 1.5),            Confidence.LOW,        "nudge"),
    SilenceTier("endpoint",     (1.5, 4.0),            Confidence.LOW,        "nothing"),
    SilenceTier("checkin",      (4.0, float("inf")),   0.0,                    "checkin"),
]


# ─── Public types ─────────────────────────────────────────────────────────

@dataclass
class ClassifierResult:
    """Result of one endpoint classifier evaluation."""
    should_endpoint: bool = False
    confidence: float = 0.0
    reason: str = ""  # "silence" | "char_threshold" | "punctuation" | "checkin" | "nudge"
    silence_duration_s: float = 0.0
    utterance_text: str = ""
    tier_action: str = "nothing"


# ─── Default config ───────────────────────────────────────────────────────

_DEFAULT_CONFIG = {
    "min_silence_ms": 250,
    "max_characters": 50,
    "confidence_threshold": 0.55,
    "punctuation_chars": {".", "!", "?", "\n"},
    "nudge_cooldown_s": 8.0,  # don't nudge again within this window
}


# ─── Classifier ───────────────────────────────────────────────────────────

class EndpointClassifier:
    """Determines when to endpoint an utterance.

    Thread-safe if used from a single reader thread (the pipeline loop).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = {**_DEFAULT_CONFIG, **(config or {})}

        self.min_silence_ms: int = int(cfg["min_silence_ms"])
        self.max_characters: int = int(cfg["max_characters"])
        self.confidence_threshold: float = float(cfg["confidence_threshold"])
        self.punctuation_chars: set[str] = set(cfg.get("punctuation_chars", {".", "!", "?", "\n"}))
        self.nudge_cooldown_s: float = float(cfg.get("nudge_cooldown_s", 8.0))

        # State
        self._utterance_chars: list[str] = []
        self._last_speech_time: float | None = None
        self._utterance_start_time: float | None = None
        self._last_nudge_time: float = 0.0
        self._silence_counter_s: float = 0.0
        self._in_utterance: bool = False

    # ── Feed methods ──────────────────────────────────────────────────

    def add_audio(self, audio_frame: object, is_speech: bool, timestamp: float | None = None) -> None:
        """Feed an audio frame's VAD result.

        Args:
            audio_frame: Raw audio data (unused, kept for future feature extraction).
            is_speech: Whether VAD detected speech in this frame.
            timestamp: Current time (seconds). Defaults to time.time().
        """
        now = timestamp if timestamp is not None else time.time()

        if is_speech:
            self._silence_counter_s = 0.0
            if not self._in_utterance:
                self._in_utterance = True
                self._utterance_start_time = now
            self._last_speech_time = now
        else:
            if self._last_speech_time is not None:
                self._silence_counter_s = now - self._last_speech_time

    def add_transcript_chars(self, text: str) -> None:
        """Feed characters as STT produces them (for char-threshold endpointing)."""
        self._utterance_chars.extend(text)

    # ── Evaluation ────────────────────────────────────────────────────

    def evaluate(self, timestamp: float | None = None) -> ClassifierResult:
        """Evaluate whether the current utterance should be endpointed.

        Returns a ClassifierResult with the decision, reasoning, and confidence.
        """
        now = timestamp if timestamp is not None else time.time()
        result = ClassifierResult()

        if not self._in_utterance or self._last_speech_time is None:
            return result

        silence_s = now - self._last_speech_time
        result.silence_duration_s = silence_s
        result.utterance_text = "".join(self._utterance_chars)

        # Determine silence tier
        tier = self._match_silence_tier(silence_s)
        result.tier_action = tier.action

        # Compute confidence
        confidence = self._compute_confidence(silence_s, result.utterance_text)
        result.confidence = confidence

        # ── Decision logic ────────────────────────────────────────────

        # 1. Check-in: long silence, any confidence
        if tier.action == "checkin":
            result.should_endpoint = True
            result.reason = "checkin"
            logger.info("Endpoint: check-in triggered (%.1fs silence)", silence_s)
            return result

        # 2. Char threshold: if we have enough text, endpoint
        if self.max_characters > 0 and len(self._utterance_chars) >= self.max_characters:
            result.should_endpoint = True
            result.reason = "char_threshold"
            logger.info("Endpoint: char threshold (%d chars)", len(self._utterance_chars))
            return result

        # 3. Punctuation detected at end of current text
        if result.utterance_text and result.utterance_text[-1] in self.punctuation_chars:
            if silence_s >= (self.min_silence_ms / 1000.0):
                result.should_endpoint = True
                result.reason = "punctuation"
                logger.info("Endpoint: punctuation + silence")
                return result

        # 4. Silence-based endpoint (classic VAD timeout)
        if silence_s >= (self.min_silence_ms / 1000.0) and confidence >= self.confidence_threshold:
            result.should_endpoint = True
            result.reason = "silence"
            logger.info("Endpoint: silence (%.0fms, confidence=%.2f)", silence_s * 1000, confidence)
            return result

        # 5. Nudge: low-confidence long silence (don't endpoint, just flag)
        if tier.action == "nudge" and confidence >= tier.confidence_threshold:
            if now - self._last_nudge_time > self.nudge_cooldown_s:
                self._last_nudge_time = now
                result.reason = "nudge"
                logger.info("Nudge level reached (%.1fs silence, confidence=%.2f)", silence_s, confidence)
                # Do NOT endpoint — just flag for the pipeline to cue

        return result

    # ── Flush ─────────────────────────────────────────────────────────

    def flush(self) -> str:
        """Reset utterance state and return the captured text."""
        text = "".join(self._utterance_chars)
        self._utterance_chars.clear()
        self._last_speech_time = None
        self._utterance_start_time = None
        self._in_utterance = False
        self._silence_counter_s = 0.0
        return text

    def is_in_utterance(self) -> bool:
        return self._in_utterance

    def current_silence_s(self) -> float:
        return self._silence_counter_s

    # ── Internal ──────────────────────────────────────────────────────

    def _compute_confidence(self, silence_s: float, text: str) -> float:
        """Compute confidence that user is done speaking.

        Factors:
          - Silence duration (longer = higher confidence)
          - Trailing punctuation (strong signal)
          - Utterance length (very short utterances = lower confidence)
          - Recent speech cadence (placeholder for future)
        """
        confidence = 0.0

        # Silence duration factor (0..0.7)
        silence_factor = min(silence_s / 2.5, 1.0) * 0.7
        confidence += silence_factor

        # Punctuation factor (0..0.3)
        if text and text[-1] in self.punctuation_chars:
            confidence += 0.3

        # Length factor: short utterances get penalty (0..0.1)
        if len(text) >= 10:
            confidence += 0.1
        elif len(text) >= 3:
            confidence += 0.05

        return min(confidence, 1.0)

    @staticmethod
    def _match_silence_tier(silence_s: float) -> SilenceTier:
        for tier in _SILENCE_TIERS:
            lo, hi = tier.silence_range_s
            if lo <= silence_s < hi:
                return tier
        return _SILENCE_TIERS[-1]  # fallback

    def reset(self) -> None:
        """Full reset (e.g., on wake word)."""
        self._utterance_chars.clear()
        self._last_speech_time = None
        self._utterance_start_time = None
        self._last_nudge_time = 0.0
        self._silence_counter_s = 0.0
        self._in_utterance = False

    def __repr__(self) -> str:
        return (
            f"EndpointClassifier(silence={self._silence_counter_s:.2f}s, "
            f"in_utterance={self._in_utterance}, "
            f"chars={len(self._utterance_chars)})"
        )
