"""Silero VAD (Voice Activity Detection) wrapper — real ONNX inference.

Always-listening, lightweight, runs locally on CPU.
Supports the resource-constrained Toshiba T350 target.

Model: https://github.com/snakers4/silero-vad
Uses the ONNX export for fast CPU inference via onnxruntime.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


_SILERO_MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
_DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_VALID_SAMPLE_RATES = (8000, 16000)
_VALID_FRAME_SIZES = (512, 1600)  # samples per frame for 16kHz and 8kHz


# ─── State ─────────────────────────────────────────────────────────────────

class SpeechState(Enum):
    IDLE = auto()       # No speech detected recently
    SPEAKING = auto()   # Currently in utterance
    SILENCE = auto()    # Speech just ended (post-utterance silence)


@dataclass
class VADResult:
    """Result of processing one audio frame through VAD."""
    is_speech: bool
    speech_prob: float       # raw model output (0..1)
    state: SpeechState
    silence_duration_s: float  # seconds since last speech
    utterance_duration_s: float  # seconds of current utterance
    frame_time_s: float      # timestamp of this frame


# ─── Default config ────────────────────────────────────────────────────────

_DEFAULT_CONFIG = {
    "threshold": 0.5,
    "min_speech_duration_ms": 100,
    "min_silence_duration_ms": 500,
    "sample_rate": 16000,
    "frame_size": 512,
}


# ─── VAD ───────────────────────────────────────────────────────────────────

class VAD:
    """Voice Activity Detector using Silero VAD (ONNX, CPU)."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = {**_DEFAULT_CONFIG, **(config or {})}

        self.threshold: float = float(cfg["threshold"])
        self.min_speech_duration_ms: int = int(cfg.get("min_speech_duration_ms", 100))
        self.min_silence_duration_ms: int = int(cfg.get("min_silence_duration_ms", 500))
        self.sample_rate: int = int(cfg.get("sample_rate", 16000))
        self.frame_size: int = int(cfg.get("frame_size", 512))

        # Validate
        if self.sample_rate not in _VALID_SAMPLE_RATES:
            raise ValueError(f"Sample rate must be one of {_VALID_SAMPLE_RATES}, got {self.sample_rate}")
        if self.frame_size not in _VALID_FRAME_SIZES:
            raise ValueError(f"Frame size must be one of {_VALID_FRAME_SIZES}, got {self.frame_size}")

        self._ort_session = None
        self._loaded = False
        self._hc = None  # Silero context state (nested list)

        # State tracking
        self._speech_state = SpeechState.IDLE
        self._speech_start_time: float | None = None
        self._speech_end_time: float | None = None
        self._last_speech_time: float | None = None
        self._consecutive_speech_frames: int = 0
        self._consecutive_silence_frames: int = 0

    # ── Model lifecycle ───────────────────────────────────────────────

    def load_model(self, model_path: str | Path | None = None) -> None:
        """Download (if needed) and load the Silero VAD ONNX model.

        Args:
            model_path: Path to silero_vad.onnx. Downloads to models/ if None.
        """
        if self._loaded:
            return

        if model_path is None:
            model_dir = _DEFAULT_MODEL_DIR
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "silero_vad.onnx"
            if not model_path.exists():
                self._download_model(model_path)

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Silero VAD model not found at {model_path}. "
                "Download it manually or call VAD.load_model()."
            )

        import onnxruntime as ort

        # Use CPU execution provider (no GPU on T350)
        self._ort_session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        # Reset internal state
        self._reset_state()

        self._loaded = True
        logger.info("Silero VAD loaded from %s (ONNX, CPU)", model_path)

    def _reset_state(self) -> None:
        """Reset Silero's internal context state."""
        if self._ort_session is None:
            return
        # Silero context: 2D list of shape (2, 1, 64) or similar
        # We use zeros as initial state
        self._hc = [
            np.zeros((1, 1, 64), dtype=np.float32),
            np.zeros((1, 1, 64), dtype=np.float32),
        ]

    @staticmethod
    def _download_model(dest: Path) -> None:
        """Download the Silero VAD ONNX model from GitHub."""
        import urllib.request

        logger.info("Downloading Silero VAD model from %s ...", _SILERO_MODEL_URL)
        urllib.request.urlretrieve(_SILERO_MODEL_URL, dest)
        logger.info("Silero VAD model downloaded to %s", dest)

    # ── Core inference ────────────────────────────────────────────────

    def process_frame(self, audio_frame: np.ndarray, timestamp: float | None = None) -> VADResult:
        """Process a single audio frame through VAD.

        Args:
            audio_frame: 1D numpy array of float32 samples (16kHz mono).
            timestamp: Current time in seconds. Defaults to time.time().

        Returns:
            VADResult with is_speech, probability, and state info.
        """
        if not self._loaded:
            raise RuntimeError("VAD model not loaded. Call load_model() first.")

        now = timestamp if timestamp is not None else time.time()

        # Prepare input: Silero expects shape (1, T) float32
        if audio_frame.ndim == 1:
            audio_frame = audio_frame.reshape(1, -1)
        frame = audio_frame.astype(np.float32)

        # Run inference
        ort_inputs = {
            "input": frame,
            "sr": np.array(self.sample_rate, dtype=np.int64),
            "state": self._hc,
        }
        out, self._hc = self._ort_session.run(None, ort_inputs)
        speech_prob = float(out[0][0])

        # Apply threshold
        is_speech = speech_prob >= self.threshold

        # Update state tracking
        self._update_state(is_speech, now)

        # Compute utterance duration
        utterance_duration_s = 0.0
        if self._speech_start_time is not None and self._speech_state == SpeechState.SPEAKING:
            utterance_duration_s = now - self._speech_start_time

        # Silence duration since last speech
        silence_duration_s = 0.0
        if self._last_speech_time is not None and not is_speech:
            silence_duration_s = now - self._last_speech_time

        return VADResult(
            is_speech=is_speech,
            speech_prob=speech_prob,
            state=self._speech_state,
            silence_duration_s=silence_duration_s,
            utterance_duration_s=utterance_duration_s,
            frame_time_s=now,
        )

    # ── State machine ─────────────────────────────────────────────────

    def _update_state(self, is_speech: bool, now: float) -> None:
        """Update the internal speech/silence state machine."""
        if is_speech:
            self._consecutive_speech_frames += 1
            self._consecutive_silence_frames = 0
            self._last_speech_time = now

            # IDLE → SPEAKING (after min speech duration)
            if self._speech_state == SpeechState.IDLE:
                frame_duration_ms = (self.frame_size / self.sample_rate) * 1000
                if self._consecutive_speech_frames * frame_duration_ms >= self.min_speech_duration_ms:
                    self._speech_state = SpeechState.SPEAKING
                    self._speech_start_time = now
                    logger.debug("VAD: speech started")
            elif self._speech_state == SpeechState.SILENCE:
                # User resumed speaking — cancel the silence state
                self._speech_state = SpeechState.SPEAKING
                logger.debug("VAD: speech resumed")
        else:
            self._consecutive_silence_frames += 1
            self._consecutive_speech_frames = 0

            frame_duration_ms = (self.frame_size / self.sample_rate) * 1000
            silence_ms = self._consecutive_silence_frames * frame_duration_ms

            # SPEAKING → SILENCE (after min silence duration)
            if self._speech_state == SpeechState.SPEAKING and silence_ms >= self.min_silence_duration_ms:
                self._speech_state = SpeechState.SILENCE
                self._speech_end_time = now
                logger.debug("VAD: silence started")

    # ── Stream processing ─────────────────────────────────────────────

    def process_stream(
        self,
        audio_stream: np.ndarray,
        on_result: Callable[[VADResult], None] | None = None,
    ) -> list[VADResult]:
        """Process a continuous audio array frame-by-frame.

        Args:
            audio_stream: 1D numpy array of float32 audio samples (16kHz).
            on_result: Optional callback for each frame result.

        Returns:
            List of VADResult for each frame.
        """
        results: list[VADResult] = []
        frame_samples = self.frame_size
        num_frames = len(audio_stream) // frame_samples

        for i in range(num_frames):
            start = i * frame_samples
            end = start + frame_samples
            frame = audio_stream[start:end]
            result = self.process_frame(frame)
            results.append(result)
            if on_result:
                on_result(result)

        return results

    # ── State queries ─────────────────────────────────────────────────

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def speech_state(self) -> SpeechState:
        return self._speech_state

    def reset(self) -> None:
        """Reset VAD internal state (call when a new utterance begins)."""
        self._speech_state = SpeechState.IDLE
        self._speech_start_time = None
        self._speech_end_time = None
        self._last_speech_time = None
        self._consecutive_speech_frames = 0
        self._consecutive_silence_frames = 0
        self._reset_state()

    def __repr__(self) -> str:
        return (
            f"VAD(threshold={self.threshold}, loaded={self._loaded}, "
            f"state={self._speech_state.name})"
        )
