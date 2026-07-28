"""STT (Speech-to-Text) router — real provider implementations.

Config-driven provider selection:
  - "groq"  → Groq Whisper API (default, lighter on T350)
  - "local" → faster-whisper (local CPU, heavier)

Usage:
    stt = STT(config)
    text = stt.transcribe(audio_bytes)
    print(text)
"""

from __future__ import annotations

import io
import logging
import os
import wave
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ─── Helpers ───────────────────────────────────────────────────────────────

def _ensure_wav_bytes(audio_data: bytes | np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert raw PCM data to WAV bytes if needed. Groq API needs WAV format."""
    if isinstance(audio_data, np.ndarray):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes((audio_data * 32767).astype(np.int16).tobytes())
        return buf.getvalue()
    return audio_data


# ─── Groq Provider ─────────────────────────────────────────────────────────

class GroqProvider:
    """STT via Groq Whisper API (real)."""

    def __init__(self, model: str, api_key: str | None = None) -> None:
        self.model = model or "whisper-large-v3"
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self._client = None

    def _get_client(self):
        """Lazy import + init of Groq client."""
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=self.api_key)
        return self._client

    def transcribe(self, audio_data: bytes | np.ndarray) -> str | None:
        """Transcribe audio via Groq Whisper API.

        Args:
            audio_data: Raw PCM or WAV bytes, or numpy array (16kHz mono).

        Returns:
            Transcribed text string, or None if empty/no speech.
        """
        if not self.api_key:
            logger.warning("GROQ_API_KEY not set — cannot use Groq STT")
            return None

        # Convert to WAV bytes if needed
        wav_bytes = _ensure_wav_bytes(audio_data)

        client = self._get_client()
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "audio.wav"

        response = client.audio.transcriptions.create(
            model=self.model,
            file=audio_file,
            response_format="text",
        )

        text = str(response).strip()
        logger.debug("Groq STT: transcribed %d bytes → \"%s\"", len(wav_bytes), text[:80])
        return text if text else None


# ─── Local (faster-whisper) Provider ───────────────────────────────────────

class LocalProvider:
    """STT via faster-whisper (runs locally on CPU).

    NOTE: faster-whisper model loading is RAM-intensive.
    The 'base' model uses ~1GB RAM. On T350 (~5.7GB total), this
    competes with XTTS and other services. Use with caution.
    """

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size or "base"
        self._model = None

    def _get_model(self):
        """Lazy load faster-whisper model."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise ImportError(
                    "faster-whisper not installed. "
                    "Run: pip install faster-whisper"
                )
            logger.info("Loading faster-whisper model '%s' (CPU)...", self.model_size)
            self._model = WhisperModel(self.model_size, device="cpu", cpu_threads=4)
            logger.info("faster-whisper model loaded")
        return self._model

    def transcribe(self, audio_data: bytes | np.ndarray) -> str | None:
        """Transcribe audio using local faster-whisper model.

        Args:
            audio_data: Raw PCM bytes or numpy array (16kHz mono).

        Returns:
            Transcribed text string, or None if empty.
        """
        model = self._get_model()

        # Ensure numpy array
        if isinstance(audio_data, bytes):
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32767.0
        else:
            audio_array = audio_data.astype(np.float32)

        segments, info = model.transcribe(audio_array, beam_size=5)

        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        full_text = " ".join(text_parts)
        logger.debug("Local STT: transcribed → \"%s\"", full_text[:80])
        return full_text if full_text else None


# ─── Router ────────────────────────────────────────────────────────────────

class STT:
    """Speech-to-Text router — selects provider based on config."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.provider_name: str = config.get("provider", "groq")
        self.sample_rate: int = int(config.get("sample_rate", 16000))
        self._provider: GroqProvider | LocalProvider | None = None

        if self.provider_name == "groq":
            self._provider = GroqProvider(
                model=config.get("model", "whisper-large-v3"),
            )
        elif self.provider_name == "local":
            self._provider = LocalProvider(
                model_size=config.get("local_model_size", "base"),
            )
        else:
            raise ValueError(
                f"Unknown STT provider: {self.provider_name}. "
                "Supported: 'groq', 'local'."
            )

        logger.info("STT initialized: provider=%s", self.provider_name)

    def transcribe(self, audio_data: bytes | np.ndarray) -> str | None:
        """Transcribe audio to text.

        Args:
            audio_data: Raw PCM audio bytes or numpy array (16 kHz mono).

        Returns:
            Transcribed text, or None if no speech detected.
        """
        if self._provider is None:
            raise RuntimeError("STT provider not initialized.")
        return self._provider.transcribe(audio_data)

    @property
    def provider(self) -> str:
        return self.provider_name

    @property
    def supports_streaming(self) -> bool:
        """Whether this provider supports incremental/streaming transcription.

        Both Groq Whisper API and faster-whisper are batch-only — they
        require the full utterance audio before returning text. This means
        punctuation-detection and char-threshold endpointing in the
        EndpointClassifier are gated on a streaming STT backend being added.
        Until then, only silence-timeout endpointing is active.
        """
        return False

    def __repr__(self) -> str:
        return f"STT(provider={self.provider_name})"
