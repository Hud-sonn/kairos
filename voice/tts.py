"""TTS (Text-to-Speech) — edge-tts (Microsoft Edge TTS API).

Lightweight, high-quality, no local model download.
Supports voice selection, rate/pitch tuning.
Async synthesis + interruptible playback for barge-in support.

Usage:
    tts = TTS(config)
    await tts.synthesize("Hello")  # returns WAV bytes
    tts.speak("Hello")             # synthesize + play (blocking)
    tts.stop()                     # barge-in: cut playback immediately
"""

from __future__ import annotations

import asyncio
import edge_tts
import io
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)


# Default voice — natural, clear, good for assistant use
_DEFAULT_VOICE = "en-US-JennyNeural"
_DEFAULT_RATE = "+0%"
_DEFAULT_VOLUME = "+0%"

# How long to wait for ffmpeg decode before timing out
_FFMPEG_TIMEOUT_S = 30.0


class TTS:
    """Text-to-Speech via edge-tts (Microsoft Edge TTS API).

    Runs asynchronously for synthesis, plays back via sounddevice.
    Supports interruptible playback for barge-in.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}

        self.provider: str = cfg.get("provider", "edge-tts")
        self.voice: str = cfg.get("voice", _DEFAULT_VOICE)
        self.rate: str = cfg.get("rate", _DEFAULT_RATE)
        self.volume: str = cfg.get("volume", _DEFAULT_VOLUME)
        self.language: str = cfg.get("language", "en")

        self._playing = False
        self._play_thread: threading.Thread | None = None

        if self.provider not in ("edge-tts", "xtts"):
            logger.warning(
                "Unknown TTS provider '%s', falling back to edge-tts",
                self.provider,
            )
            self.provider = "edge-tts"

        logger.info("TTS initialized: provider=%s voice=%s", self.provider, self.voice)

    # ── Synthesis ─────────────────────────────────────────────────────

    async def synthesize_async(self, text: str) -> bytes:
        """Synthesize text to WAV audio bytes (16kHz mono 16-bit PCM).

        Args:
            text: Text to speak.

        Returns:
            WAV bytes, or empty bytes on failure.
        """
        if not text:
            return b""

        try:
            # 1. Stream MP3 from edge-tts
            communicate = edge_tts.Communicate(
                text,
                self.voice,
                rate=self.rate,
                volume=self.volume,
            )
            mp3_chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_chunks.append(chunk["data"])

            if not mp3_chunks:
                logger.warning("edge-tts returned no audio for: %s", text[:60])
                return b""

            mp3_data = b"".join(mp3_chunks)
            logger.debug(
                "edge-tts: synthesized %d chars → %d bytes MP3",
                len(text), len(mp3_data),
            )

            # 2. Decode MP3 → WAV via ffmpeg
            wav_data = self._decode_to_wav(mp3_data)
            return wav_data

        except Exception as exc:
            logger.error("TTS synthesis failed: %s", exc, exc_info=True)
            return b""

    def synthesize(self, text: str) -> bytes:
        """Synchronous wrapper for synthesize_async."""
        return asyncio.run(self.synthesize_async(text))

    # ── Playback ──────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """Synthesize and play text-to-speech. Blocks until done or interrupted.

        This is the main entry point used by the pipeline.
        The pipeline can call stop() from another thread to barge-in.
        """
        if not text:
            return

        wav_data = self.synthesize(text)
        if not wav_data:
            return

        self._play_wav(wav_data)

    def speak_nonblocking(self, text: str) -> threading.Thread:
        """Synthesize and play in a background thread. Returns the thread.

        Used when the pipeline wants to continue processing while TTS plays.
        """
        thread = threading.Thread(
            target=self.speak,
            args=(text,),
            name="tts-playback",
            daemon=True,
        )
        thread.start()
        self._play_thread = thread
        return thread

    def stop(self) -> None:
        """Immediately stop playback (barge-in)."""
        if self._playing:
            logger.debug("TTS: playback interrupted (barge-in)")
            sd.stop()
            self._playing = False

    @property
    def is_playing(self) -> bool:
        return self._playing

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Wait for current playback to finish."""
        if self._play_thread and self._play_thread.is_alive():
            self._play_thread.join(timeout=timeout)

    # ── Internal ──────────────────────────────────────────────────────

    def _play_wav(self, wav_data: bytes) -> None:
        """Play WAV bytes through system audio via sounddevice.

        Checks a stop flag at regular intervals to support barge-in.
        """
        try:
            # Read WAV with soundfile
            with io.BytesIO(wav_data) as buf:
                data, samplerate = sf.read(buf)

            if data.size == 0:
                return

            # Play via sounddevice
            self._playing = True
            sd.play(data, samplerate)

            # Wait for playback with interruption check
            duration_s = len(data) / samplerate
            check_interval = 0.05  # 50ms — responsive enough for barge-in
            elapsed = 0.0

            while elapsed < duration_s:
                if not self._playing:  # stop() was called
                    sd.stop()
                    return
                time.sleep(check_interval)
                elapsed += check_interval

        except Exception as exc:
            logger.error("TTS playback error: %s", exc, exc_info=True)
        finally:
            self._playing = False

    @staticmethod
    def _decode_to_wav(mp3_data: bytes) -> bytes:
        """Decode MP3 bytes to WAV bytes using ffmpeg.

        Args:
            mp3_data: Raw MP3 audio bytes.

        Returns:
            WAV bytes (16kHz, mono, 16-bit PCM).
        """
        if not mp3_data:
            return b""

        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0",         # read MP3 from stdin
                    "-f", "wav",             # output WAV format
                    "-acodec", "pcm_s16le",  # 16-bit PCM
                    "-ac", "1",              # mono
                    "-ar", "16000",          # 16kHz sample rate
                    "pipe:1",                # write WAV to stdout
                ],
                input=mp3_data,
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT_S,
            )

            if proc.returncode != 0:
                logger.error("ffmpeg decode error: %s", proc.stderr.decode(errors="replace"))
                return mp3_data  # fallback: return raw MP3 (playback will fail gracefully)

            return proc.stdout

        except FileNotFoundError:
            logger.warning("ffmpeg not found — install it for MP3→WAV decoding")
            return mp3_data
        except subprocess.TimeoutExpired:
            logger.error("ffmpeg decode timed out after %ds", _FFMPEG_TIMEOUT_S)
            return b""
        except Exception as exc:
            logger.error("ffmpeg decode error: %s", exc)
            return b""

    def __repr__(self) -> str:
        return f"TTS(provider={self.provider}, voice={self.voice})"
