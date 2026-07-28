"""Voice pipeline orchestrator — Phase 2.

Full-duplex voice pipeline:
  VAD → EndpointClassifier → SpeculativeReasoner → STT → Brain → TTS
                    ↑                                    │
                    └────────── Barge-in ────────────────┘

All components are config-driven, no hardcoded values.
Mic capture via sounddevice, TTS via edge-tts.

Usage:
    pipeline = VoicePipeline(config)
    await pipeline.start()
    ...
    pipeline.stop()
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from voice.vad import VAD, SpeechState
from voice.stt import STT
from voice.tts import TTS
from voice.endpoint_classifier import EndpointClassifier, ClassifierResult
from brain.speculative import SpeculativeReasoner, SpeculativeDraft
from brain.router import ReasoningRouter
from memory.injector import MemoryInjector
from memory.session import SessionMemory
from memory.persistent import PersistentMemory
from memory.obsidian import ObsidianWriter
from os_control.context_provider import ScreenContextProvider
from os_control.action_parser import OSActionParser

logger = logging.getLogger(__name__)


# ─── Constants ─────────────────────────────────────────────────────────────

_AUDIO_CHANNELS = 1
_AUDIO_DTYPE = np.float32
_NUDGE_SOUND_PATH = None           # TODO: add a short chime wav for nudges
_CHECKIN_PHRASE = "You good? Go on."


# ─── States ────────────────────────────────────────────────────────────────

class PipelineStatus(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    BARGE_IN = "barge-in"
    ERROR = "error"


@dataclass
class PipelineState:
    """Observable pipeline state."""
    status: PipelineStatus = PipelineStatus.IDLE
    transcript: str = ""
    response: str = ""
    is_speculating: bool = False
    silence_duration_s: float = 0.0
    error: str | None = None
    timestamp: float = 0.0


# ─── Default Config ───────────────────────────────────────────────────────

_DEFAULT_CONFIG: dict[str, Any] = {
    "sample_rate": 16000,
    "frame_size": 512,
    "input_device_index": None,
    "vad": {},
    "stt": {"provider": "groq", "model": "whisper-large-v3"},
    "tts": {"provider": "edge-tts", "voice": "en-US-JennyNeural"},
    "reasoning": {"provider": "groq", "model": "llama-3.3-70b-versatile"},
    "endpoint": {},
    "speculative": {"aggressiveness": 0.7},
    "barge_in_enabled": True,
}


# ─── Pipeline ──────────────────────────────────────────────────────────────

class VoicePipeline:
    """Full-duplex voice pipeline orchestrator.

    Threading model:
      - Audio capture:  sounddevice InputStream callback → audio_queue (deque)
      - Main loop:      pipeline thread reads audio_queue, runs VAD/classifier/STT/TTS
      - Speculative:    separate thread (managed by SpeculativeReasoner)
      - TTS playback:   blocking in main loop (can be interrupted by stop())

    Barge-in:
      - VAD continues processing during TTS playback
      - If speech detected → sd.stop() cuts TTS, pipeline restarts listening
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        vad: VAD | None = None,
        stt: STT | None = None,
        tts: TTS | None = None,
        brain: ReasoningRouter | None = None,
        memory: MemoryInjector | None = None,
        on_state_change: Callable[[PipelineState], None] | None = None,
    ) -> None:
        cfg: dict[str, Any] = {**_DEFAULT_CONFIG, **(config or {})}
        self._cfg = cfg

        self.sample_rate: int = int(cfg.get("sample_rate", 16000))
        self.frame_size: int = int(cfg.get("frame_size", 512))
        self.input_device: int | None = cfg.get("input_device_index")
        self.barge_in_enabled: bool = bool(cfg.get("barge_in_enabled", True))

        # ── Sub-components ────────────────────────────────────────────
        vad_cfg = {**cfg.get("vad", {}), "sample_rate": self.sample_rate, "frame_size": self.frame_size}
        self.vad = vad or VAD(vad_cfg)

        self.classifier = EndpointClassifier(cfg.get("endpoint", {}))

        self.stt = stt or STT(cfg.get("stt", {}))

        self.tts = tts or TTS(cfg.get("tts", {}))

        self.brain = brain or ReasoningRouter(cfg.get("reasoning", {}))

        self.speculator = SpeculativeReasoner(
            brain_router=self.brain,
            config=cfg.get("speculative", {}),
        )

        # ── Memory ────────────────────────────────────────────────────
        mem_cfg = cfg.get("memory", {})
        self.memory = memory or MemoryInjector(
            session=SessionMemory(max_size=int(mem_cfg.get("session_max_size", 50))),
            persistent=PersistentMemory(
                db_path=mem_cfg.get("db_path") or None,
            ),
            obsidian=ObsidianWriter(
                vault_path=mem_cfg.get("obsidian_vault") or None,
            ),
        )
        self._enable_context_injection = bool(mem_cfg.get("enable_context_injection", True))

        # ── OS Control ─────────────────────────────────────────────────
        os_cfg = cfg.get("os_control", {})
        self._enable_os_control = bool(os_cfg.get("enable", True))
        self._enable_screen_context = bool(os_cfg.get("screen_context", True))
        self._screen_context_provider = ScreenContextProvider(
            max_windows=int(os_cfg.get("max_context_windows", 10)),
        )
        self._os_action_parser = OSActionParser()

        # ── Threading ─────────────────────────────────────────────────
        self._audio_queue: deque[np.ndarray] = deque()
        self._audio_lock = threading.Lock()
        self._running = False
        self._main_thread: threading.Thread | None = None
        self._audio_stream: sd.InputStream | None = None
        self._barge_in_event = threading.Event()

        # ── Utterance buffer ──────────────────────────────────────────
        self._utt_buffer: list[np.ndarray] = []
        self._utt_in_progress = False

        # ─── State ─────────────────────────────────────────────────────
        self._state = PipelineState()
        self._last_nudge_time: float = 0.0
        self._on_state_change = on_state_change

        # System prompt (used when routing to brain)
        self.system_prompt: str = (
            "You are Kairos, an OS-level voice assistant on Linux. "
            "Respond concisely and naturally, as if speaking aloud. "
            "Keep responses under 3 sentences unless the query requires detail."
        )

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the voice pipeline."""
        if self._running:
            logger.warning("VoicePipeline is already running")
            return

        # Load VAD model (downloads if needed)
        try:
            self.vad.load_model()
        except Exception as exc:
            logger.error("Failed to load VAD model: %s", exc)
            self._update_state(status=PipelineStatus.ERROR, error=str(exc))
            raise

        self._running = True
        self._main_thread = threading.Thread(
            target=self._run_loop,
            name="voice-pipeline",
            daemon=True,
        )
        self._main_thread.start()
        logger.info("Voice pipeline started")

    def stop(self) -> None:
        """Gracefully stop the voice pipeline."""
        self._running = False
        self.tts.stop()  # barge-in any active TTS
        self.speculator.cancel()

        # Close audio stream
        if self._audio_stream is not None:
            try:
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None

        if self._main_thread and self._main_thread.is_alive():
            self._main_thread.join(timeout=3.0)

        self._update_state(status=PipelineStatus.IDLE)
        logger.info("Voice pipeline stopped")

    @property
    def running(self) -> bool:
        return self._running

    @property
    def state(self) -> PipelineState:
        return self._state

    # ── Main loop ─────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        """Main pipeline loop — runs in a daemon thread."""
        logger.info("Pipeline main loop started")

        try:
            self._open_microphone()
        except Exception as exc:
            logger.error("Failed to open microphone: %s", exc)
            self._update_state(status=PipelineStatus.ERROR, error=str(exc))
            return

        self._update_state(status=PipelineStatus.LISTENING)

        while self._running:
            try:
                self._process_audio_frames()
                self._check_barge_in()
                result = self.classifier.evaluate()
                self._handle_classifier_result(result)
            except Exception as exc:
                logger.error("Pipeline error: %s", exc, exc_info=True)
                self._update_state(status=PipelineStatus.ERROR, error=str(exc))
                time.sleep(0.5)

    # ── Microphone ────────────────────────────────────────────────────

    def _open_microphone(self) -> None:
        """Open sounddevice InputStream with a callback."""
        self._audio_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=_AUDIO_CHANNELS,
            dtype=_AUDIO_DTYPE,
            device=self.input_device,
            blocksize=self.frame_size,
            callback=self._audio_callback,
        )
        self._audio_stream.start()
        dev_name = sd.query_devices(self.input_device, 'input')['name'] if self.input_device is not None else sd.query_devices(sd.default.device[0])['name']
        logger.info("Microphone opened: device=%s (sr=%d, frame=%d)", dev_name, self.sample_rate, self.frame_size)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """sounddevice callback — runs in audio thread. Must be fast."""
        if status:
            logger.debug("Audio callback status: %s", status)
        # Flatten to 1D and push to queue
        with self._audio_lock:
            self._audio_queue.append(indata.flatten().copy())

    def _pop_audio_frames(self, max_frames: int = 10) -> list[np.ndarray]:
        """Pop available audio frames from the queue."""
        frames: list[np.ndarray] = []
        with self._audio_lock:
            for _ in range(min(max_frames, len(self._audio_queue))):
                frames.append(self._audio_queue.popleft())
        return frames

    # ── Frame processing ──────────────────────────────────────────────

    def _process_audio_frames(self) -> None:
        """Process pending audio frames through VAD and classifier."""
        frames = self._pop_audio_frames(max_frames=20)
        for frame in frames:
            # Log audio level periodically for debugging
            rms = float(np.sqrt(np.mean(frame**2)))
            if rms > 0.001:
                logger.debug("Audio level: %.6f", rms)

            # VAD
            vad_result = self.vad.process_frame(frame)

            # Feed to classifier
            self.classifier.add_audio(frame, vad_result.is_speech, vad_result.frame_time_s)

            # Utterance buffering
            if vad_result.state == SpeechState.SPEAKING and not self._utt_in_progress:
                # Speech just started — begin buffer
                self._utt_in_progress = True
                self._utt_buffer = [frame]
                self.classifier.reset()  # fresh classifier state for new utterance
                logger.debug("Utterance buffer started")
            elif vad_result.state == SpeechState.SPEAKING and self._utt_in_progress:
                # Continuing utterance — keep buffering
                self._utt_buffer.append(frame)
            elif vad_result.state == SpeechState.SILENCE and self._utt_in_progress:
                # Silence — keep buffering until classifier decides
                if len(self._utt_buffer) < 500:
                    self._utt_buffer.append(frame)
                else:
                    # Buffer too large — discard new frames (avoid stale build-up)
                    pass
            elif vad_result.state == SpeechState.IDLE:
                # No speech — nothing to buffer
                pass

            # Update silence duration for state display
            self._state.silence_duration_s = vad_result.silence_duration_s

    def _get_utterance_audio(self) -> np.ndarray | None:
        """Return and clear the utterance audio buffer."""
        if not self._utt_buffer:
            return None
        audio = np.concatenate(self._utt_buffer)
        self._utt_buffer = []
        self._utt_in_progress = False
        return audio

    # ── Classifier handling ───────────────────────────────────────────

    def _handle_classifier_result(self, result: ClassifierResult) -> None:
        """Handle a classifier evaluation result with all Phase 2 behaviors."""
        now = time.time()

        # ── Speculative reasoning (high confidence, user "probably done") ──
        if (
            result.confidence >= self.speculator.min_confidence_to_fire
            and not self.speculator.is_speculating
            and self.classifier.is_in_utterance()
        ):
            partial_text = result.utterance_text
            if len(partial_text) >= 5:  # don't speculate on very short fragments
                self.speculator.start_speculation(
                    context_text=partial_text,
                    confidence=result.confidence,
                )
                self._state.is_speculating = True

        # ── Nudge (1.5-2.5s silence, low confidence) ──────────────────
        if result.tier_action == "nudge" and result.reason == "nudge":
            if now - self._last_nudge_time > 8.0:
                self._last_nudge_time = now
                logger.info("Pipeline: light nudge cued")
                # TODO: play a short chime or vocal cue
                # For now, no audible cue — just log

        # ── Check-in (4-5s+ silence, unresolved) ──────────────────────
        if result.tier_action == "checkin" and result.should_endpoint:
            logger.info("Pipeline: check-in triggered")
            self._utt_in_progress = False
            self.classifier.reset()
            self.speculator.cancel()
            self._get_utterance_audio()  # discard stale buffer
            # Speak check-in phrase
            self._speak_response(_CHECKIN_PHRASE)
            return

        # ── Endpoint ──────────────────────────────────────────────────
        if result.should_endpoint and result.reason not in ("checkin",):
            self._on_utterance_end(result)

    def _on_utterance_end(self, result: ClassifierResult) -> None:
        """Handle an endpoint decision — flush utterance to STT → brain → TTS."""
        utterance_text = self.classifier.flush()
        audio_data = self._get_utterance_audio()

        if not utterance_text and audio_data is None:
            return

        logger.info("Utterance ended: reason=%s, text=%s", result.reason, utterance_text[:100])

        # Update state
        self._update_state(status=PipelineStatus.PROCESSING, transcript=utterance_text)
        self._state.is_speculating = False

        # Transcribe (if we have audio but no text yet from speculative)
        transcript = utterance_text
        if not transcript and audio_data is not None:
            self._update_state(status=PipelineStatus.PROCESSING)
            transcript = self.stt.transcribe(audio_data) or ""

        if not transcript:
            self._update_state(status=PipelineStatus.LISTENING)
            return

        logger.info("Final transcript: %s", transcript)
        self._update_state(status=PipelineStatus.PROCESSING, transcript=transcript)

        # Feed transcript into classifier for future utterance context
        # (char-based endpointing requires streaming STT to be fully effective;
        #  this at least seeds the classifier with context for follow-ups)
        self.classifier.add_transcript_chars(transcript)

        # Check if speculative draft is ready
        response: str | None = None
        if self.speculator.has_draft:
            draft = self.speculator.commit()
            if draft and draft.text:
                response = draft.text
                logger.info("Using speculative draft (%d chars)", len(response))
                self.memory.record_interaction(transcript=transcript, response=response)

        # If no speculative draft, call brain
        if response is None:
            response = self._call_brain(transcript)

        # Speak response
        if response:
            self._speak_response(response)
        else:
            self._update_state(status=PipelineStatus.LISTENING)

    # ── Brain call ────────────────────────────────────────────────────

    def _call_brain(self, transcript: str) -> str | None:
        """Route transcript through the reasoning model with memory + screen context."""
        try:
            system = self.system_prompt

            # Append OS capabilities to system prompt
            if self._enable_os_control:
                system += (
                    "\n\nYou can control the desktop using these commands inside your response:"
                    "\n[CLICK x y] — click at coordinates"
                    "\n[RIGHTCLICK x y] — right-click"
                    "\n[DOUBLECLICK x y] — double-click"
                    "\n[TYPE text] — type text"
                    "\n[KEY key1+key2] — press key combo (e.g., KEY Ctrl+C)"
                    "\n[SCROLL n] — scroll (positive=down, negative=up)"
                    "\n[MOVE x y] — move mouse"
                    "\n[FOCUS title] — focus window by title"
                    "\n[CLOSE] — close active window"
                    "\n[WINSIZE w h] — resize active window"
                )

            # Inject screen context
            if self._enable_os_control and self._enable_screen_context:
                try:
                    screen_ctx = self._screen_context_provider.get_context(
                        capture_screen=False,
                    )
                    if screen_ctx:
                        system += f"\n\n{screen_ctx}"
                except Exception as exc:
                    logger.debug("Screen context unavailable: %s", exc)

            if self._enable_context_injection:
                messages = self.memory.build_messages(
                    user_input=transcript,
                    system_prompt=system,
                )
            else:
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": transcript},
                ]

            response = self.brain.chat(messages)

            if response:
                # Parse and execute OS commands in the response
                if self._enable_os_control:
                    clean, results = self._os_action_parser.parse_and_execute(
                        response, context=transcript,
                    )
                    executed = [r for r in results if r["success"]]
                    if executed:
                        logger.info("Executed %d OS actions", len(executed))
                    response = clean

                self.memory.record_interaction(
                    transcript=transcript,
                    response=response,
                )

            return response
        except Exception as exc:
            logger.error("Brain call failed: %s", exc)
            return None

    # ── Response & barge-in ───────────────────────────────────────────

    def _speak_response(self, text: str) -> None:
        """Speak a response via TTS with barge-in monitoring."""
        if not text:
            return

        self._update_state(status=PipelineStatus.SPEAKING, response=text)
        logger.info("Speaking: %s", text[:120])

        # Speak in background thread while we monitor for barge-in
        play_thread = self.tts.speak_nonblocking(text)

        # Monitor for barge-in while TTS plays
        while play_thread.is_alive() and self._running:
            # Check for speech (barge-in)
            frames = self._pop_audio_frames(max_frames=5)
            for frame in frames:
                vad_result = self.vad.process_frame(frame)
                if vad_result.is_speech and self.barge_in_enabled:
                    logger.info("Barge-in: speech detected during TTS")
                    self.tts.stop()
                    self._update_state(status=PipelineStatus.BARGE_IN)
                    self.classifier.reset()
                    self.vad.reset()
                    # Resume listening
                    self._update_state(status=PipelineStatus.LISTENING)
                    return
            time.sleep(0.05)

        # TTS finished naturally
        self._update_state(status=PipelineStatus.LISTENING)

    def _check_barge_in(self) -> None:
        """Check if barge-in event needs processing (called from main loop)."""
        # Legacy check — barge-in is now handled in _speak_response
        pass

    # ── State helpers ─────────────────────────────────────────────────

    def _update_state(
        self,
        status: PipelineStatus | None = None,
        transcript: str = "",
        response: str = "",
        error: str | None = None,
    ) -> None:
        now = time.time()
        if status:
            self._state.status = status
        if transcript:
            self._state.transcript = transcript
        if response:
            self._state.response = response
        if error is not None:
            self._state.error = error
        self._state.timestamp = now

        if self._on_state_change:
            self._on_state_change(self._state)

    def chat_text(self, text: str, timeout_s: float = 60.0) -> str | None:
        """Process a text input through the brain (bypassing voice).

        Called by the UI when the user types a message. Updates state,
        records to memory, and returns the response text.

        Args:
            text: User input text.
            timeout_s: Max seconds to wait for brain response.

        Returns:
            Response text or None on failure/timeout.
        """
        logger.info("chat_text: %s", text[:200])
        self._update_state(status=PipelineStatus.PROCESSING, transcript=text)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(self._call_brain, text)
                response = fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            logger.error("chat_text: brain call timed out after %ss", timeout_s)
            response = None
        except Exception as exc:
            logger.error("chat_text: brain call failed: %s", exc)
            response = None

        if response:
            self._update_state(status=PipelineStatus.IDLE, response=response)
        else:
            self._update_state(status=PipelineStatus.IDLE, response="")
        return response

    def __repr__(self) -> str:
        return f"VoicePipeline(status={self._state.status.value})"
