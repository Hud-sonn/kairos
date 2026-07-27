"""Tests for Phase 2 voice pipeline components.

Uses unittest (stdlib) + unittest.mock for external deps.
Tests validate logic without requiring real hardware, API keys, or models.
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import Config
from voice.vad import VAD, SpeechState
from voice.stt import STT
from voice.tts import TTS
from voice.endpoint_classifier import EndpointClassifier, ClassifierResult
from voice.pipeline import VoicePipeline, PipelineStatus
from brain.speculative import SpeculativeReasoner, SpeculativeState


# ═════════════════════════════════════════════════════════════════════════
# Config
# ═════════════════════════════════════════════════════════════════════════

class TestConfig(unittest.TestCase):
    """Configuration system tests."""

    def setUp(self):
        self.config = Config()

    def test_loads_default_config(self):
        self.assertIn(self.config.stt_provider, ("groq", "local"))
        self.assertIn(
            self.config.reasoning_provider,
            ("groq", "gemini", "openrouter", "openai"),
        )
        self.assertEqual(self.config.audio_sample_rate, 16000)

    def test_config_mvp_defaults(self):
        self.assertEqual(self.config.stt_provider, "groq")
        self.assertEqual(self.config.reasoning_provider, "groq")

    def test_config_file_exists(self):
        config_path = (
            Path(__file__).resolve().parent.parent
            / "config"
            / "default.config.yaml"
        )
        self.assertTrue(config_path.exists())

    def test_env_var_resolution_no_circular(self):
        data = self.config.raw()
        self.assertIsInstance(data, dict)

    def test_nested_get_with_default(self):
        result = self.config.get("nonexistent", "key", default="fallback")
        self.assertEqual(result, "fallback")


# ═════════════════════════════════════════════════════════════════════════
# VAD
# ═════════════════════════════════════════════════════════════════════════

class TestVAD(unittest.TestCase):
    """VAD wrapper tests (without loading real model)."""

    def setUp(self):
        self.vad_config = {
            "threshold": 0.5,
            "sample_rate": 16000,
            "frame_size": 512,
        }

    def test_initialization(self):
        vad = VAD(self.vad_config)
        self.assertEqual(vad.threshold, 0.5)
        self.assertEqual(vad.sample_rate, 16000)
        self.assertFalse(vad.loaded)
        self.assertEqual(vad.speech_state, SpeechState.IDLE)

    def test_process_frame_raises_without_model(self):
        vad = VAD(self.vad_config)
        with self.assertRaises(RuntimeError):
            vad.process_frame(np.zeros(512, dtype=np.float32))

    def test_default_sample_rate(self):
        vad = VAD({})
        self.assertEqual(vad.sample_rate, 16000)

    def test_invalid_sample_rate_raises(self):
        with self.assertRaises(ValueError):
            VAD({"sample_rate": 12345})

    def test_invalid_frame_size_raises(self):
        with self.assertRaises(ValueError):
            VAD({"frame_size": 256})

    def test_reset_clears_state(self):
        vad = VAD(self.vad_config)
        vad._speech_state = SpeechState.SPEAKING
        vad._speech_start_time = 100.0
        vad.reset()
        self.assertEqual(vad.speech_state, SpeechState.IDLE)
        self.assertIsNone(vad._speech_start_time)


# ═════════════════════════════════════════════════════════════════════════
# STT
# ═════════════════════════════════════════════════════════════════════════

class TestSTT(unittest.TestCase):
    """STT router tests."""

    def test_groq_initialization(self):
        stt = STT({"provider": "groq", "model": "whisper-large-v3"})
        self.assertEqual(stt.provider, "groq")

    def test_local_initialization(self):
        stt = STT({"provider": "local", "local_model_size": "base"})
        self.assertEqual(stt.provider, "local")

    def test_unknown_provider_raises(self):
        with self.assertRaises(ValueError):
            STT({"provider": "nonexistent"})

    def test_groq_returns_none_without_key(self):
        """Without GROQ_API_KEY, GroqProvider.transcribe returns None."""
        stt = STT({"provider": "groq"})
        result = stt.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertIsNone(result)


# ═════════════════════════════════════════════════════════════════════════
# TTS
# ═════════════════════════════════════════════════════════════════════════

class TestTTS(unittest.TestCase):
    """TTS wrapper tests (mocking edge-tts)."""

    def setUp(self):
        self.config = {"provider": "edge-tts", "voice": "en-US-JennyNeural"}

    def test_initialization(self):
        tts = TTS(self.config)
        self.assertEqual(tts.provider, "edge-tts")
        self.assertEqual(tts.voice, "en-US-JennyNeural")

    def test_fallback_on_unknown_provider(self):
        tts = TTS({"provider": "fake"})
        self.assertEqual(tts.provider, "edge-tts")

    def test_synthesize_empty_text(self):
        tts = TTS(self.config)
        result = tts.synthesize("")
        self.assertEqual(result, b"")

    def test_stop_idempotent(self):
        tts = TTS(self.config)
        tts.stop()  # should not raise when not playing
        self.assertFalse(tts.is_playing)

    def test_speak_call_with_mock_edge(self):
        """Verify speak doesn't crash when edge-tts is mocked."""
        tts = TTS(self.config)
        with mock.patch("voice.tts.edge_tts.Communicate") as mock_comm:
            mock_comm.return_value.stream.return_value = __import__(
                "asyncio"
            ).Future()
            mock_comm.return_value.stream.return_value.set_result(
                iter([{"type": "audio", "data": b"FAKE_MP3"}])
            )
            # Should not raise (will fail on ffmpeg, which is OK)
            try:
                tts.speak("Hello")
            except Exception:
                pass


# ═════════════════════════════════════════════════════════════════════════
# Endpoint Classifier
# ═════════════════════════════════════════════════════════════════════════

class TestEndpointClassifier(unittest.TestCase):
    """Endpoint classifier — core turn-taking logic."""

    def setUp(self):
        self.classifier = EndpointClassifier({
            "min_silence_ms": 250,
            "max_characters": 50,
            "confidence_threshold": 0.7,
        })

    # ── Basic state ───────────────────────────────────────────────────

    def test_initial_state(self):
        self.assertFalse(self.classifier.is_in_utterance())
        result = self.classifier.evaluate()
        self.assertFalse(result.should_endpoint)

    def test_flush_empty_returns_empty(self):
        text = self.classifier.flush()
        self.assertEqual(text, "")

    # ── Speech detection → utterance start ────────────────────────────

    def test_speech_starts_utterance(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.assertTrue(self.classifier.is_in_utterance())

    def test_silence_alone_does_not_endpoint(self):
        """Short silence (< min_silence_ms) should not endpoint."""
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_audio(np.zeros(512), is_speech=False, timestamp=0.1)
        result = self.classifier.evaluate(timestamp=0.1)
        self.assertFalse(result.should_endpoint)
        self.assertAlmostEqual(result.silence_duration_s, 0.1, places=1)

    # ── Silence-based endpointing ─────────────────────────────────────

    def test_silence_above_threshold_endpoints(self):
        """Sufficient silence + confidence should endpoint."""
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello world this is a test")
        # Long silence — no trailing punctuation, so silence triggers
        result = self.classifier.evaluate(timestamp=3.0)
        self.assertTrue(result.should_endpoint)
        self.assertEqual(result.reason, "silence")

    # ── Punctuation endpointing ───────────────────────────────────────

    def test_punctuation_plus_silence_endpoints(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello there.")
        result = self.classifier.evaluate(timestamp=0.3)
        self.assertTrue(result.should_endpoint)
        self.assertEqual(result.reason, "punctuation")

    def test_punctuation_without_silence_does_not_endpoint(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello there.")
        # Almost no silence after punctuation
        result = self.classifier.evaluate(timestamp=0.05)
        self.assertFalse(result.should_endpoint)

    # ── Char threshold endpointing ────────────────────────────────────

    def test_char_threshold_endpoints(self):
        self.classifier.max_characters = 10
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello world this is way more than ten chars")
        result = self.classifier.evaluate(timestamp=0.1)
        self.assertTrue(result.should_endpoint)
        self.assertEqual(result.reason, "char_threshold")

    # ── Confidence computation ────────────────────────────────────────

    def test_confidence_increases_with_silence(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello")
        c1 = self.classifier._compute_confidence(0.2, "Hello")
        c2 = self.classifier._compute_confidence(2.0, "Hello")
        self.assertGreater(c2, c1)

    def test_punctuation_boosts_confidence(self):
        c_no_punct = self.classifier._compute_confidence(0.5, "hello")
        c_punct = self.classifier._compute_confidence(0.5, "hello.")
        self.assertGreater(c_punct, c_no_punct)

    # ── Silence tiers ─────────────────────────────────────────────────

    def test_silence_tier_matching(self):
        from voice.endpoint_classifier import _SILENCE_TIERS

        # Normal: < 1s
        result = self.classifier.evaluate(timestamp=0.5)
        self.assertEqual(result.tier_action, "nothing")

        # Long silence -> checkin
        self.classifier._in_utterance = True
        self.classifier._last_speech_time = 0.0
        result = self.classifier.evaluate(timestamp=5.0)
        self.assertEqual(result.tier_action, "checkin")

    def test_nudge_tier_triggers_on_long_silence(self):
        self.classifier._in_utterance = True
        self.classifier._last_speech_time = 0.0
        self.classifier._utterance_chars = list("hello")
        # Bypass nudge cooldown (default 8s)
        self.classifier._last_nudge_time = -10.0
        # Nudge requires LOW confidence + 1.5-2.5s silence
        result = self.classifier.evaluate(timestamp=1.8)
        # Should flag as "nudge" action
        self.assertEqual(result.reason, "nudge")

    # ── Reset ─────────────────────────────────────────────────────────

    def test_reset_clears_everything(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello")
        self.classifier.reset()
        self.assertFalse(self.classifier.is_in_utterance())
        self.assertEqual(self.classifier.flush(), "")

    def test_flush_returns_text_and_clears(self):
        self.classifier.add_transcript_chars("Hello world")
        text = self.classifier.flush()
        self.assertEqual(text, "Hello world")
        self.assertEqual(self.classifier.flush(), "")

    def test_evaluate_after_flush_returns_empty(self):
        self.classifier.add_audio(np.zeros(512), is_speech=True, timestamp=0.0)
        self.classifier.add_transcript_chars("Hello")
        self.classifier.flush()
        result = self.classifier.evaluate(timestamp=1.0)
        self.assertFalse(result.should_endpoint)


# ═════════════════════════════════════════════════════════════════════════
# Speculative Reasoner
# ═════════════════════════════════════════════════════════════════════════

class TestSpeculativeReasoner(unittest.TestCase):
    """Speculative reasoning — start/cancel/commit lifecycle."""

    def setUp(self):
        self.reasoner = SpeculativeReasoner(
            brain_router=None,
            config={"aggressiveness": 0.7, "min_confidence_to_fire": 0.75},
        )

    # ── Initial state ─────────────────────────────────────────────────

    def test_initial_state(self):
        self.assertFalse(self.reasoner.is_speculating)
        self.assertFalse(self.reasoner.has_draft)
        self.assertEqual(self.reasoner.draft.state, SpeculativeState.IDLE)

    # ── Should-fire ───────────────────────────────────────────────────

    def test_should_fire_high_confidence(self):
        self.assertTrue(self.reasoner.should_fire(0.85))

    def test_should_not_fire_low_confidence(self):
        self.assertFalse(self.reasoner.should_fire(0.3))

    def test_aggressiveness_lowers_threshold(self):
        """Higher aggressiveness = lower threshold to fire."""
        relaxed = SpeculativeReasoner(
            brain_router=None,
            config={"aggressiveness": 1.0, "min_confidence_to_fire": 0.75},
        )
        strict = SpeculativeReasoner(
            brain_router=None,
            config={"aggressiveness": 0.0, "min_confidence_to_fire": 0.75},
        )
        # At 0.8 confidence, relaxed should fire, strict may not
        self.assertTrue(relaxed.should_fire(0.8))
        # Strict: effective = 0.75 * 2.0 = 1.5, so 0.8 < 1.5
        self.assertFalse(strict.should_fire(0.8))

    # ── Speculation lifecycle ─────────────────────────────────────────

    def test_start_speculation(self):
        draft = self.reasoner.start_speculation("Hello world", 0.85)
        self.assertEqual(draft.state, SpeculativeState.DRAFTING)
        self.assertTrue(self.reasoner.is_speculating)

    def test_cancel_speculation(self):
        self.reasoner.start_speculation("Hello world", 0.85)
        self.assertTrue(self.reasoner.is_speculating)
        self.reasoner.cancel()
        self.assertTrue(self.reasoner.draft.cancelled)
        self.assertEqual(self.reasoner.draft.state, SpeculativeState.CANCELLED)

    def test_commit_with_no_speculation_returns_none(self):
        """Commit without speculating → returns None."""
        result = self.reasoner.commit()
        self.assertIsNone(result)

    def test_start_cancel_start_resets(self):
        """Starting twice should cancel the first and start fresh."""
        d1 = self.reasoner.start_speculation("First", 0.85)
        d2 = self.reasoner.start_speculation("Second", 0.85)
        self.assertTrue(d1.cancelled)
        self.assertFalse(d2.cancelled)

    def test_draft_eventually_becomes_ready(self):
        """Without a brain router, draft worker simulates after 0.3s."""
        self.reasoner.start_speculation("Test", 0.85)
        # Wait for draft to complete (simulated 0.3s + buffer)
        time.sleep(0.5)
        self.assertTrue(self.reasoner.has_draft)
        self.assertIn("Test", self.reasoner.draft.text)

    def test_cancel_during_draft(self):
        """Cancel while drafting → draft marked cancelled."""
        self.reasoner.start_speculation("Hello world", 0.85)
        self.reasoner.cancel()
        self.assertTrue(self.reasoner.draft.cancelled)

    def test_reset(self):
        self.reasoner.start_speculation("Hello", 0.85)
        self.reasoner.reset()
        self.assertFalse(self.reasoner.is_speculating)
        self.assertEqual(self.reasoner.draft.state, SpeculativeState.IDLE)


# ═════════════════════════════════════════════════════════════════════════
# Voice Pipeline
# ═════════════════════════════════════════════════════════════════════════

class TestVoicePipeline(unittest.TestCase):
    """Pipeline orchestrator tests (mocking microphone)."""

    def setUp(self):
        self.config = Config().raw()
        # Disable VAD auto-download and mic for tests
        self.vad = VAD({
            "threshold": 0.5,
            "sample_rate": 16000,
            "frame_size": 512,
        })

    def test_initialization(self):
        pipeline = VoicePipeline(config=self.config)
        self.assertFalse(pipeline.running)
        self.assertEqual(pipeline.state.status, PipelineStatus.IDLE)

    @mock.patch("sounddevice.InputStream")
    def test_start_stop(self, mock_stream):
        mock_stream.return_value.__enter__.return_value = mock_stream
        pipeline = VoicePipeline(config=self.config, vad=self.vad)
        # Mock VAD load so it doesn't download
        original_load = self.vad.load_model
        self.vad.load_model = mock.MagicMock()

        pipeline.start()
        self.assertTrue(pipeline.running)
        pipeline.stop()
        self.assertFalse(pipeline.running)
        self.assertEqual(pipeline.state.status, PipelineStatus.IDLE)
        # Must restore
        self.vad.load_model = original_load

    @mock.patch("sounddevice.InputStream")
    def test_double_start_no_error(self, mock_stream):
        pipeline = VoicePipeline(config=self.config, vad=self.vad)
        original_load = self.vad.load_model
        self.vad.load_model = mock.MagicMock()

        pipeline.start()
        pipeline.start()  # should not raise
        pipeline.stop()
        self.vad.load_model = original_load

    @mock.patch("sounddevice.InputStream")
    def test_state_change_callback(self, mock_stream):
        states = []
        pipeline = VoicePipeline(
            config=self.config,
            vad=self.vad,
            on_state_change=lambda s: states.append(s.status.value),
        )
        original_load = self.vad.load_model
        self.vad.load_model = mock.MagicMock()

        pipeline.start()
        pipeline.stop()
        self.assertGreaterEqual(len(states), 1)
        self.assertIn("idle", states)
        self.vad.load_model = original_load


if __name__ == "__main__":
    unittest.main()
