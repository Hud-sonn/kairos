"""Configuration loader for Kairos.

Reads default.config.yaml and merges with environment variables.
API keys are read from env vars only — never stored in config files.
Uses ${ENV_VAR} substitution syntax in YAML for env-var references.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_CONFIG_DIR = Path(__file__).parent
_DEFAULT_CONFIG_PATH = _CONFIG_DIR / "default.config.yaml"
_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _resolve_env_vars(value: Any, _stack: set | None = None) -> Any:
    """Recursively resolve ${ENV_VAR} references in config values."""
    if _stack is None:
        _stack = set()

    if isinstance(value, str):
        def _replace(m: re.Match) -> str:
            var_name = m.group(1)
            if var_name in _stack:
                raise ValueError(f"Circular env-var reference detected: {var_name}")
            _stack.add(var_name)
            resolved = os.environ.get(var_name, "")
            # Recurse in case the env var itself contains a reference
            resolved = _resolve_env_vars(resolved, _stack)
            _stack.discard(var_name)
            return resolved

        return _ENV_VAR_RE.sub(_replace, value)

    if isinstance(value, dict):
        return {k: _resolve_env_vars(v, _stack) for k, v in value.items()}

    if isinstance(value, list):
        return [_resolve_env_vars(item, _stack) for item in value]

    return value


class Config:
    """Immutable config object wrapping YAML + environment variables.

    Usage:
        cfg = Config()
        cfg.get("stt", "provider")       # -> "groq"
        cfg.get("stt", "local_model_size", default="base")
        cfg.stt_provider                  # convenience property
        cfg.reasoning_provider
    """

    def __init__(self, path: str | Path | None = None) -> None:
        path = Path(path) if path else _DEFAULT_CONFIG_PATH
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        self._data = _resolve_env_vars(raw)

    # ── General access ────────────────────────────────────────────────

    def get(self, *keys: str, default: Any = None) -> Any:
        """Deep-nested key access: cfg.get('stt', 'provider')."""
        d: Any = self._data
        for k in keys:
            if not isinstance(d, dict):
                return default
            d = d.get(k)
            if d is None:
                return default
        return d

    def raw(self) -> dict:
        """Return the full resolved config dict (read-only view)."""
        return dict(self._data)

    # ── Convenience properties ────────────────────────────────────────

    @property
    def stt_provider(self) -> str:
        return self.get("stt", "provider", default="groq")

    @property
    def stt_model(self) -> str:
        return self.get("stt", "model", default="whisper-large-v3")

    @property
    def stt_local_model_size(self) -> str:
        return self.get("stt", "local_model_size", default="base")

    @property
    def reasoning_provider(self) -> str:
        return self.get("reasoning", "provider", default="groq")

    @property
    def reasoning_model(self) -> str:
        return self.get("reasoning", "model", default="llama-3.3-70b-versatile")

    @property
    def tts_provider(self) -> str:
        return self.get("tts", "provider", default="edge-tts")

    @property
    def tts_voice(self) -> str:
        return self.get("tts", "voice", default="en-US-JennyNeural")

    @property
    def vad_threshold(self) -> float:
        return float(self.get("vad", "threshold", default=0.5))

    @property
    def audio_sample_rate(self) -> int:
        return int(self.get("audio", "sample_rate", default=16000))

    @property
    def audio_frame_size(self) -> int:
        return int(self.get("audio", "frame_size", default=512))

    @property
    def audio_input_device_index(self) -> int | None:
        return self.get("audio", "input_device_index", default=None)

    @property
    def wake_word(self) -> str:
        return self.get("activation", "wake_word", default="kairos")

    def __repr__(self) -> str:
        return f"Config({_DEFAULT_CONFIG_PATH})"
