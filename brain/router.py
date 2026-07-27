"""Reasoning model router — real API providers.

Config-driven: Groq, Gemini, OpenRouter, OpenAI.
BYO API key via environment variables (never in config files).

Usage:
    router = ReasoningRouter(config)
    response = router.chat([{"role": "user", "content": "Hello"}])
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


# ─── Shared helpers ────────────────────────────────────────────────────────

def _make_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


# ─── Groq ─────────────────────────────────────────────────────────────────

class GroqBrain:
    """Reasoning via Groq API (fast inference, good for voice)."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model or "llama-3.3-70b-versatile"
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=self.api_key)
        return self._client

    def chat(self, messages: list[dict], **kwargs) -> str | None:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY not set.")
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2048),
        )
        text = response.choices[0].message.content
        logger.debug("Groq: %s → %d chars", self.model, len(text or ""))
        return text


# ─── Gemini ──────────────────────────────────────────────────────────────

class GeminiBrain:
    """Reasoning via Google Gemini API."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model or "gemini-2.0-flash"
        self.api_key = api_key

    def chat(self, messages: list[dict], **kwargs) -> str | None:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY not set.")
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Install google-generativeai: pip install google-generativeai")

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model)

        # Convert messages to Gemini format
        # System prompt → model.system_instruction, rest → chat history
        system_instruction = None
        history = []
        user_content = ""

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_instruction = content
            elif role in ("user", "assistant"):
                history.append({"role": "user" if role == "user" else "model", "parts": [content]})
                if role == "user":
                    user_content = content

        # Use the last user message as the current prompt
        chat = model.start_chat(history=history[:-1] if len(history) > 1 else [])
        response = chat.send_message(user_content)
        text = response.text
        logger.debug("Gemini: %s → %d chars", self.model, len(text or ""))
        return text


# ─── OpenRouter ──────────────────────────────────────────────────────────

class OpenRouterBrain:
    """Reasoning via OpenRouter API (access to many models)."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model or "openrouter/auto"
        self.api_key = api_key

    def chat(self, messages: list[dict], **kwargs) -> str | None:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set.")
        import requests

        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                **_make_headers(self.api_key),
                "HTTP-Referer": "https://github.com/solusren/kairos",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 2048),
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        logger.debug("OpenRouter: %s → %d chars", self.model, len(text or ""))
        return text


# ─── OpenAI ──────────────────────────────────────────────────────────────

class OpenAIBrain:
    """Reasoning via OpenAI API."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model or "gpt-4.1-mini"
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def chat(self, messages: list[dict], **kwargs) -> str | None:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2048),
        )
        text = response.choices[0].message.content
        logger.debug("OpenAI: %s → %d chars", self.model, len(text or ""))
        return text


# ─── Router ──────────────────────────────────────────────────────────────

_PROVIDER_MAP = {
    "groq": GroqBrain,
    "gemini": GeminiBrain,
    "openrouter": OpenRouterBrain,
    "openai": OpenAIBrain,
}

_API_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class ReasoningRouter:
    """Routes chat requests to the configured reasoning provider.

    Providers are lazily initialised — API keys are read from env vars
    at construction time, but provider SDKs are imported on first use.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.provider_name: str = config.get("provider", "groq")
        self.model: str = config.get("model", "llama-3.3-70b-versatile")
        self.temperature: float = float(config.get("temperature", 0.7))
        self.max_tokens: int = int(config.get("max_tokens", 2048))

        provider_cls = _PROVIDER_MAP.get(self.provider_name)
        if provider_cls is None:
            raise ValueError(
                f"Unknown reasoning provider: {self.provider_name}. "
                f"Supported: {', '.join(_PROVIDER_MAP)}"
            )

        api_key = os.environ.get(_API_KEY_ENV.get(self.provider_name, ""), "")

        self._provider = provider_cls(model=self.model, api_key=api_key)
        logger.info(
            "ReasoningRouter: provider=%s model=%s",
            self.provider_name, self.model,
        )

    def chat(self, messages: list[dict], **kwargs) -> str | None:
        """Send messages to the reasoning model.

        Args:
            messages: Standard chat format:
                [{"role": "system", "content": "..."},
                 {"role": "user", "content": "..."}]
            **kwargs: Overrides for temperature, max_tokens, etc.

        Returns:
            Response text string.
        """
        merged_kwargs = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **kwargs,
        }
        return self._provider.chat(messages, **merged_kwargs)

    @property
    def provider(self) -> str:
        return self.provider_name

    def __repr__(self) -> str:
        return f"ReasoningRouter(provider={self.provider_name}, model={self.model})"
