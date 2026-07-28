"""Kairos — OS-level voice assistant.

Entry point. Starts the voice pipeline and the UI server.

Usage:
    export GROQ_API_KEY=gsk_...
    python main.py                       # start both
    python main.py --ui-only             # just the UI, no pipeline
    python main.py --headless            # pipeline without UI
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path


def _load_env():
    """Load .env file from project root if it exists."""
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
            return True
        except Exception:
            return False
    return False


def main():
    parser = argparse.ArgumentParser(description="Kairos")
    parser.add_argument("--list-devices", action="store_true", help="List available audio devices and exit")
    parser.add_argument("--ui-only", action="store_true", help="Start only the UI server")
    parser.add_argument("--headless", action="store_true", help="Start pipeline without UI")
    parser.add_argument("--port", type=int, default=8765, help="UI server port")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        print("\nDefault input device:", sd.default.device[0])
        return

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    logger = logging.getLogger("kairos")

    # Load .env if present
    if _load_env():
        logger.info(".env file loaded")
    else:
        logger.info("No .env file found — using environment variables")

    logger.info("Starting Kairos...")

    # Load config
    try:
        from config import Config
        config = Config()
        logger.info("Config loaded from %s", "default.config.yaml")
    except Exception as exc:
        logger.warning("Could not load config: %s — using defaults", exc)
        config = None

    pipeline = None

    if not args.ui_only:
        try:
            from voice.pipeline import VoicePipeline
            # Flatten config: pipeline expects audio.* keys at top level
            cfg_dict: dict = {}
            if config is not None:
                if hasattr(config, 'raw'):
                    raw = config.raw()
                    # Promote audio.*, vad.*, stt.* etc to top level
                    for section in ('audio', 'vad', 'stt', 'tts', 'reasoning', 'endpoint', 'speculative', 'activation', 'memory'):
                        if section in raw:
                            cfg_dict.update(raw[section])
                    # Top-level keys override section values
                    for k, v in raw.items():
                        if not isinstance(v, dict):
                            cfg_dict[k] = v
                else:
                    cfg_dict = dict(config)
            pipeline = VoicePipeline(cfg_dict)
            logger.info("VoicePipeline created")
        except Exception as exc:
            logger.error("Failed to create pipeline: %s", exc)
            if not args.headless:
                logger.info("Falling back to UI-only mode")
                args.ui_only = True

    # Start UI server (unless headless)
    if not args.headless:
        try:
            from ui_server import start_ui_server
            server = start_ui_server(port=args.port, pipeline=pipeline)
            logger.info("UI server on http://127.0.0.1:%d", args.port)
        except Exception as exc:
            logger.error("Failed to start UI server: %s", exc)

    # Start pipeline
    if pipeline is not None:
        try:
            pipeline.start()
            logger.info("Pipeline started, main thread alive...")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutdown requested")
        except Exception as exc:
            logger.error("Pipeline failed to start: %s", exc)
            logger.info("Falling back to UI-only mode")
            pipeline = None
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("Shutdown requested")
        finally:
            if pipeline:
                pipeline.stop()
    else:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutdown requested")

    logger.info("Kairos stopped.")


if __name__ == "__main__":
    main()
