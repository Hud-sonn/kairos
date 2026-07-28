"""Kairos UI Server — lightweight HTTP + SSE server for the web UI.

Serves the static UI files and provides:
  - SSE endpoint for real-time pipeline state
  - REST API for settings, permissions, memory
  - Optional pipeline lifecycle management

Usage:
    python ui_server.py [--port 8765]

Or integrate with the pipeline:
    from ui_server import start_ui_server
    start_ui_server(port=8765, pipeline=pipeline_instance)
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import threading
import time
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_UI_DIR = Path(__file__).resolve().parent / "ui"
_DEFAULT_PORT = 8765


# ─── In-memory log buffer for the UI ──────────────────────────────────────

class LogBuffer(logging.Handler):
    """Captures the last N log records for the UI log viewer."""

    def __init__(self, capacity: int = 500):
        super().__init__()
        self.capacity = capacity
        self._records: list[dict] = []
        self._lock = threading.Lock()
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with self._lock:
            self._records.append({
                "time": time.strftime("%H:%M:%S"),
                "level": record.levelname.lower(),
                "message": msg,
            })
            if len(self._records) > self.capacity:
                self._records.pop(0)

    def get_records(self, since: str | None = None, level: str | None = None) -> list[dict]:
        with self._lock:
            records = list(self._records)
        if since:
            records = [r for r in records if r["time"] >= since]
        if level:
            levels = {"error": logging.ERROR, "warning": logging.WARNING,
                       "info": logging.INFO, "debug": logging.DEBUG}
            min_lv = levels.get(level, 0)
            records = [r for r in records if getattr(logging, r["level"].upper(), 0) >= min_lv]
        return records[-200:]  # cap at 200

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


_log_buffer = LogBuffer()
logging.getLogger("kairos").addHandler(_log_buffer)
logging.getLogger("ui_server").addHandler(_log_buffer)
logging.getLogger("voice.pipeline").addHandler(_log_buffer)
logging.getLogger("brain.router").addHandler(_log_buffer)
logging.getLogger("os_control").addHandler(_log_buffer)
logging.getLogger("memory").addHandler(_log_buffer)
_log_buffer.setLevel(logging.DEBUG)


# ─── SSE event broadcaster ────────────────────────────────────────────────

class SSEBroadcaster:
    """Simple SSE broadcaster — manages multiple client connections."""

    def __init__(self) -> None:
        self._clients: list[Callable[[str], None]] = []
        self._lock = threading.Lock()

    def register(self, send_fn: Callable[[str], None]) -> None:
        with self._lock:
            self._clients.append(send_fn)
            logger.debug("SSE client connected (%d total)", len(self._clients))

    def unregister(self, send_fn: Callable[[str], None]) -> None:
        with self._lock:
            if send_fn in self._clients:
                self._clients.remove(send_fn)
                logger.debug("SSE client disconnected (%d remaining)", len(self._clients))

    def broadcast(self, event: str, data: Any) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data)}\n\n"
        dead: list[Callable[[str], None]] = []
        with self._lock:
            for send_fn in self._clients:
                try:
                    send_fn(payload)
                except Exception:
                    dead.append(send_fn)
            for fn in dead:
                self._clients.remove(fn)

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)


_broadcaster = SSEBroadcaster()


# ─── Pipeline state proxy ─────────────────────────────────────────────────

class PipelineStateProxy:
    """Holds the current pipeline state for the UI to display.
    Updated by the pipeline thread, read by the HTTP thread.
    """

    def __init__(self) -> None:
        self._state: dict[str, Any] = {
            "status": "idle",
            "transcript": "",
            "response": "",
            "silence_duration_s": 0.0,
            "is_speculating": False,
            "error": None,
        }
        self._lock = threading.Lock()

    def update(self, **kwargs) -> None:
        with self._lock:
            self._state.update(kwargs)

    def get(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)


_state_proxy = PipelineStateProxy()


# ─── HTTP request handler ─────────────────────────────────────────────────

class KairosHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler for static files, SSE, and REST API."""

    def log_message(self, format, *args):
        logger.debug("HTTP: %s", format % args)

    # ── Routing ────────────────────────────────────────────────────────

    def do_GET(self):
        path = self.path.rstrip("/") or "/index.html"

        if path == "/events":
            return self._handle_sse()
        elif path.startswith("/api/"):
            return self._handle_api_get(path)
        else:
            return self._serve_static(path)

    def do_POST(self):
        path = self.path.rstrip("/")
        if path.startswith("/api/"):
            return self._handle_api_post(path)
        self._send_json({"error": "Not found"}, 404)

    # ── Static files ───────────────────────────────────────────────────

    def _serve_static(self, path: str) -> None:
        # Security: prevent directory traversal
        safe_path = path.lstrip("/")
        filepath = (_UI_DIR / safe_path).resolve()

        if not str(filepath).startswith(str(_UI_DIR.resolve())):
            self._send_json({"error": "Forbidden"}, 403)
            return

        if not filepath.exists() or not filepath.is_file():
            filepath = _UI_DIR / "index.html"

        content_type, _ = mimetypes.guess_type(str(filepath))
        if content_type is None:
            content_type = "application/octet-stream"

        try:
            data = filepath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            logger.error("Static file error: %s", exc)
            self._send_json({"error": "Internal error"}, 500)

    # ── SSE ────────────────────────────────────────────────────────────

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        # Send initial state
        init_state = json.dumps(_state_proxy.get())
        self._sse_raw(f"event: state\ndata: {init_state}\n\n")

        # Register client — broadcaster calls with pre-formatted payload string
        _broadcaster.register(self._sse_raw)

        try:
            # Keep connection open — client will reconnect on drop
            while True:
                time.sleep(30)
                self._sse_raw(f"event: ping\ndata: {json.dumps({'time': time.time()})}\n\n")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            _broadcaster.unregister(self._sse_raw)

    def _sse_raw(self, payload: str) -> None:
        self.wfile.write(payload.encode())
        self.wfile.flush()

    # ── API GET ────────────────────────────────────────────────────────

    def _handle_api_get(self, path: str) -> None:
        if path == "/api/state":
            self._send_json(_state_proxy.get())
        elif path == "/api/settings":
            self._send_json(_settings_store)
        elif path == "/api/memory":
            facts = _memory_proxy.get("facts", [])
            summaries = _memory_proxy.get("summaries", [])
            self._send_json({"facts": facts, "summaries": summaries})
        elif path == "/api/debug":
            import os as _os
            self._send_json({
                "status": _state_proxy.get()["status"],
                "connected": _broadcaster.client_count,
                "groq_key_set": bool(_os.environ.get("GROQ_API_KEY", "")),
                "pipeline_available": _pipeline_chat_handler is not None,
                "log_count": len(_log_buffer.get_records()),
            })
        elif path == "/api/logs":
            since = self._get_query_param("since")
            level = self._get_query_param("level")
            self._send_json({"logs": _log_buffer.get_records(since=since, level=level)})
        elif path == "/api/logs/clear":
            _log_buffer.clear()
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "Not found"}, 404)

    # ── API POST ───────────────────────────────────────────────────────

    def _handle_api_post(self, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            data = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        if path == "/api/settings":
            # Handle API key from onboarding
            groq_key = data.pop("groq_api_key", None)
            if groq_key:
                os.environ["GROQ_API_KEY"] = groq_key
                _save_env_file("GROQ_API_KEY", groq_key)
            _settings_store.update(data)
            _broadcaster.broadcast("settings", data)
            self._send_json({"ok": True})

        elif path == "/api/voice/activate":
            # Manual voice activation (triggered by Listen button)
            p = _pipeline_instance
            if p and hasattr(p, 'wake_word_detector'):
                try:
                    p.wake_word_detector.activate()
                except Exception:
                    pass
            self._send_json({"ok": True})

        elif path == "/api/chat/new":
            # Start a fresh conversation context
            if _pipeline_chat_handler:
                try:
                    _pipeline_chat_handler("/clear")  # Most brains support /clear
                except Exception:
                    pass  # Best-effort
            self._send_json({"ok": True})

        elif path == "/api/chat":
            if _pipeline_chat_handler:
                text = data.get("text", "").strip()
                logger.info("API /api/chat: text=%s", text[:200])
                if text:
                    try:
                        response = _pipeline_chat_handler(text)
                    except Exception as exc:
                        logger.error("API /api/chat: handler error: %s", exc)
                        response = None
                    if response:
                        _broadcaster.broadcast("conversation", {
                            "role": "user", "content": text,
                            "timestamp": time.strftime("%H:%M:%S"),
                        })
                        _broadcaster.broadcast("conversation", {
                            "role": "assistant", "content": response,
                            "timestamp": time.strftime("%H:%M:%S"),
                        })
                        self._send_json({"ok": True, "response": response})
                    else:
                        self._send_json({"error": "Brain returned no response"}, 500)
                else:
                    self._send_json({"error": "Empty text"}, 400)
            else:
                self._send_json({"error": "Pipeline not available"}, 503)

        elif path == "/api/permission":
            action = data.get("action", "")
            decision = data.get("decision", "")
            if action and decision:
                result = _permission_handler(action, decision)
                self._send_json(result or {"ok": True})
            else:
                self._send_json({"error": "Missing action or decision"}, 400)

        elif path == "/api/pipeline/start":
            if _pipeline_start_handler:
                result = _pipeline_start_handler()
                self._send_json({"ok": True, "result": result})
            else:
                self._send_json({"error": "Pipeline not available"}, 503)

        elif path == "/api/pipeline/stop":
            if _pipeline_stop_handler:
                result = _pipeline_stop_handler()
                self._send_json({"ok": True, "result": result})
            else:
                self._send_json({"error": "Pipeline not available"}, 503)

        else:
            self._send_json({"error": "Not found"}, 404)

    # ── Helper ─────────────────────────────────────────────────────────

    def _get_query_param(self, name: str) -> str | None:
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        vals = params.get(name, [])
        return vals[0] if vals else None

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


# ─── Global state (set by start_ui_server) ─────────────────────────────────

_settings_store: dict[str, Any] = {
    "stt_provider": "groq",
    "tts_provider": "edge-tts",
    "wake_word": "kairos",
    "barge_in": True,
    "os_control": True,
    "screen_context": True,
}

_memory_proxy: dict[str, Any] = {
    "facts": [],
    "summaries": [],
}

_permission_handler: Callable[[str, str], None] = lambda a, d: None
_pipeline_chat_handler: Callable[[str], str | None] | None = None
_pipeline_start_handler: Callable[[], Any] | None = None
_pipeline_stop_handler: Callable[[], Any] | None = None
_pipeline_instance: Any = None  # Reference to the VoicePipeline for direct access


# ─── Non-blocking permission request ─────────────────────────────────────

def broadcast_permission_request(cmd: str, category: Any, context: str) -> None:
    """Broadcast a permission request via SSE (non-blocking)."""
    cat_str = category.value if hasattr(category, 'value') else str(category)
    _broadcaster.broadcast("permission_request", {
        "command": cmd,
        "category": cat_str,
        "context": context[:300] if context else "",
        "timestamp": time.strftime("%H:%M:%S"),
    })
    logger.info("Permission requested: %s (%s)", cmd, cat_str)


def _load_env_file() -> None:
    """Load .env file from project root if it exists."""
    from pathlib import Path
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
            logger.info("Loaded .env file")
        except Exception as exc:
            logger.debug("Could not load .env: %s", exc)


def _save_env_file(key: str, value: str) -> None:
    """Save a key=value pair to the .env file at the project root."""
    from pathlib import Path
    env_path = Path(__file__).resolve().parent / ".env"
    try:
        if env_path.exists():
            content = env_path.read_text()
            if f"{key}=" in content:
                import re
                content = re.sub(
                    rf"^{re.escape(key)}=.*",
                    f"{key}={value}",
                    content,
                    flags=re.MULTILINE,
                )
            else:
                content += f"\n{key}={value}\n"
            env_path.write_text(content)
        else:
            env_path.write_text(f"{key}={value}\n")
            # Ensure .gitignore has .env (best-effort)
            gitignore = Path(__file__).resolve().parent / ".gitignore"
            if gitignore.exists() and ".env" not in gitignore.read_text():
                gitignore.write_text(gitignore.read_text() + "\n.env\n")
    except Exception as exc:
        logger.warning("Failed to save .env: %s", exc)


# ─── Server lifecycle ─────────────────────────────────────────────────────

def start_ui_server(
    port: int = _DEFAULT_PORT,
    pipeline=None,
) -> HTTPServer:
    """Start the UI HTTP server in a background thread.

    Args:
        port: HTTP port (default 8765).
        pipeline: Optional VoicePipeline instance for state streaming.

    Returns:
        The HTTPServer instance (already started).
    """
    # Load .env if present (for standalone UI mode)
    _load_env_file()

    if pipeline:
        _wire_pipeline(pipeline)

    server = ThreadingHTTPServer(("127.0.0.1", port), KairosHTTPHandler)
    server.timeout = 0.5
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="ui-server")
    thread.start()
    logger.info("UI server started on http://127.0.0.1:%d", port)

    # Print accessible URL
    url = f"http://127.0.0.1:{port}/"
    border = "=" * 50
    print(f"\n{border}")
    print(f"  🌐 Kairos UI: {url}")
    print(f"  📋 Dashboard: Ctrl+K or click the orb")
    print(f"{border}\n")

    return server


def _wire_pipeline(pipeline) -> None:
    """Wire pipeline state updates to the SSE broadcaster."""
    from voice.pipeline import VoicePipeline

    # Pipeline state → SSE state events
    original_update = pipeline._update_state

    def state_aware_update(status=None, transcript="", response="", error=None):
        original_update(status=status, transcript=transcript, response=response, error=error)
        _state_proxy.update(
            status=pipeline._state.status.value if pipeline._state.status else "idle",
            transcript=pipeline._state.transcript,
            response=pipeline._state.response,
            silence_duration_s=pipeline._state.silence_duration_s,
            is_speculating=pipeline._state.is_speculating,
            error=pipeline._state.error,
        )
        _broadcaster.broadcast("state", _state_proxy.get())

    pipeline._update_state = state_aware_update

    # Wire up memory refresh
    if hasattr(pipeline, 'memory') and pipeline.memory:
        original_record = pipeline.memory.record_interaction

        def memory_aware_record(transcript, response, summary="", tags=None):
            original_record(transcript, response, summary, tags)
            try:
                facts = pipeline.memory.persistent.get_all_facts()
                facts_list = [{"key": k, "value": v} for k, v in facts.items()]
                summaries = pipeline.memory.persistent.get_recent_summaries(limit=5)
                _memory_proxy["facts"] = facts_list
                _memory_proxy["summaries"] = summaries
                _broadcaster.broadcast("memory", {
                    "facts": facts_list, "summaries": summaries,
                })
            except Exception:
                pass

            # Also broadcast transcript
            _broadcaster.broadcast("conversation", {
                "role": "user", "content": transcript,
                "timestamp": time.strftime("%H:%M:%S"),
            })
            _broadcaster.broadcast("conversation", {
                "role": "assistant", "content": response,
                "timestamp": time.strftime("%H:%M:%S"),
            })

        pipeline.memory.record_interaction = memory_aware_record

    # Wire action parser broadcast
    if hasattr(pipeline, '_os_action_parser'):
        original_parse = pipeline._os_action_parser.parse_and_execute

        def action_aware_parse(text, context=""):
            clean, results = original_parse(text, context)
            for r in results:
                if r.get("pending"):
                    status = "pending"
                elif r.get("success"):
                    status = "ok"
                elif not r.get("allowed"):
                    status = "blocked"
                else:
                    status = "fail"
                _broadcaster.broadcast("action", {
                    "command": r.get("command", ""),
                    "status": status,
                    "detail": r.get("error", "") or r.get("args", ""),
                    "timestamp": time.strftime("%H:%M:%S"),
                })
            return clean, results

        pipeline._os_action_parser.parse_and_execute = action_aware_parse

        # Set permission request callback → non-blocking SSE broadcast
        pipeline._os_action_parser.on_permission_needed = broadcast_permission_request

    # Global permission handler
    global _permission_handler
    _permission_handler = _make_permission_handler(pipeline)

    # Chat handler
    global _pipeline_chat_handler
    _pipeline_chat_handler = pipeline.chat_text

    # Pipeline lifecycle
    global _pipeline_start_handler, _pipeline_stop_handler
    _pipeline_start_handler = pipeline.start
    _pipeline_stop_handler = pipeline.stop

    # Pipeline instance for direct access
    global _pipeline_instance
    _pipeline_instance = pipeline


def _make_permission_handler(pipeline):
    def handler(action: str, decision: str) -> dict[str, Any]:
        from os_control.permissions import ActionCategory
        parser = pipeline._os_action_parser if hasattr(
            pipeline, '_os_action_parser'
        ) else None
        if parser is None:
            return {"ok": False, "error": "No action parser"}
        gate = parser.gate
        try:
            cat = ActionCategory(action)
        except ValueError:
            cat = action
        if decision == "allow":
            gate.grant(cat)
        elif decision == "always_allow":
            gate.always_allow(cat)
        elif decision == "always_deny":
            gate.always_deny(cat)

        # Dispatch any pending action for this category
        result = parser.dispatch_pending(action)
        if result:
            _broadcaster.broadcast("action", {
                "command": result.get("command", ""),
                "status": "ok" if result.get("success") else "fail",
                "detail": result.get("error", "") or result.get("args", ""),
                "timestamp": time.strftime("%H:%M:%S"),
            })
            return {"ok": True, "action_result": result}
        return {"ok": True}
    return handler


# ── CLI entry point ────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Kairos UI Server")
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT, help="HTTP port")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    server = start_ui_server(port=args.port)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
