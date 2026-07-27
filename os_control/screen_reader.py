"""Screen reader — X11 screenshot capture + call-app detection (coarse mitigation).

Provides:
  - Capture full screen → PNG bytes (via xwd + ffmpeg or import)
  - Capture active window → PNG bytes
  - Call app detection for coarse screen-hiding mitigation

Usage:
    sr = ScreenReader()
    png_bytes = sr.capture_fullscreen()
    window_png = sr.capture_active_window()
    if sr.is_call_app_active():
        sr.suspend_screen_reading()
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ─── Known call/conference applications ───────────────────────────────────

_CALL_APPS = [
    "zoom", "teams", "skype", "slack", "discord",
    "google-chrome.*Meet", "firefox.*Meet", "chromium.*Meet",
    "webex", "jitsi", "whereby", "signal", "telegram-desktop",
]

# Regex for matching process names
_CALL_APP_RE = re.compile(
    "|".join(_CALL_APPS),
    re.IGNORECASE,
)


class ScreenReader:
    """X11 screen capture and call-app detection.

    Uses xwd (X Window Dump) for capture + ffmpeg for format conversion.
    Falls back to other methods if xwd is unavailable.
    """

    def __init__(self) -> None:
        self._suspended = False
        self._call_app_detected = False
        self._capture_method = self._detect_capture_method()
        logger.info("ScreenReader initialised (capture: %s)", self._capture_method)

    # ── Capture method detection ──────────────────────────────────────

    @staticmethod
    def _detect_capture_method() -> str:
        """Detect available capture tools."""
        checks = [
            ("xwd", "xwd"),
            ("ffmpeg", "ffmpeg"),
            ("import", "import"),
            ("scrot", "scrot"),
            ("gnome-screenshot", "gnome-screenshot"),
        ]
        for name, cmd in checks:
            try:
                subprocess.run([cmd, "--version"], capture_output=True, timeout=3)
                return name
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        return "none"

    # ── Full screen capture ───────────────────────────────────────────

    def capture_fullscreen(self, format: str = "png") -> bytes | None:
        """Capture the full screen and return image bytes.

        Args:
            format: Output format ("png" or "jpeg").

        Returns:
            Image bytes, or None on failure.
        """
        if self._suspended:
            logger.info("Screen reading is suspended (call app active)")
            return None

        try:
            if self._capture_method == "xwd":
                return self._capture_via_xwd(format)
            elif self._capture_method == "ffmpeg":
                return self._capture_via_ffmpeg(format)
            elif self._capture_method == "import":
                return self._capture_via_import(format)
            elif self._capture_method == "scrot":
                return self._capture_via_scrot(format)
            else:
                logger.error("No screen capture tool available")
                return None
        except Exception as exc:
            logger.error("Screen capture failed: %s", exc)
            return None

    def capture_active_window(self, format: str = "png") -> bytes | None:
        """Capture the currently focused window.

        Returns:
            PNG/JPEG bytes, or None on failure.
        """
        if self._suspended:
            return None

        try:
            # Get active window ID via xprop
            result = subprocess.run(
                ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
                capture_output=True, text=True, timeout=5,
            )
            match = re.search(r"window id # (0x[0-9a-fA-F]+)", result.stdout)
            if not match:
                return self.capture_fullscreen(format)

            window_id = match.group(1)

            if self._capture_method == "xwd":
                return self._capture_via_xwd(format, window_id=window_id)
            else:
                # Fall back to full screen for other methods
                return self.capture_fullscreen(format)
        except Exception as exc:
            logger.error("Active window capture failed: %s", exc)
            return None

    # ── Capture methods ───────────────────────────────────────────────

    def _capture_via_xwd(self, fmt: str, window_id: str | None = None) -> bytes | None:
        """Capture via xwd + convert with ffmpeg.

        xwd captures an X11 window as XWD-format data.
        ffmpeg converts XWD to PNG/JPEG.
        """
        try:
            with tempfile.NamedTemporaryFile(suffix=".xwd") as tmp:
                if window_id:
                    cmd = ["xwd", "-id", window_id, "-out", tmp.name]
                else:
                    cmd = ["xwd", "-root", "-out", tmp.name]
                subprocess.run(cmd, capture_output=True, timeout=10, check=True)

                # Convert to PNG/JPEG via ffmpeg
                out_fmt = "png" if fmt == "png" else "mjpeg"
                proc = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error",
                     "-i", tmp.name, "-f", out_fmt, "-y", "pipe:1"],
                    capture_output=True, timeout=15,
                )
                if proc.returncode == 0 and proc.stdout:
                    logger.debug("Screen captured via xwd+ffmpeg (%d bytes)", len(proc.stdout))
                    return proc.stdout

            return None
        except Exception as exc:
            logger.error("xwd capture failed: %s", exc)
            return None

    def _capture_via_ffmpeg(self, fmt: str) -> bytes | None:
        """Capture via ffmpeg's x11grab."""
        try:
            display = os.environ.get("DISPLAY", ":0")
            out_fmt = "png" if fmt == "png" else "mjpeg"
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-f", "x11grab", "-video_size", "1920x1080",
                 "-i", f"{display}.0+0,0", "-vframes", "1",
                 "-f", out_fmt, "-y", "pipe:1"],
                capture_output=True, timeout=15,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            return None
        except Exception as exc:
            logger.error("ffmpeg x11grab failed: %s", exc)
            return None

    def _capture_via_import(self, fmt: str) -> bytes | None:
        """Capture via ImageMagick's import command."""
        try:
            out_fmt = "png" if fmt == "png" else "jpeg"
            proc = subprocess.run(
                ["import", "-window", "root", f"{out_fmt}:-"],
                capture_output=True, timeout=15,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            return None
        except Exception as exc:
            logger.error("import capture failed: %s", exc)
            return None

    def _capture_via_scrot(self, fmt: str) -> bytes | None:
        """Capture via scrot."""
        try:
            out_fmt = "png" if fmt == "png" else "jpeg"
            proc = subprocess.run(
                ["scrot", f"--{out_fmt}", "--silent", "--quality", "90", "-"],
                capture_output=True, timeout=15,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            return None
        except Exception as exc:
            logger.error("scrot capture failed: %s", exc)
            return None

    # ── Call app detection ────────────────────────────────────────────

    def is_call_app_active(self) -> bool:
        """Check if a known call/conference app is running.

        Uses pgrep to scan running processes.

        Returns:
            True if a call app process is detected.
        """
        try:
            result = subprocess.run(
                ["ps", "-e", "-o", "comm="],
                capture_output=True, text=True, timeout=5,
            )
            for line in result.stdout.splitlines():
                proc_name = line.strip()
                if _CALL_APP_RE.search(proc_name):
                    if not self._call_app_detected:
                        logger.info("Call app detected: %s — screen reading suspended", proc_name)
                    self._call_app_detected = True
                    return True
        except Exception as exc:
            logger.error("Process detection failed: %s", exc)

        self._call_app_detected = False
        return False

    def suspend_screen_reading(self) -> None:
        """Suspend screen reading (coarse mitigation for call privacy)."""
        self._suspended = True
        logger.warning("Screen reading suspended")

    def resume_screen_reading(self) -> None:
        """Resume screen reading."""
        self._suspended = False
        logger.info("Screen reading resumed")

    @property
    def suspended(self) -> bool:
        return self._suspended

    @property
    def call_app_active(self) -> bool:
        return self._call_app_detected

    def __repr__(self) -> str:
        return (
            f"ScreenReader(method={self._capture_method}, "
            f"suspended={self._suspended}, "
            f"call_app={self._call_app_detected})"
        )
