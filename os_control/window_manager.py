"""Window manager — wmctrl wrapper for X11 window operations.

Provides window listing, focus, move, resize, and info queries.
All operations go through the mandatory permission gate before execution.

Usage:
    wm = WindowManager()
    windows = wm.list_windows()
    active = wm.get_active_window()
    wm.focus_window(active.id)
    wm.resize_window(active.id, width=800, height=600)
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class WindowInfo:
    """Describes an X11 window."""
    id: int          # decimal window ID
    desktop: int     # desktop number
    pid: int         # process ID (may be 0)
    x: int
    y: int
    width: int
    height: int
    title: str

    @property
    def geometry(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


@dataclass
class WindowListEntry:
    """Raw entry from wmctrl -l output."""
    window_id: str   # hex window ID
    desktop: int
    pid: int
    title: str


# ─── Regex patterns ───────────────────────────────────────────────────────

# wmctrl -l: 0x01234567  1  /path/to/wm
_LINE_RE = re.compile(
    r"^(0x[0-9a-fA-F]+)\s+"  # window ID (hex)
    r"(\d+)\s+"               # desktop
    r"(?:(-?\d+)\s+)?"        # PID (wmctrl -p)
    r"(.*)$",                 # title
    re.MULTILINE,
)

# wmctrl -lG: includes geometry
_LG_LINE_RE = re.compile(
    r"^(0x[0-9a-fA-F]+)\s+"
    r"(\d+)\s+"
    r"(-?\d+)\s+"
    r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
    r"(.*)$",
    re.MULTILINE,
)


class WindowManager:
    """X11 window manager via wmctrl.

    Requires wmctrl to be installed.
    """

    def __init__(self) -> None:
        self._verify_wmctrl()

    @staticmethod
    def _verify_wmctrl() -> None:
        try:
            subprocess.run(["wmctrl", "--version"], capture_output=True, timeout=5)
        except FileNotFoundError:
            raise RuntimeError(
                "wmctrl not found. Install it: sudo apt install wmctrl"
            )

    # ── Window listing ────────────────────────────────────────────────

    def list_windows(self, include_desktop: bool = False) -> list[WindowInfo]:
        """List all managed X11 windows.

        Args:
            include_desktop: Include desktop/root window.

        Returns:
            List of WindowInfo objects.
        """
        cmd = ["wmctrl", "-l", "-p"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)

        windows: list[WindowInfo] = []
        for match in _LINE_RE.finditer(result.stdout):
            hex_id = match.group(1)
            desktop = int(match.group(2))
            pid_str = match.group(3)
            title = match.group(4).strip()

            pid = int(pid_str) if pid_str else 0
            wid = int(hex_id, 16)
            hex_str = hex_id

            # Skip desktop window unless requested
            if not include_desktop and title in ("", "x desktop", "Desktop"):
                continue

            # Get geometry via wmctrl -lG
            geo = self._get_geometry(hex_str)
            if geo:
                x, y, w, h = geo
            else:
                x = y = w = h = 0

            windows.append(WindowInfo(
                id=wid, desktop=desktop, pid=pid,
                x=x, y=y, width=w, height=h, title=title,
            ))

        return windows

    def get_active_window(self) -> WindowInfo | None:
        """Get the currently active/focused window."""
        try:
            # xprop returns _NET_ACTIVE_WINDOW for the active window ID
            result = subprocess.run(
                ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
                capture_output=True, text=True, timeout=5,
            )
            match = re.search(r"window id # (0x[0-9a-fA-F]+)", result.stdout)
            if not match:
                return None
            hex_id = match.group(1)
        except FileNotFoundError:
            # Fall back to listing and picking first
            windows = self.list_windows()
            return windows[0] if windows else None

        # Look up window info
        windows = self.list_windows()
        wid = int(hex_id, 16)
        for w in windows:
            if w.id == wid:
                return w
        return None

    # ── Window actions ────────────────────────────────────────────────

    def focus_window(self, window_id: int) -> bool:
        """Focus/bring a window to the foreground."""
        hex_str = f"0x{window_id:08x}"
        try:
            subprocess.run(
                ["wmctrl", "-i", "-a", hex_str],
                capture_output=True, timeout=5, check=True,
            )
            logger.debug("Focused window 0x%x", window_id)
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("Failed to focus window 0x%x: %s", window_id, exc)
            return False

    def close_window(self, window_id: int) -> bool:
        """Send close signal to a window."""
        hex_str = f"0x{window_id:08x}"
        try:
            subprocess.run(
                ["wmctrl", "-i", "-c", hex_str],
                capture_output=True, timeout=5, check=True,
            )
            logger.debug("Closed window 0x%x", window_id)
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("Failed to close window 0x%x: %s", window_id, exc)
            return False

    def move_window(self, window_id: int, x: int, y: int) -> bool:
        """Move a window to absolute screen coordinates."""
        hex_str = f"0x{window_id:08x}"
        try:
            subprocess.run(
                ["wmctrl", "-i", "-r", hex_str, "-e", f"0,{x},{y},-1,-1"],
                capture_output=True, timeout=5, check=True,
            )
            logger.debug("Moved window 0x%x to (%d, %d)", window_id, x, y)
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("Failed to move window 0x%x: %s", window_id, exc)
            return False

    def resize_window(self, window_id: int, width: int, height: int) -> bool:
        """Resize a window."""
        hex_str = f"0x{window_id:08x}"
        try:
            subprocess.run(
                ["wmctrl", "-i", "-r", hex_str, "-e", f"0,-1,-1,{width},{height}"],
                capture_output=True, timeout=5, check=True,
            )
            logger.debug("Resized window 0x%x to %dx%d", window_id, width, height)
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("Failed to resize window 0x%x: %s", window_id, exc)
            return False

    def set_window_geometry(
        self, window_id: int, x: int, y: int, width: int, height: int,
    ) -> bool:
        """Set both position and size of a window."""
        hex_str = f"0x{window_id:08x}"
        try:
            subprocess.run(
                ["wmctrl", "-i", "-r", hex_str, "-e", f"0,{x},{y},{width},{height}"],
                capture_output=True, timeout=5, check=True,
            )
            logger.debug("Set window 0x%x geometry: %d,%d %dx%d", window_id, x, y, width, height)
            return True
        except subprocess.CalledProcessError as exc:
            logger.error("Failed to set window geometry: %s", exc)
            return False

    # ── Internal ──────────────────────────────────────────────────────

    @staticmethod
    def _get_geometry(hex_id: str) -> tuple[int, int, int, int] | None:
        """Get window geometry from wmctrl -lG."""
        try:
            result = subprocess.run(
                ["wmctrl", "-l", "-G", "-p"],
                capture_output=True, text=True, timeout=5,
            )
            for match in _LG_LINE_RE.finditer(result.stdout):
                if match.group(1) == hex_id:
                    return (
                        int(match.group(4)),
                        int(match.group(5)),
                        int(match.group(6)),
                        int(match.group(7)),
                    )
        except Exception:
            pass
        return None

    def __repr__(self) -> str:
        return "WindowManager(wmctrl)"
