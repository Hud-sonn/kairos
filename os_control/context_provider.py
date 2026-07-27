"""Screen context provider — captures desktop state and formats it for brain prompts.

Provides a text description of the current screen state (active window,
window list, screenshot description) that can be injected into the
brain's system prompt so it knows what's on screen.
"""

from __future__ import annotations

import logging
from typing import Any

from os_control.screen_reader import ScreenReader
from os_control.window_manager import WindowManager, WindowInfo
from os_control.permissions import PermissionGate, ActionCategory

logger = logging.getLogger(__name__)


class ScreenContextProvider:
    """Builds a text description of the current screen state for the brain.

    Usage:
        provider = ScreenContextProvider(screen_reader, window_manager, permission_gate)
        context = provider.get_context()
        # → "Active window: Firefox (1920x1080 at 0,0). Windows: ..."
    """

    def __init__(
        self,
        screen_reader: ScreenReader | None = None,
        window_manager: WindowManager | None = None,
        permission_gate: PermissionGate | None = None,
        max_windows: int = 10,
    ) -> None:
        self.screen_reader = screen_reader or ScreenReader()
        self.window_manager = window_manager or WindowManager()
        self.permission_gate = permission_gate or PermissionGate()
        self.max_windows = max_windows

    def get_context(self, capture_screen: bool = False) -> str:
        """Get a text description of the current screen state.

        Args:
            capture_screen: If True, also capture a screenshot (expensive).
                Only do this when the brain explicitly needs visual context.

        Returns:
            Multi-line string describing the screen state.
        """
        parts: list[str] = ["[Current screen state]"]

        # Call app detection (safe — no permission needed)
        if self.screen_reader.is_call_app_active():
            parts.append("  Call/conference app active — screen reading suspended")

        # Active window (safe)
        result = self.permission_gate.check(ActionCategory.WINDOW_GET_ACTIVE)
        if result.allowed:
            active = self._get_active_window_info()
            if active:
                parts.append(f"  Active window: {active}")
        else:
            parts.append("  Active window: (permission denied)")

        # Window list (safe)
        result = self.permission_gate.check(ActionCategory.WINDOW_LIST)
        if result.allowed:
            windows = self._get_window_list()
            if windows:
                parts.append(f"  Open windows: {', '.join(windows[:self.max_windows])}")

        # Screen capture (requires permission, expensive)
        if capture_screen:
            screen_desc = self._get_screen_description()
            if screen_desc:
                parts.append(f"  Screen: {screen_desc}")

        return "\n".join(parts)

    # ── Internal helpers ───────────────────────────────────────────────

    def _get_active_window_info(self) -> str | None:
        try:
            win = self.window_manager.get_active_window()
            if not win:
                return None
            return f"{win.title} ({win.width}x{win.height} at {win.x},{win.y})"
        except Exception as exc:
            logger.debug("Failed to get active window: %s", exc)
            return None

    def _get_window_list(self) -> list[str]:
        try:
            windows = self.window_manager.list_windows()
            return [f"{w.title} ({w.width}x{w.height})" for w in windows if w.title]
        except Exception as exc:
            logger.debug("Failed to list windows: %s", exc)
            return []

    def _get_screen_description(self) -> str | None:
        try:
            result = self.permission_gate.check(ActionCategory.SCREEN_READ)
            if not result.allowed:
                return None
            png_data = self.screen_reader.capture_fullscreen()
            if png_data:
                return f"captured ({len(png_data)} bytes)"
            return None
        except Exception as exc:
            logger.debug("Screen capture failed: %s", exc)
            return None

    def __repr__(self) -> str:
        return f"ScreenContextProvider(max_windows={self.max_windows})"
