"""OS action parser — parses brain responses for OS commands, gates through permissions, executes.

The brain can include OS commands inline in its response text.
Supported commands:

  [CLICK x y]           — click at coordinates
  [RIGHTCLICK x y]      — right-click at coordinates
  [DOUBLECLICK x y]     — double-click at coordinates
  [TYPE text]           — type text
  [KEY key1+key2]       — press key combination (e.g. KEY Ctrl+C)
  [SCROLL clicks]       — scroll (positive=down, negative=up)
  [MOVE x y]            — move mouse to coordinates
  [FOCUS title]         — focus window by title
  [CLOSE]               — close active window
  [WINSIZE w h]         — resize active window

The parser extracts these, gates each through PermissionGate, executes
them via InputController/WindowManager, and returns cleaned text.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from os_control.input_control import InputController
from os_control.window_manager import WindowManager
from os_control.permissions import PermissionGate, ActionCategory, PermissionResult

logger = logging.getLogger(__name__)


# ─── Command regex ─────────────────────────────────────────────────────────

# Pattern: [COMMAND arg1 arg2 ...]
_CMD_RE = re.compile(r"\[\s*(\w+)\s*(.*?)\s*\]")

# Mapping from command name → ActionCategory
_CMD_CATEGORY: dict[str, ActionCategory] = {
    "CLICK": ActionCategory.INPUT_CLICK,
    "RIGHTCLICK": ActionCategory.INPUT_CLICK,
    "DOUBLECLICK": ActionCategory.INPUT_CLICK,
    "TYPE": ActionCategory.INPUT_TYPE,
    "KEY": ActionCategory.INPUT_KEY,
    "SCROLL": ActionCategory.INPUT_SCROLL,
    "MOVE": ActionCategory.INPUT_MOVE,
    "FOCUS": ActionCategory.WINDOW_FOCUS,
    "CLOSE": ActionCategory.WINDOW_CLOSE,
    "WINSIZE": ActionCategory.WINDOW_RESIZE,
}


class OSActionParser:
    """Parses brain responses for OS commands, gates through permissions, executes.

    Usage:
        parser = OSActionParser(input_controller, window_manager, permission_gate)
        clean_text, results = parser.parse_and_execute(brain_response, context=...)
        speak(clean_text)
    """

    def __init__(
        self,
        input_controller: InputController | None = None,
        window_manager: WindowManager | None = None,
        permission_gate: PermissionGate | None = None,
        on_permission_request: Callable[[str, str, str], bool] | None = None,
    ) -> None:
        """Args:
            on_permission_request: Called with (command, category, context)
                when an action needs user approval. Should return True if
                permission was granted (blocking wait), False otherwise.
                Signature: fn(cmd_name: str, category: str, context: str) -> bool
        """
        self.input = input_controller or InputController()
        self.wm = window_manager or WindowManager()
        self.gate = permission_gate or PermissionGate()
        self.on_permission_request = on_permission_request

    def parse_and_execute(
        self,
        text: str,
        context: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        """Parse text for OS commands, execute them, return clean text.

        Args:
            text: Brain response text that may contain [COMMAND ...] markers.
            context: Description of why these actions are being taken
                     (used in permission prompts).

        Returns:
            Tuple of (clean_text, results).
            clean_text: Original text with command markers removed.
            results: List of dicts with keys:
                command, args, allowed, success, error
        """
        results: list[dict[str, Any]] = []
        clean_parts: list[str] = []
        last_end = 0

        for match in _CMD_RE.finditer(text):
            start, end = match.start(), match.end()

            # Add any text between commands
            if start > last_end:
                clean_parts.append(text[last_end:start])
            last_end = end

            cmd_name = match.group(1).upper()
            args_str = match.group(2).strip()

            result = self._execute_command(cmd_name, args_str, context)
            results.append(result)

            # If command was executed, note it in the cleaned text
            if result["success"]:
                clean_parts.append(f"(executed: {cmd_name})")
            elif not result["allowed"]:
                clean_parts.append(f"(blocked: {cmd_name} needs permission)")

        # Remaining text after last command
        if last_end < len(text):
            clean_parts.append(text[last_end:])

        clean_text = "".join(clean_parts).strip()
        return clean_text, results

    # ── Command execution ──────────────────────────────────────────────

    def _execute_command(
        self,
        cmd: str,
        args: str,
        context: str,
    ) -> dict[str, Any]:
        """Execute a single command with permission check.

        Returns:
            dict with keys: command, args, allowed, success, error
        """
        base: dict[str, Any] = {
            "command": cmd,
            "args": args,
            "allowed": False,
            "success": False,
            "error": None,
        }

        category = _CMD_CATEGORY.get(cmd)
        if category is None:
            base["error"] = f"Unknown command: {cmd}"
            return base

        # Permission check
        perm = self.gate.check(category, context=context)
        if not perm.allowed:
            base["error"] = perm.reason
            base["category"] = category.value if hasattr(category, 'value') else str(category)
            logger.info("OS action blocked: %s (%s)", cmd, perm.reason)

            # If action needs confirmation, ask user via callback (blocks until response)
            if self.on_permission_request and "requires confirmation" in (perm.reason or ""):
                try:
                    granted = self.on_permission_request(cmd, category, context)
                except Exception as exc:
                    logger.warning("Permission request callback failed: %s", exc)
                    granted = False
                if granted:
                    # Re-check — gate should now allow it
                    perm = self.gate.check(category, context=context)
                    if perm.allowed:
                        base["error"] = None
                        base["allowed"] = True

            if not base["allowed"]:
                return base

        base["allowed"] = True

        try:
            success = self._dispatch(cmd, args)
            base["success"] = success
            if not success:
                base["error"] = f"Command '{cmd}' returned failure"
        except Exception as exc:
            base["error"] = str(exc)
            logger.error("OS action failed: %s %s — %s", cmd, args, exc)

        return base

    def _dispatch(self, cmd: str, args: str) -> bool:
        """Dispatch to the appropriate handler method."""
        handler = _HANDLERS.get(cmd)
        if handler is None:
            return False
        return handler(self, args)

    # ── Handlers ───────────────────────────────────────────────────────

    def _handle_click(self, args: str) -> bool:
        parts = args.split()
        if len(parts) >= 2:
            x, y = int(parts[0]), int(parts[1])
            self.input.click(x, y)
        else:
            self.input.click()
        return True

    def _handle_rightclick(self, args: str) -> bool:
        parts = args.split()
        if len(parts) >= 2:
            x, y = int(parts[0]), int(parts[1])
            self.input.right_click(x, y)
        else:
            self.input.right_click()
        return True

    def _handle_doubleclick(self, args: str) -> bool:
        parts = args.split()
        if len(parts) >= 2:
            x, y = int(parts[0]), int(parts[1])
            self.input.double_click(x, y)
        else:
            self.input.double_click()
        return True

    def _handle_type(self, args: str) -> bool:
        self.input.type_text(args)
        return True

    def _handle_key(self, args: str) -> bool:
        keys = [k.strip() for k in args.split("+")]
        self.input.key_combo(*keys)
        return True

    def _handle_scroll(self, args: str) -> bool:
        clicks = int(args.strip()) if args.strip() else 1
        self.input.scroll(clicks)
        return True

    def _handle_move(self, args: str) -> bool:
        parts = args.split()
        if len(parts) >= 2:
            x, y = int(parts[0]), int(parts[1])
            self.input.move_mouse(x, y)
            return True
        return False

    def _handle_focus(self, args: str) -> bool:
        if not args:
            return False
        windows = self.wm.list_windows()
        for win in windows:
            if args.lower() in win.title.lower():
                return self.wm.focus_window(win.id)
        return False

    def _handle_close(self, args: str) -> bool:
        active = self.wm.get_active_window()
        if active:
            return self.wm.close_window(active.id)
        return False

    def _handle_winsize(self, args: str) -> bool:
        parts = args.split()
        if len(parts) >= 2:
            w, h = int(parts[0]), int(parts[1])
            active = self.wm.get_active_window()
            if active:
                return self.wm.resize_window(active.id, w, h)
        return False


# ─── Handler registry ──────────────────────────────────────────────────────

_HANDLERS: dict[str, Any] = {
    "CLICK": OSActionParser._handle_click,
    "RIGHTCLICK": OSActionParser._handle_rightclick,
    "DOUBLECLICK": OSActionParser._handle_doubleclick,
    "TYPE": OSActionParser._handle_type,
    "KEY": OSActionParser._handle_key,
    "SCROLL": OSActionParser._handle_scroll,
    "MOVE": OSActionParser._handle_move,
    "FOCUS": OSActionParser._handle_focus,
    "CLOSE": OSActionParser._handle_close,
    "WINSIZE": OSActionParser._handle_winsize,
}


def clean_os_commands(text: str) -> str:
    """Remove all [COMMAND ...] markers from text without executing.

    Useful for testing or when you just want to see the clean text.
    """
    result = _CMD_RE.sub("", text)
    # Collapse multiple spaces left by removed commands
    import re as _re
    return _re.sub(r" +", " ", result).strip()
