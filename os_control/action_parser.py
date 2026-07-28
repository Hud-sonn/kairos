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

Permission-requiring actions are deferred (non-blocking). The caller
receives the response text immediately with a note about pending actions.
Deferred actions can be executed later via dispatch_pending() once the
user grants permission.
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

    Permission-requiring actions are deferred rather than blocking — the caller
    gets the response text immediately. Use dispatch_pending() to run deferred
    commands after the user grants permission.

    Usage:
        parser = OSActionParser(input_controller, window_manager, permission_gate)
        clean_text, results = parser.parse_and_execute(brain_response, context=...)
        # results includes 'pending' entries for deferred commands
        # later, once user grants permission:
        result = parser.dispatch_pending(category)
    """

    def __init__(
        self,
        input_controller: InputController | None = None,
        window_manager: WindowManager | None = None,
        permission_gate: PermissionGate | None = None,
        on_permission_needed: Callable[[str, str, str], None] | None = None,
    ) -> None:
        """Args:
            on_permission_needed: Called with (command, category, context)
                when an action needs user approval. Should NOT block.
                Signature: fn(cmd_name: str, category: str, context: str) -> None
        """
        self.input = input_controller or InputController()
        self.wm = window_manager or WindowManager()
        self.gate = permission_gate or PermissionGate()
        self.on_permission_needed = on_permission_needed

        # Deferred commands awaiting user permission
        self._pending_actions: list[dict[str, Any]] = []

    def parse_and_execute(
        self,
        text: str,
        context: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        """Parse text for OS commands, execute safe ones, defer pending ones.

        Args:
            text: Brain response text that may contain [COMMAND ...] markers.
            context: Description of why these actions are being taken
                     (used in permission prompts).

        Returns:
            Tuple of (clean_text, results).
            clean_text: Original text with command markers removed.
            results: List of dicts with keys:
                command, args, allowed, success, error, pending (bool)
        """
        results: list[dict[str, Any]] = []
        clean_parts: list[str] = []
        last_end = 0
        pending_count = 0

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

            if result.get("pending"):
                pending_count += 1
                clean_parts.append(f"(needs permission: {cmd_name})")
            elif result["success"]:
                clean_parts.append(f"(executed: {cmd_name})")
            elif not result["allowed"]:
                clean_parts.append(f"(blocked: {cmd_name})")

        # Remaining text after last command
        if last_end < len(text):
            clean_parts.append(text[last_end:])

        clean_text = "".join(clean_parts).strip()

        if pending_count:
            logger.info("parse_and_execute: %d action(s) deferred for permission", pending_count)

        return clean_text, results

    # ── Pending action dispatch ─────────────────────────────────────────

    def dispatch_pending(self, category: str) -> dict[str, Any] | None:
        """Execute the first pending action matching *category*.

        Called after the user grants permission for *category*.
        Returns the result dict, or None if no matching pending action found.
        """
        idx = next(
            (i for i, a in enumerate(self._pending_actions) if a.get("category") == category),
            None,
        )
        if idx is None:
            return None

        pending = self._pending_actions.pop(idx)
        cmd, args, ctx = pending["command"], pending["args"], pending.get("context", "")

        base: dict[str, Any] = {
            "command": cmd,
            "args": args,
            "allowed": True,
            "success": False,
            "error": None,
            "pending": False,
        }

        try:
            success = self._dispatch(cmd, args)
            base["success"] = success
            if not success:
                base["error"] = f"Command '{cmd}' returned failure"
        except Exception as exc:
            base["error"] = str(exc)
            success = False
            logger.error("Pending OS action failed: %s %s — %s", cmd, args, exc)

        logger.info("Pending action executed: %s (granted=%s)", cmd, success)
        return base

    @property
    def pending_actions(self) -> list[dict[str, Any]]:
        return list(self._pending_actions)

    @property
    def has_pending(self) -> bool:
        return len(self._pending_actions) > 0

    # ── Command execution ──────────────────────────────────────────────

    def _execute_command(
        self,
        cmd: str,
        args: str,
        context: str,
    ) -> dict[str, Any]:
        """Check permission for a single command. If it needs confirmation,
        defer it instead of blocking. Safe actions execute immediately.
        """
        base: dict[str, Any] = {
            "command": cmd,
            "args": args,
            "allowed": False,
            "success": False,
            "error": None,
            "pending": False,
        }

        category = _CMD_CATEGORY.get(cmd)
        if category is None:
            base["error"] = f"Unknown command: {cmd}"
            return base

        perm = self.gate.check(category, context=context)
        if not perm.allowed:
            base["error"] = perm.reason
            base["category"] = category.value if hasattr(category, 'value') else str(category)
            logger.info("OS action blocked: %s (%s)", cmd, perm.reason)

            # Defer instead of blocking
            if "requires confirmation" in (perm.reason or ""):
                base["pending"] = True
                base["allowed"] = False
                self._pending_actions.append({
                    "command": cmd,
                    "args": args,
                    "category": category.value if hasattr(category, 'value') else str(category),
                    "context": context,
                })
                # Notify listener (non-blocking)
                if self.on_permission_needed:
                    try:
                        self.on_permission_needed(cmd, category, context)
                    except Exception as exc:
                        logger.warning("Permission notification failed: %s", exc)
                return base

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
    import re as _re
    return _re.sub(r" +", " ", result).strip()
