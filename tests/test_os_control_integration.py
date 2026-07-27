"""Tests for OS control pipeline integration — context provider + action parser.

All X11-dependent classes are mocked so tests run headless.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from os_control.context_provider import ScreenContextProvider
from os_control.action_parser import OSActionParser, clean_os_commands
from os_control.permissions import PermissionGate, ActionCategory, PermissionResult


# =============================================================================
# Helpers
# =============================================================================

def _allow_all(action, context=""):
    return PermissionResult(action=action, allowed=True, level="allowed")


def _deny_all(action, context=""):
    return PermissionResult(action=action, allowed=False, level="denied", requires_confirmation=True)


# =============================================================================
# ScreenContextProvider
# =============================================================================

class TestScreenContextProvider(unittest.TestCase):
    """ScreenContextProvider tests with mocked X11 dependencies."""

    def setUp(self):
        self.mock_sr = MagicMock()
        self.mock_wm = MagicMock()
        self.mock_gate = MagicMock()

        self.provider = ScreenContextProvider(
            screen_reader=self.mock_sr,
            window_manager=self.mock_wm,
            permission_gate=self.mock_gate,
        )

    def test_get_context_shows_active_window(self):
        self.mock_gate.check.return_value = PermissionResult(
            action="window.get_active", allowed=True, level="allowed",
        )
        mock_win = MagicMock()
        mock_win.title = "Firefox"
        mock_win.width = 1920
        mock_win.height = 1080
        mock_win.x = 0
        mock_win.y = 0
        self.mock_wm.get_active_window.return_value = mock_win

        ctx = self.provider.get_context()
        self.assertIn("Firefox", ctx)
        self.assertIn("1920x1080", ctx)

    def test_get_context_no_active_window(self):
        self.mock_gate.check.return_value = PermissionResult(
            action="window.get_active", allowed=True, level="allowed",
        )
        self.mock_wm.get_active_window.return_value = None

        ctx = self.provider.get_context()
        self.assertNotIn("Active window:", ctx)

    def test_get_context_active_window_permission_denied(self):
        self.mock_gate.check.return_value = PermissionResult(
            action="window.get_active", allowed=False, level="denied",
        )
        ctx = self.provider.get_context()
        self.assertIn("permission denied", ctx)

    def test_get_context_shows_window_list(self):
        def check_side_effect(action, context=""):
            if action == ActionCategory.WINDOW_LIST:
                return PermissionResult(action=action, allowed=True, level="allowed")
            return PermissionResult(action=action, allowed=True, level="allowed")
        self.mock_gate.check.side_effect = check_side_effect

        mock_win1 = MagicMock()
        mock_win1.title = "Terminal"
        mock_win1.width = 800
        mock_win1.height = 600
        mock_win2 = MagicMock()
        mock_win2.title = "Firefox"
        mock_win2.width = 1920
        mock_win2.height = 1080
        self.mock_wm.list_windows.return_value = [mock_win1, mock_win2]

        ctx = self.provider.get_context()
        self.assertIn("Terminal", ctx)
        self.assertIn("Firefox", ctx)

    def test_get_context_call_app_detected(self):
        self.mock_sr.is_call_app_active.return_value = True
        ctx = self.provider.get_context()
        self.assertIn("Call/conference app active", ctx)

    def test_get_context_screen_capture(self):
        def check_side_effect(action, context=""):
            if action in (ActionCategory.SCREEN_READ, ActionCategory.WINDOW_GET_ACTIVE, ActionCategory.WINDOW_LIST):
                return PermissionResult(action=action, allowed=True, level="allowed")
            return PermissionResult(action=action, allowed=True, level="allowed")
        self.mock_gate.check.side_effect = check_side_effect
        self.mock_sr.capture_fullscreen.return_value = b"PNG data here"

        ctx = self.provider.get_context(capture_screen=True)
        self.assertIn("captured", ctx)
        self.assertIn("bytes", ctx)

    def test_get_context_screen_capture_denied(self):
        self.mock_gate.check.return_value = PermissionResult(
            action="screen.read", allowed=False, level="denied",
        )
        ctx = self.provider.get_context(capture_screen=True)
        self.assertNotIn("captured", ctx)

    def test_repr(self):
        r = repr(self.provider)
        self.assertIn("ScreenContextProvider", r)


# =============================================================================
# clean_os_commands
# =============================================================================

class TestCleanOSCommands(unittest.TestCase):

    def test_removes_single_command(self):
        result = clean_os_commands("Clicking now [CLICK 500 300]. Done.")
        self.assertEqual(result, "Clicking now . Done.")

    def test_removes_multiple_commands(self):
        result = clean_os_commands("[CLICK 100 200] then [TYPE hello]")
        self.assertEqual(result, "then")

    def test_no_commands(self):
        result = clean_os_commands("Just a normal response.")
        self.assertEqual(result, "Just a normal response.")

    def test_empty_text(self):
        self.assertEqual(clean_os_commands(""), "")

    def test_command_variations(self):
        result = clean_os_commands("text [CLOSE] more [KEY Ctrl+C] end")
        self.assertEqual(result, "text more end")


# =============================================================================
# OSActionParser
# =============================================================================

class TestOSActionParser(unittest.TestCase):
    """OSActionParser tests with mocked X11 dependencies."""

    def setUp(self):
        self.mock_input = MagicMock()
        self.mock_wm = MagicMock()
        self.mock_gate = MagicMock()
        # Default: allow all
        self.mock_gate.check.return_value = PermissionResult(
            action="", allowed=True, level="allowed",
        )

        self.parser = OSActionParser(
            input_controller=self.mock_input,
            window_manager=self.mock_wm,
            permission_gate=self.mock_gate,
        )

    # ── CLICK ──────────────────────────────────────────────────────────

    def test_click_with_coords(self):
        clean, results = self.parser.parse_and_execute("[CLICK 500 300]", "test")
        self.mock_input.click.assert_called_once_with(500, 300)
        self.assertTrue(results[0]["success"])

    def test_click_without_coords(self):
        clean, results = self.parser.parse_and_execute("[CLICK]", "test")
        self.mock_input.click.assert_called_once()
        self.assertTrue(results[0]["success"])

    # ── RIGHTCLICK ─────────────────────────────────────────────────────

    def test_rightclick(self):
        clean, results = self.parser.parse_and_execute("[RIGHTCLICK 100 200]", "test")
        self.mock_input.right_click.assert_called_once_with(100, 200)
        self.assertTrue(results[0]["success"])

    # ── DOUBLECLICK ────────────────────────────────────────────────────

    def test_doubleclick(self):
        clean, results = self.parser.parse_and_execute("[DOUBLECLICK 100 200]", "test")
        self.mock_input.double_click.assert_called_once_with(100, 200)
        self.assertTrue(results[0]["success"])

    # ── TYPE ───────────────────────────────────────────────────────────

    def test_type_text(self):
        clean, results = self.parser.parse_and_execute('[TYPE Hello World]', "test")
        self.mock_input.type_text.assert_called_once_with("Hello World")
        self.assertTrue(results[0]["success"])

    # ── KEY ────────────────────────────────────────────────────────────

    def test_key_combo(self):
        clean, results = self.parser.parse_and_execute("[KEY Ctrl+C]", "test")
        self.mock_input.key_combo.assert_called_once_with("Ctrl", "C")
        self.assertTrue(results[0]["success"])

    def test_key_single(self):
        clean, results = self.parser.parse_and_execute("[KEY Return]", "test")
        self.mock_input.key_combo.assert_called_once_with("Return")
        self.assertTrue(results[0]["success"])

    # ── SCROLL ─────────────────────────────────────────────────────────

    def test_scroll_down(self):
        clean, results = self.parser.parse_and_execute("[SCROLL 3]", "test")
        self.mock_input.scroll.assert_called_once_with(3)
        self.assertTrue(results[0]["success"])

    def test_scroll_default(self):
        clean, results = self.parser.parse_and_execute("[SCROLL]", "test")
        self.mock_input.scroll.assert_called_once_with(1)

    # ── MOVE ───────────────────────────────────────────────────────────

    def test_move_mouse(self):
        clean, results = self.parser.parse_and_execute("[MOVE 100 200]", "test")
        self.mock_input.move_mouse.assert_called_once_with(100, 200)
        self.assertTrue(results[0]["success"])

    def test_move_invalid_args(self):
        clean, results = self.parser.parse_and_execute("[MOVE 100]", "test")
        self.assertFalse(results[0]["success"])

    # ── FOCUS ──────────────────────────────────────────────────────────

    def test_focus_window(self):
        mock_win = MagicMock()
        mock_win.id = 12345
        mock_win.title = "Firefox"
        self.mock_wm.list_windows.return_value = [mock_win]

        clean, results = self.parser.parse_and_execute('[FOCUS firefox]', "test")
        self.mock_wm.focus_window.assert_called_once_with(12345)
        self.assertTrue(results[0]["success"])

    def test_focus_window_no_match(self):
        self.mock_wm.list_windows.return_value = []
        clean, results = self.parser.parse_and_execute('[FOCUS nothing]', "test")
        self.assertFalse(results[0]["success"])

    def test_focus_window_no_title(self):
        clean, results = self.parser.parse_and_execute("[FOCUS]", "test")
        self.assertFalse(results[0]["success"])

    # ── CLOSE ──────────────────────────────────────────────────────────

    def test_close_active_window(self):
        mock_win = MagicMock()
        mock_win.id = 12345
        self.mock_wm.get_active_window.return_value = mock_win

        clean, results = self.parser.parse_and_execute("[CLOSE]", "test")
        self.mock_wm.close_window.assert_called_once_with(12345)
        self.assertTrue(results[0]["success"])

    def test_close_no_active_window(self):
        self.mock_wm.get_active_window.return_value = None
        clean, results = self.parser.parse_and_execute("[CLOSE]", "test")
        self.assertFalse(results[0]["success"])

    # ── WINSIZE ────────────────────────────────────────────────────────

    def test_winsize(self):
        mock_win = MagicMock()
        mock_win.id = 12345
        self.mock_wm.get_active_window.return_value = mock_win

        clean, results = self.parser.parse_and_execute("[WINSIZE 800 600]", "test")
        self.mock_wm.resize_window.assert_called_once_with(12345, 800, 600)
        self.assertTrue(results[0]["success"])

    def test_winsize_no_active(self):
        self.mock_wm.get_active_window.return_value = None
        clean, results = self.parser.parse_and_execute("[WINSIZE 800 600]", "test")
        self.assertFalse(results[0]["success"])

    # ── Clean text ─────────────────────────────────────────────────────

    def test_clean_text_contains_executed_note(self):
        clean, results = self.parser.parse_and_execute("[CLICK 500 300]", "test")
        self.assertIn("executed", clean)

    def test_clean_text_preserves_surrounding(self):
        clean, results = self.parser.parse_and_execute(
            "Opening browser. [CLICK 100 200] There you go.", "test"
        )
        self.assertIn("Opening browser", clean)
        self.assertIn("There you go", clean)

    def test_clean_text_blocked_note(self):
        self.mock_gate.check.return_value = PermissionResult(
            action="", allowed=False, level="denied", requires_confirmation=True,
        )
        clean, results = self.parser.parse_and_execute("[CLICK 500 300]", "test")
        self.assertIn("blocked", clean)
        self.assertFalse(results[0]["allowed"])

    # ── Multiple commands ──────────────────────────────────────────────

    def test_multiple_commands(self):
        clean, results = self.parser.parse_and_execute(
            "[CLICK 100 200] [TYPE hello]", "test"
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(results[0]["success"])
        self.assertTrue(results[1]["success"])

    # ── Unknown command ────────────────────────────────────────────────

    def test_unknown_command(self):
        clean, results = self.parser.parse_and_execute("[UNKNOWN]", "test")
        self.assertIn("Unknown command", results[0]["error"])

    # ── No commands ────────────────────────────────────────────────────

    def test_no_commands(self):
        clean, results = self.parser.parse_and_execute("Just text", "test")
        self.assertEqual(clean, "Just text")
        self.assertEqual(results, [])

    # ── Case insensitivity ─────────────────────────────────────────────

    def test_case_insensitive(self):
        clean, results = self.parser.parse_and_execute("[click 500 300]", "test")
        self.mock_input.click.assert_called_once_with(500, 300)

    # ── Context passed to permission gate ──────────────────────────────

    def test_context_passed_to_gate(self):
        self.parser.parse_and_execute("[CLICK 500 300]", "Click search button")
        call_kwargs = self.mock_gate.check.call_args
        self.assertIn("Click search button", str(call_kwargs))


if __name__ == "__main__":
    unittest.main()
