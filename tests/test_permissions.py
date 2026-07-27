"""Tests for the OS control permission system (Phase 3).

Uses unittest — no X11/display required.
Tests validate the permission gate logic in isolation.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from os_control.permissions import (
    PermissionGate,
    PermissionResult,
    ActionCategory,
    PermissionLevel,
)


class TestPermissionGate(unittest.TestCase):
    """Permission gate tests (isolated, no X11 needed)."""

    def setUp(self):
        # Use a temp file for each test to avoid state leakage
        self.tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
        self.tmp.close()
        self.gate = PermissionGate(config_path=self.tmp.name)

    def tearDown(self):
        Path(self.tmp.name).unlink(missing_ok=True)

    # ── Safe actions ──────────────────────────────────────────────────

    def test_safe_action_is_allowed(self):
        result = self.gate.check(ActionCategory.SCREEN_READ)
        self.assertTrue(result.allowed)
        self.assertEqual(result.level, PermissionLevel.ALLOWED)

    def test_safe_action_window_list(self):
        result = self.gate.check(ActionCategory.WINDOW_LIST)
        self.assertTrue(result.allowed)

    def test_safe_action_get_active(self):
        result = self.gate.check(ActionCategory.WINDOW_GET_ACTIVE)
        self.assertTrue(result.allowed)

    # ── Unsafe actions ────────────────────────────────────────────────

    def test_unsafe_action_requires_confirmation(self):
        result = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertFalse(result.allowed)
        self.assertTrue(result.requires_confirmation)
        self.assertEqual(result.level, PermissionLevel.PENDING_CONFIRMATION)

    def test_input_type_requires_confirmation(self):
        result = self.gate.check(ActionCategory.INPUT_TYPE)
        self.assertFalse(result.allowed)
        self.assertTrue(result.requires_confirmation)

    def test_window_close_requires_confirmation(self):
        result = self.gate.check(ActionCategory.WINDOW_CLOSE)
        self.assertFalse(result.allowed)

    def test_clipboard_write_requires_confirmation(self):
        result = self.gate.check(ActionCategory.CLIPBOARD_WRITE)
        self.assertFalse(result.allowed)

    # ─── Session grants ───────────────────────────────────────────────

    def test_session_grant_allows(self):
        result1 = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertFalse(result1.allowed)

        self.gate.grant(ActionCategory.INPUT_CLICK)

        result2 = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertTrue(result2.allowed)

    def test_session_grant_does_not_persist(self):
        self.gate.grant(ActionCategory.INPUT_CLICK)

        # New gate instance (same file) should not have the grant
        gate2 = PermissionGate(config_path=self.tmp.name)
        result = gate2.check(ActionCategory.INPUT_CLICK)
        self.assertFalse(result.allowed)

    # ── Persistent always_allow ───────────────────────────────────────

    def test_always_allow_persists(self):
        self.gate.always_allow(ActionCategory.INPUT_CLICK)

        # New gate instance should still allow
        gate2 = PermissionGate(config_path=self.tmp.name)
        result = gate2.check(ActionCategory.INPUT_CLICK)
        self.assertTrue(result.allowed)
        self.assertEqual(result.level, PermissionLevel.ALWAYS_ALLOW)

    # ── Persistent always_deny ────────────────────────────────────────

    def test_always_deny(self):
        self.gate.always_deny(ActionCategory.WINDOW_CLOSE)

        result = self.gate.check(ActionCategory.WINDOW_CLOSE)
        self.assertFalse(result.allowed)
        self.assertEqual(result.level, PermissionLevel.ALWAYS_DENY)

    def test_always_allow_overrides_always_deny(self):
        self.gate.always_deny(ActionCategory.INPUT_CLICK)
        self.gate.always_allow(ActionCategory.INPUT_CLICK)

        result = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertTrue(result.allowed)

    # ── String actions (not enum) ─────────────────────────────────────

    def test_string_action_lookup(self):
        result = self.gate.check("screen.read")
        self.assertTrue(result.allowed)

        result = self.gate.check("input.click")
        self.assertFalse(result.allowed)

    # ── Safe action additions ─────────────────────────────────────────

    def test_add_safe_action(self):
        self.gate.add_safe_action(ActionCategory.INPUT_CLICK)
        result = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertTrue(result.allowed)

    # ── Context ───────────────────────────────────────────────────────

    def test_context_is_preserved(self):
        result = self.gate.check(ActionCategory.INPUT_CLICK, context="Click search button")
        self.assertEqual(result.context, "Click search button")

    # ── Permission file creation ──────────────────────────────────────

    def test_permission_file_created(self):
        path = Path(self.tmp.name)
        self.assertTrue(path.exists())

        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        self.assertIn("safe_actions", data)
        self.assertIn("always_allow", data)
        self.assertIn("always_deny", data)

    def test_safe_actions_include_defaults(self):
        safe = self.gate.safe_actions
        self.assertIn("screen.read", safe)
        self.assertIn("window.list", safe)
        self.assertIn("window.get_active", safe)

    # ── Reload ────────────────────────────────────────────────────────

    def test_reload_picks_up_changes(self):
        self.gate.always_allow(ActionCategory.INPUT_CLICK)
        self.gate.revoke_session(ActionCategory.INPUT_CLICK)

        # Modify file externally
        import yaml
        with open(self.tmp.name) as f:
            data = yaml.safe_load(f)
        data["always_allow"].remove("input.click")
        with open(self.tmp.name, "w") as f:
            yaml.dump(data, f)

        self.gate.reload()
        result = self.gate.check(ActionCategory.INPUT_CLICK)
        self.assertFalse(result.allowed)


if __name__ == "__main__":
    unittest.main()
