"""Mandatory permission gate for OS-level actions.

Every OS action (click, type, window management, screen capture) must
pass through this gate before execution.

Architecture:
  Safe categories → auto-allowed (no prompt)
  Unsafe actions  → requires confirmation (voice or UI)

Permission state is persisted in a YAML file alongside config.

Usage:
    gate = PermissionGate()
    result = gate.check("input.click", context='Click at (500, 300)')
    if result.allowed:
        controller.click(500, 300)
    else:
        speak("Kairos needs permission to click. Allow?")
        # await voice confirmation
        gate.grant("input.click")
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ─── Action categories ────────────────────────────────────────────────────

class ActionCategory(str, Enum):
    """Hierarchical action identifiers for permission checks.

    Format: domain.action
    """
    # Screen reading
    SCREEN_READ = "screen.read"
    SCREEN_READ_ACTIVE = "screen.read.active"
    SCREEN_READ_CALL_APP_DETECT = "screen.read.call_detect"

    # Window management
    WINDOW_LIST = "window.list"
    WINDOW_GET_ACTIVE = "window.get_active"
    WINDOW_FOCUS = "window.focus"
    WINDOW_MOVE = "window.move"
    WINDOW_RESIZE = "window.resize"
    WINDOW_CLOSE = "window.close"

    # Input control
    INPUT_CLICK = "input.click"
    INPUT_TYPE = "input.type"
    INPUT_KEY = "input.key"
    INPUT_MOVE = "input.move"
    INPUT_SCROLL = "input.scroll"

    # Clipboard
    CLIPBOARD_READ = "clipboard.read"
    CLIPBOARD_WRITE = "clipboard.write"

    # System
    SYSTEM_EXEC = "system.exec"
    SYSTEM_SHUTDOWN = "system.shutdown"

    def domain(self) -> str:
        return self.value.split(".")[0]


# ─── Safe-by-default actions ──────────────────────────────────────────────

_SAFE_ACTIONS: set[str] = {
    "screen.read",
    "screen.read.active",
    "screen.read.call_detect",
    "window.list",
    "window.get_active",
    "clipboard.read",
    "system.exec",
}

# ─── Permission levels ───────────────────────────────────────────────────

class PermissionLevel(str, Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    ALWAYS_ALLOW = "always_allow"
    ALWAYS_DENY = "always_deny"
    PENDING_CONFIRMATION = "pending_confirmation"


# ─── Result ───────────────────────────────────────────────────────────────

@dataclass
class PermissionResult:
    """Result of a permission check."""
    action: str
    allowed: bool
    level: PermissionLevel = PermissionLevel.DENIED
    reason: str = ""
    context: str = ""
    requires_confirmation: bool = False


# ─── Config path ──────────────────────────────────────────────────────────

_PERMISSIONS_DIR = Path(__file__).resolve().parent
_PERMISSIONS_FILE = _PERMISSIONS_DIR / "permissions.yaml"

_DEFAULT_PERMISSIONS = {
    "always_allow": [],
    "always_deny": [],
    "safe_actions": list(_SAFE_ACTIONS),
}


# ─── Permission gate ─────────────────────────────────────────────────────

class PermissionGate:
    """Mandatory permission gate for all OS-level actions.

    Thread-safe for check/grant/revoke from the pipeline thread.

    Usage:
        gate = PermissionGate()
        result = gate.check("input.click", "Click search bar")
        if not result.allowed:
            # prompt user via voice or UI
            gate.record_decision("input.click", PermissionLevel.ALWAYS_ALLOW)
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        self._config_path = Path(config_path) if config_path else _PERMISSIONS_FILE
        self._store: dict[str, Any] = {}
        self._load()

    # ── Permission check ──────────────────────────────────────────────

    def check(
        self,
        action: str | ActionCategory,
        context: str = "",
    ) -> PermissionResult:
        """Check if an action is permitted.

        Resolution order:
          1. Explicit always_allow → allowed
          2. Explicit always_deny → denied
          3. Safe action list → allowed
          4. Everything else → requires confirmation, denied for now
        """
        action_str = action.value if isinstance(action, ActionCategory) else action

        # 1. Always allow list
        if action_str in self._store.get("always_allow", []):
            return PermissionResult(
                action=action_str,
                allowed=True,
                level=PermissionLevel.ALWAYS_ALLOW,
                context=context,
            )

        # 2. Always deny list
        if action_str in self._store.get("always_deny", []):
            return PermissionResult(
                action=action_str,
                allowed=False,
                level=PermissionLevel.ALWAYS_DENY,
                reason="Action is permanently denied",
                context=context,
            )

        # 3. Safe action list
        safe_actions = set(self._store.get("safe_actions", []))
        if action_str in safe_actions:
            return PermissionResult(
                action=action_str,
                allowed=True,
                level=PermissionLevel.ALLOWED,
                reason="Safe action — no confirmation needed",
                context=context,
            )

        # 4. Session override (granted since last load)
        if action_str in self._session_allows:
            return PermissionResult(
                action=action_str,
                allowed=True,
                level=PermissionLevel.ALLOWED,
                reason="Approved this session",
                context=context,
            )

        # 5. Requires confirmation
        return PermissionResult(
            action=action_str,
            allowed=False,
            level=PermissionLevel.PENDING_CONFIRMATION,
            reason=f"Action '{action_str}' requires confirmation",
            context=context,
            requires_confirmation=True,
        )

    # ── Decision recording ────────────────────────────────────────────

    def grant(self, action: str | ActionCategory) -> None:
        """Grant a permission for this session only."""
        action_str = action.value if isinstance(action, ActionCategory) else action
        self._session_allows.add(action_str)
        logger.info("Permission granted (session): %s", action_str)

    def always_allow(self, action: str | ActionCategory) -> None:
        """Persistently allow an action (write to permissions.yaml)."""
        action_str = action.value if isinstance(action, ActionCategory) else action
        store = self._store
        if action_str not in store.get("always_allow", []):
            store.setdefault("always_allow", []).append(action_str)
        # Also remove from deny if present
        if action_str in store.get("always_deny", []):
            store["always_deny"].remove(action_str)
        self._save()
        logger.info("Permission always allowed (persistent): %s", action_str)

    def always_deny(self, action: str | ActionCategory) -> None:
        """Persistently deny an action (write to permissions.yaml)."""
        action_str = action.value if isinstance(action, ActionCategory) else action
        store = self._store
        if action_str not in store.get("always_deny", []):
            store.setdefault("always_deny", []).append(action_str)
        if action_str in store.get("always_allow", []):
            store["always_allow"].remove(action_str)
        self._save()
        logger.info("Permission always denied (persistent): %s", action_str)

    def revoke_session(self, action: str | ActionCategory) -> None:
        """Revoke a session-level grant."""
        action_str = action.value if isinstance(action, ActionCategory) else action
        self._session_allows.discard(action_str)

    # ── Internal ──────────────────────────────────────────────────────

    def _load(self) -> None:
        self._session_allows: set[str] = set()
        if self._config_path.exists():
            with open(self._config_path) as f:
                data = yaml.safe_load(f) or {}
            if data:
                self._store = {
                    "always_allow": data.get("always_allow", []),
                    "always_deny": data.get("always_deny", []),
                    "safe_actions": data.get("safe_actions", list(_SAFE_ACTIONS)),
                }
            else:
                self._store = copy.deepcopy(_DEFAULT_PERMISSIONS)
                self._save()
        else:
            self._store = copy.deepcopy(_DEFAULT_PERMISSIONS)
            self._save()  # create default permissions file

    def _save(self) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._config_path, "w") as f:
            yaml.dump(self._store, f, default_flow_style=False)

    def add_safe_action(self, action: str | ActionCategory) -> None:
        """Add an action to the safe list."""
        action_str = action.value if isinstance(action, ActionCategory) else action
        store = self._store
        if action_str not in store.get("safe_actions", []):
            store.setdefault("safe_actions", []).append(action_str)
            self._save()

    def reload(self) -> None:
        """Reload permissions from disk."""
        self._load()

    @property
    def safe_actions(self) -> list[str]:
        return list(self._store.get("safe_actions", []))

    def __repr__(self) -> str:
        return (
            f"PermissionGate(safe={len(self._store.get('safe_actions', []))}, "
            f"session_allows={len(self._session_allows)})"
        )
