"""OS Control package — X11 window management, input control, screen reading, permissions."""

from os_control.permissions import PermissionGate, PermissionResult, ActionCategory
from os_control.window_manager import WindowManager, WindowInfo
from os_control.input_control import InputController
from os_control.screen_reader import ScreenReader

__all__ = [
    "PermissionGate", "PermissionResult", "ActionCategory",
    "WindowManager", "WindowInfo",
    "InputController",
    "ScreenReader",
]
