"""OS Control package — X11 window management, input control, screen reading, permissions, and pipeline integration."""

from os_control.permissions import PermissionGate, PermissionResult, ActionCategory
from os_control.window_manager import WindowManager, WindowInfo
from os_control.input_control import InputController
from os_control.screen_reader import ScreenReader
from os_control.context_provider import ScreenContextProvider
from os_control.action_parser import OSActionParser, clean_os_commands

__all__ = [
    "PermissionGate", "PermissionResult", "ActionCategory",
    "WindowManager", "WindowInfo",
    "InputController",
    "ScreenReader",
    "ScreenContextProvider",
    "OSActionParser",
    "clean_os_commands",
]
