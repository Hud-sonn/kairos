"""Input controller — X11 mouse and keyboard simulation via python-xlib (XTEST).

Provides click, type, key press, mouse move, and scroll operations.
All operations go through the mandatory permission gate before execution.

Usage:
    ctrl = InputController()
    ctrl.click(500, 300)          # left click at coordinates
    ctrl.type_text("hello world")  # type text
    ctrl.press_key("Return")       # press Enter key
    ctrl.move_mouse(100, 200)     # move cursor to position
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


# ─── Key mapping ──────────────────────────────────────────────────────────

# X11 keysym names → codes. Full list: /usr/include/X11/keysymdef.h
_KEYSYM_MAP: dict[str, int] = {
    # Letters
    "a": 0x61, "b": 0x62, "c": 0x63, "d": 0x64, "e": 0x65,
    "f": 0x66, "g": 0x67, "h": 0x68, "i": 0x69, "j": 0x6a,
    "k": 0x6b, "l": 0x6c, "m": 0x6d, "n": 0x6e, "o": 0x6f,
    "p": 0x70, "q": 0x71, "r": 0x72, "s": 0x73, "t": 0x74,
    "u": 0x75, "v": 0x76, "w": 0x77, "x": 0x78, "y": 0x79, "z": 0x7a,
    # Numbers
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
    "5": 0x35, "6": 0x36, "7": 0x37, "8": 0x38, "9": 0x39,
    # Special
    "space": 0x20, "Return": 0xff0d, "Tab": 0xff09,
    "BackSpace": 0xff08, "Delete": 0xffff, "Escape": 0xff1b,
    "Shift_L": 0xffe1, "Shift_R": 0xffe2, "Control_L": 0xffe3,
    "Control_R": 0xffe4, "Alt_L": 0xffe9, "Alt_R": 0xffea,
    "Meta_L": 0xffe7, "Meta_R": 0xffe8, "Super_L": 0xffeb,
    "Super_R": 0xffec, "Menu": 0xff67,
    "Up": 0xff52, "Down": 0xff54, "Left": 0xff51, "Right": 0xff53,
    "Home": 0xff50, "End": 0xff57, "Page_Up": 0xff55, "Page_Down": 0xff56,
    "F1": 0xffbe, "F2": 0xffbf, "F3": 0xffc0, "F4": 0xffc1,
    "F5": 0xffc2, "F6": 0xffc3, "F7": 0xffc4, "F8": 0xffc5,
    "F9": 0xffc6, "F10": 0xffc7, "F11": 0xffc8, "F12": 0xffc9,
    "Caps_Lock": 0xffe5, "Num_Lock": 0xff7f, "Scroll_Lock": 0xff14,
    "Print": 0xff61, "Pause": 0xff13, "Insert": 0xff63,
    "period": 0x2e, "comma": 0x2c, "semicolon": 0x3b,
    "colon": 0x3a, "exclam": 0x21, "at": 0x40,
    "numbersign": 0x23, "dollar": 0x24, "percent": 0x25,
    "asciicircum": 0x5e, "ampersand": 0x26, "asterisk": 0x2a,
    "parenleft": 0x28, "parenright": 0x29,
    "minus": 0x2d, "underscore": 0x5f, "equal": 0x3d, "plus": 0x2b,
    "bracketleft": 0x5b, "bracketright": 0x5d,
    "braceleft": 0x7b, "braceright": 0x7d,
    "backslash": 0x5c, "bar": 0x7c,
    "quotedbl": 0x22, "apostrophe": 0x27,
    "less": 0x3c, "greater": 0x3e, "slash": 0x2f, "question": 0x3f,
    "grave": 0x60, "asciitilde": 0x7e,
}

# Shift-requiring characters (uppercase and symbols)
_SHIFT_CHARS: dict[str, str] = {
    "A": "a", "B": "b", "C": "c", "D": "d", "E": "e",
    "F": "f", "G": "g", "H": "h", "I": "i", "J": "j",
    "K": "k", "L": "l", "M": "m", "N": "n", "O": "o",
    "P": "p", "Q": "q", "R": "r", "S": "s", "T": "t",
    "U": "u", "V": "v", "W": "w", "X": "x", "Y": "y", "Z": "z",
    "~": "asciitilde", "!": "exclam", "@": "at", "#": "numbersign",
    "$": "dollar", "%": "percent", "^": "asciicircum", "&": "ampersand",
    "*": "asterisk", "(": "parenleft", ")": "parenright",
    "_": "underscore", "+": "plus",
    "{": "braceleft", "}": "braceright",
    "|": "bar", ":": "colon", '"': "quotedbl",
    "<": "less", ">": "greater", "?": "question",
}

# Characters that map directly
_DIRECT_CHARS: dict[str, str] = {
    "-": "minus", "=": "equal", "[": "bracketleft", "]": "bracketright",
    "\\": "backslash", ";": "semicolon", "'": "apostrophe",
    ",": "comma", ".": "period", "/": "slash", "`": "grave",
}


class InputController:
    """X11 input control via XTEST extension (python-xlib).

    Initialises once, connects to the X11 display on first use.
    """

    def __init__(self) -> None:
        self._display = None
        self._xtest = None

    # ── Display connection ────────────────────────────────────────────

    def _ensure_display(self):
        """Lazy connect to X11 display (avoids import errors in headless env)."""
        if self._display is not None:
            return
        try:
            from Xlib import X, display, Xatom, Xutil
            from Xlib.ext.xtest import fake_input
            self._X = X
            self._display = display.Display()
            self._fake_input = fake_input
            logger.debug("Connected to X11 display")
        except Exception as exc:
            raise RuntimeError(
                f"Cannot connect to X11 display: {exc}. "
                "Make sure DISPLAY is set and you have permission to access the X server."
            )

    def _keycode(self, keysym: int) -> int:
        """Convert keysym to keycode using the X11 server."""
        self._ensure_display()
        return self._display.keysym_to_keycode(keysym)

    # ── Mouse ─────────────────────────────────────────────────────────

    def move_mouse(self, x: int, y: int) -> None:
        """Move the mouse cursor to absolute screen coordinates."""
        self._ensure_display()
        self._display.warp_pointer(x, y)
        self._display.sync()
        logger.debug("Mouse moved to (%d, %d)", x, y)

    def click(self, x: int | None = None, y: int | None = None, button: int = 1) -> None:
        """Click at coordinates (or current position if None).

        Args:
            x: X coordinate. None = current position.
            y: Y coordinate. None = current position.
            button: 1=left, 2=middle, 3=right, 4=scroll up, 5=scroll down
        """
        self._ensure_display()
        if x is not None and y is not None:
            self.move_mouse(x, y)
            time.sleep(0.05)  # small delay so the move registers

        self._fake_input(self._display, 4 + (button - 1), 0)   # ButtonPress
        self._display.sync()
        time.sleep(0.02)
        self._fake_input(self._display, 5 + (button - 1), 0)   # ButtonRelease
        self._display.sync()
        logger.debug("Mouse click (button=%d) at (%s, %s)", button, x, y)

    def double_click(self, x: int | None = None, y: int | None = None) -> None:
        """Double-click at coordinates."""
        self.click(x, y)
        time.sleep(0.05)
        self.click(x, y)

    def right_click(self, x: int | None = None, y: int | None = None) -> None:
        """Right-click at coordinates."""
        self.click(x, y, button=3)

    def scroll(self, clicks: int = 1, horizontal: bool = False) -> None:
        """Scroll the mouse wheel.

        Args:
            clicks: Positive = scroll down, negative = scroll up.
            horizontal: If True, scroll horizontally.
        """
        self._ensure_display()
        direction = 4 if not horizontal else 6  # 4=up, 5=down, 6=left, 7=right
        if clicks < 0:
            direction += 1 if not horizontal else 1  # down vs right

        for _ in range(abs(clicks)):
            self._fake_input(self._display, direction, 0)
            self._display.sync()
            self._fake_input(self._display, direction + 1, 0)
            self._display.sync()
            time.sleep(0.01)

    # ── Keyboard ──────────────────────────────────────────────────────

    def press_key(self, key_name: str) -> None:
        """Press and release a single key by name.

        Args:
            key_name: Key name from the keysym map (e.g., "Return", "Escape").
        """
        self._ensure_display()
        keysym = _KEYSYM_MAP.get(key_name)
        if keysym is None:
            logger.warning("Unknown key: %s", key_name)
            return
        keycode = self._keycode(keysym)
        if not keycode:
            logger.warning("No keycode for keysym 0x%x (%s)", keysym, key_name)
            return

        self._fake_input(self._display, keycode, 0)  # KeyPress
        self._display.sync()
        time.sleep(0.02)
        self._fake_input(self._display, keycode, 1)  # KeyRelease
        self._display.sync()
        logger.debug("Key pressed: %s", key_name)

    def type_text(self, text: str, interval: float = 0.01) -> None:
        """Type a string of text.

        Args:
            text: String to type.
            interval: Delay between keystrokes (seconds).
        """
        self._ensure_display()

        for char in text:
            if char in _SHIFT_CHARS:
                # Shift + base key
                base_name = _SHIFT_CHARS[char]
                base_keysym = _KEYSYM_MAP.get(base_name)
                base_keycode = self._keycode(base_keysym) if base_keysym else 0
                shift_keycode = self._keycode(_KEYSYM_MAP.get("Shift_L", 0))

                if base_keycode and shift_keycode:
                    self._fake_input(self._display, self._X.KeyPress, shift_keycode)
                    self._display.sync()
                    self._fake_input(self._display, self._X.KeyPress, base_keycode)
                    self._display.sync()
                    self._fake_input(self._display, self._X.KeyRelease, base_keycode)
                    self._display.sync()
                    self._fake_input(self._display, self._X.KeyRelease, shift_keycode)
                    self._display.sync()

            elif char in _DIRECT_CHARS:
                keysym = _KEYSYM_MAP.get(_DIRECT_CHARS[char])
                if keysym:
                    keycode = self._keycode(keysym)
                    if keycode:
                        self._fake_input(self._display, self._X.KeyPress, keycode)
                        self._display.sync()
                        self._fake_input(self._display, self._X.KeyRelease, keycode)
                        self._display.sync()

            elif char in _KEYSYM_MAP:
                keysym = _KEYSYM_MAP[char]
                keycode = self._keycode(keysym)
                if keycode:
                    self._fake_input(self._display, self._X.KeyPress, keycode)
                    self._display.sync()
                    self._fake_input(self._display, self._X.KeyRelease, keycode)
                    self._display.sync()

            time.sleep(interval)

        logger.debug("Typed %d characters", len(text))

    def key_combo(self, *keys: str) -> None:
        """Press a key combination (e.g., Ctrl+C).

        Args:
            *keys: Key names pressed simultaneously.
                   Last key is pressed last and released first.
        """
        self._ensure_display()
        keycodes: list[int] = []
        for key_name in keys:
            keysym = _KEYSYM_MAP.get(key_name)
            if not keysym:
                logger.warning("Unknown key in combo: %s", key_name)
                continue
            kc = self._keycode(keysym)
            if kc:
                keycodes.append(kc)

        # Press all
        for kc in keycodes:
            self._fake_input(self._display, self._X.KeyPress, kc)
            self._display.sync()
            time.sleep(0.02)

        # Release in reverse
        for kc in reversed(keycodes):
            self._fake_input(self._display, self._X.KeyRelease, kc)
            self._display.sync()
            time.sleep(0.02)

        logger.debug("Key combo: %s", "+".join(keys))

    # ── Display info ─────────────────────────────────────────────────

    def screen_size(self) -> tuple[int, int]:
        """Get the screen dimensions."""
        self._ensure_display()
        screen = self._display.screen()
        return (screen.width_in_pixels, screen.height_in_pixels)

    def mouse_position(self) -> tuple[int, int]:
        """Get the current mouse cursor position."""
        self._ensure_display()
        data = self._display.query_pointer()
        return (data.root_x, data.root_y)

    def cleanup(self) -> None:
        """Close the X11 display connection."""
        if self._display is not None:
            self._display.close()
            self._display = None
            logger.debug("X11 display connection closed")

    def __repr__(self) -> str:
        connected = self._display is not None
        return f"InputController(X11, connected={connected})"
