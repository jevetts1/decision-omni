"""A global hotkey: a key, or key combination, that works whichever app is in front (milestone 5).

pynput listens to every key press through a macOS event tap, on its own thread. Each press of the
hotkey puts its time into a queue; the main loop takes presses off the queue, as it does the
microphone's blocks.

The hotkey is written in pynput's format. One named key, such as `<shift_r>` (right Shift, the
default) or `<f6>`, fires when it is tapped on its own: pressed and released with no other key in
between, so holding right Shift to type a capital letter doesn't count. A combination joins keys
with `+`, such as `<ctrl>+<cmd>+m`, and fires when its last key goes down. Modifiers are `<ctrl>`,
`<cmd>`, `<alt>` (Option) and `<shift>`, with `_r` for the right-hand one. Avoid Option with a
letter: macOS turns Option+M into "µ", so `<alt>+m` never matches.

The hotkey isn't swallowed, so the app in front sees it too. A Shift tap on its own types nothing;
a combination should be one that app doesn't use.

Reading keys from other apps needs the terminal to have Accessibility permission (System Settings,
Privacy & Security, Accessibility); without it no presses arrive and nothing says why. If presses
still don't arrive, allow the terminal under Input Monitoring on the same page too.
"""

import queue
import time

import HIServices  # pyobjc's macOS accessibility API, installed with pynput
from pynput import keyboard

DEFAULT_HOTKEY = "<shift_r>"


class Tap:
    """Whether one key was tapped on its own: pressed and released with no other key in between."""

    def __init__(self, key: keyboard.Key):
        self.key = key
        self.alone = False

    def press(self, key, *_) -> None:
        """Any key going down: only this key, pressed on its own, can start a tap."""
        self.alone = key == self.key

    def release(self, key, *_) -> bool:
        """Any key coming up: True when it ends a tap of this key on its own."""
        tapped = key == self.key and self.alone
        self.alone = False
        return tapped


def tap_key(hotkey: str) -> keyboard.Key:
    """The key in a one-key hotkey such as "<shift_r>"; ValueError if it isn't a named key."""
    name = hotkey.removeprefix("<").removesuffix(">")
    if hotkey != f"<{name}>" or name not in keyboard.Key.__members__:
        raise ValueError(f"{hotkey!r} isn't a named key such as <shift_r>")
    return keyboard.Key[name]


def listen_for(hotkey: str, presses: queue.Queue) -> keyboard.Listener:
    """Start listening; each press of `hotkey` puts its time (time.monotonic) into `presses`.
    A hotkey that can't be parsed raises ValueError here, before anything runs."""

    def pressed(*_) -> None:
        presses.put(time.monotonic())

    if "+" in hotkey:
        listener = keyboard.GlobalHotKeys({hotkey: pressed})
    else:
        tap = Tap(tap_key(hotkey))

        def on_release(key, *_) -> None:
            if tap.release(key):
                pressed()

        listener = keyboard.Listener(on_press=tap.press, on_release=on_release)
    listener.start()
    return listener


def can_read_keys() -> bool:
    """Whether macOS lets this process read keys from other apps (Accessibility permission).
    pynput's own `IS_TRUSTED` is only set on a listener once it runs, so this asks macOS."""
    return bool(HIServices.AXIsProcessTrusted())
