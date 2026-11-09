import json
import queue
from datetime import datetime

import numpy as np
import pytest
import soundfile as sf
from pynput import keyboard

from decision_omni.harness.audio import BLOCK, SAMPLE_RATE, join_blocks, level_db
from decision_omni.harness.hotkey import DEFAULT_HOTKEY, Tap, tap_key
from decision_omni.harness import turns
from decision_omni.harness.turns import Turn, save_turn


def block(value: float) -> np.ndarray:
    return np.full(BLOCK, value, dtype=np.float32)


def test_join_blocks_takes_everything_in_order():
    blocks = queue.Queue()
    for value in range(3):
        blocks.put(block(value))
    audio = join_blocks(blocks)
    assert audio.shape == (3 * BLOCK,)
    assert audio[0] == 0 and audio[BLOCK] == 1 and audio[-1] == 2
    assert blocks.empty()


def test_join_blocks_of_an_empty_queue_is_empty():
    assert join_blocks(queue.Queue()).shape == (0,)


def test_level_db():
    assert level_db(block(1.0)) == pytest.approx(0.0)
    assert level_db(block(0.1)) == pytest.approx(-20.0, abs=1e-4)
    assert level_db(block(0.0)) == pytest.approx(-200.0)


def test_default_hotkey_is_right_shift():
    assert tap_key(DEFAULT_HOTKEY) == keyboard.Key.shift_r


def test_tap_key_rejects_what_isnt_a_named_key():
    for hotkey in ["m", "<no_such_key>", "shift_r", "<shift_r"]:
        with pytest.raises(ValueError):
            tap_key(hotkey)


def test_tap_on_its_own_counts():
    tap = Tap(keyboard.Key.shift_r)
    tap.press(keyboard.Key.shift_r)
    assert tap.release(keyboard.Key.shift_r)


def test_tap_held_for_a_capital_letter_doesnt_count():
    tap = Tap(keyboard.Key.shift_r)
    a = keyboard.KeyCode.from_char("A")
    tap.press(keyboard.Key.shift_r)
    tap.press(a)
    assert not tap.release(a)
    assert not tap.release(keyboard.Key.shift_r)


def test_other_shift_and_other_keys_dont_count():
    tap = Tap(keyboard.Key.shift_r)
    tap.press(keyboard.Key.shift)
    assert not tap.release(keyboard.Key.shift)
    tap.press(keyboard.Key.space)
    assert not tap.release(keyboard.Key.space)


def test_save_turn_writes_audio_and_json_with_one_name(tmp_path):
    started = datetime(2026, 11, 9, 11, 5, 30)
    snapshot = {"focused_app": "Safari", "apps": [], "safari_windows": []}
    turn = Turn(started, 1.234567, np.concatenate([block(0.5), block(-0.5)]), snapshot)
    path = save_turn(turn, tmp_path)
    assert path == tmp_path / "20261109-110530.json"
    record = json.loads(path.read_text())
    assert record == {
        "started": "2026-11-09T11:05:30",
        "seconds_between_presses": 1.235,
        "audio": "20261109-110530.wav",
        "snapshot": snapshot,
    }
    audio, rate = sf.read(tmp_path / record["audio"], dtype="float32")
    assert rate == SAMPLE_RATE
    assert audio.shape == (2 * BLOCK,)


def test_a_failed_snapshot_is_none(monkeypatch):
    def fail():
        raise RuntimeError("osascript: not allowed")

    monkeypatch.setattr(turns, "snapshot_desktop", fail)
    assert turns.take_snapshot() is None
