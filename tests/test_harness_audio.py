import numpy as np
import pytest

from decision_omni.harness.audio import BLOCK, SAMPLE_RATE, RollingBuffer, level_db


def block(value: float) -> np.ndarray:
    return np.full(BLOCK, value, dtype=np.float32)


def test_buffer_keeps_only_the_newest_blocks():
    buffer = RollingBuffer(seconds=3 * BLOCK / SAMPLE_RATE)
    for value in range(5):
        buffer.append(block(value))
    assert [b[0] for b in buffer.blocks] == [2, 3, 4]


def test_last_returns_the_newest_audio_in_order():
    buffer = RollingBuffer(seconds=1.0)
    for value in range(4):
        buffer.append(block(value))
    audio = buffer.last(2 * BLOCK / SAMPLE_RATE)
    assert audio.shape == (2 * BLOCK,)
    assert audio[0] == 2 and audio[-1] == 3


def test_last_rounds_up_to_whole_blocks_and_stops_at_what_is_held():
    buffer = RollingBuffer(seconds=1.0)
    assert buffer.last(1.0).shape == (0,)
    buffer.append(block(1))
    buffer.append(block(2))
    assert buffer.last(0.001).shape == (BLOCK,)
    assert buffer.last(10.0).shape == (2 * BLOCK,)


def test_level_db():
    assert level_db(block(1.0)) == pytest.approx(0.0)
    assert level_db(block(0.1)) == pytest.approx(-20.0, abs=1e-4)
    assert level_db(block(0.0)) == pytest.approx(-200.0)
