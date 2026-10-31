import numpy as np
import soundfile as sf

from decision_omni.data.own.prompts import COMMANDS, WAYS, items
from decision_omni.data.own.record import dbfs, first_open, meter, save_take


def test_every_command_is_said_every_way_in_a_fixed_shuffled_order():
    rows = items()
    assert len(rows) == len(COMMANDS) * len(WAYS)
    assert len({row["id"] for row in rows}) == len(rows)
    assert rows == items()
    assert [row["way"] for row in rows[:7]] != [way[0] for way in WAYS]


def test_texts_follow_the_way_they_are_said():
    rows = {row["way"]: row["text"] for row in items(commands=[("Open Spotify", "and play jazz")])}
    assert rows["statement"] == "Open Spotify."
    assert rows["question"] == "Can you open Spotify?"
    assert rows["hesitation"] == "Open Spotify, um ..."
    assert rows["pause inside"] == "Open Spotify ... and play jazz."


def test_levels_and_meter():
    assert dbfs(np.array([32767, -100], np.int16)) > -0.01
    assert round(dbfs(np.array([3277], np.int16))) == -20
    assert meter(0, width=10) == "#" * 10 and meter(-60, width=10) == "." * 10


def test_first_open_skips_recorded_and_skipped_items():
    prompts = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert first_open(prompts, {"a": {"seconds": 1}, "b": {"skipped": True}}) == 2
    assert first_open(prompts, {"a": {}, "b": {}, "c": {}}) == 2


def test_save_take_replaces_the_file_and_counts_takes(tmp_path):
    takes, item = {}, {"id": "x"}
    loud = (np.sin(np.arange(4800) / 5) * 8000).astype(np.int16)
    assert save_take(item, np.zeros(4800, np.int16), 48000, takes, tmp_path).startswith(
        "very quiet"
    )
    assert save_take(item, loud, 48000, takes, tmp_path) == ""
    audio, rate = sf.read(tmp_path / "x.flac", dtype="int16")
    assert rate == 48000 and np.array_equal(audio, loud)
    assert takes["x"]["takes"] == 2 and takes["x"]["seconds"] == 0.1
