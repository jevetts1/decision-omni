import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from decision_omni.data.smart_turn.questions import (
    WORDINGS,
    check_no_overlap,
    load_clips,
    missing_audio,
    questions,
    source_weights,
    split_of,
    wording,
)
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import Noul, parse_question

ROW_KEYS = {
    *("source", "kind", "id", "set", "audio", "audio_dir", "question", "answer"),
    *("finished", "polarity", "seconds", "cut", "weight"),
}


def clip(i, finished=True, **fields):
    return {
        "id": f"c{i}",
        "audio": f"c{i}.flac",
        "audio_dir": "data/smart_turn/cut_train",
        "set": "cut_train",
        "source": "liva_1",
        "finished": finished,
        "seconds": 2.0,
        **fields,
    }


def test_each_clip_is_asked_both_ways_with_opposite_answers():
    rows = questions([clip(0, finished=True), clip(1, finished=False)])
    by_id = {row["id"]: row for row in rows}
    assert len(rows) == 4
    assert by_id["cut_train/c0/finished"]["answer"] is True
    assert by_id["cut_train/c0/still_going"]["answer"] is False
    assert by_id["cut_train/c1/finished"]["answer"] is False
    assert by_id["cut_train/c1/still_going"]["answer"] is True
    assert sum(row["answer"] for row in rows) == 2


def test_rows_have_exactly_the_shared_fields():
    rows = questions([clip(0, cut="pause"), clip(1)], np.array([0.5, 2.0]))
    for row in rows:
        assert set(row) == ROW_KEYS
        assert row["source"] == "smart_turn" and row["kind"] == "turn"
        assert row["question"]["type"] == "noul" and set(row["question"]) == {
            "type",
            "instructions",
        }
        assert row["polarity"] in ("finished", "still going")
    assert [row["cut"] for row in rows] == ["pause", "pause", None, None]
    assert [row["weight"] for row in rows] == [0.5, 0.5, 2.0, 2.0]
    assert len({row["id"] for row in rows}) == len(rows)


def test_question_renders_as_a_plain_yes_no_prompt():
    row = questions([clip(0)])[0]
    question = parse_question(row["question"])
    assert question == Noul(row["question"]["instructions"])
    assert question_text(question) == f"Question: {question.instructions}\n\nAnswer Yes or No."


def test_wording_comes_from_its_polarity_and_is_fixed_per_clip():
    for polarity, wordings in WORDINGS.items():
        drawn = [wording(clip(i), polarity) for i in range(200)]
        assert set(drawn) == set(wordings)
        assert drawn == [wording(clip(i), polarity) for i in range(200)]


def test_split_keeps_a_recordings_whole_and_cut_clips_together():
    for i in range(300):
        whole = clip(f"{i}-full", recording=f"r{i}", cut="none")
        cut = clip(f"{i}-cut", finished=False, recording=f"r{i}", cut="pause")
        assert split_of(whole) == split_of(cut)
    devel = sum(split_of(clip(i)) == "devel" for i in range(5000)) / 5000
    assert devel == pytest.approx(0.1, abs=0.015)


def test_overlap_check_refuses_a_recording_seen_in_training():
    training = [clip("r1-full", recording="r1"), clip("r1-cut", recording="r1")]
    check_no_overlap(training, {"other": [clip("r2")]})
    with pytest.raises(ValueError):
        check_no_overlap(training, {"natural test clip": [clip(0, id="r1")]})


def test_source_weights_remove_length_and_average_one_per_source():
    rng = np.random.default_rng(0)
    clips = []
    for source, shift in [("liva_1", 2.0), ("human_5", -1.0)]:
        for _ in range(2000):
            finished = bool(rng.random() < 0.5)
            seconds = float(rng.normal(5 + shift * finished, 1.5))
            clips.append(clip(len(clips), finished, source=source, seconds=seconds))
    weights = source_weights(clips)
    for source in ("liva_1", "human_5"):
        mine = np.array([c["source"] == source for c in clips])
        y = [c["finished"] for c in clips if c["source"] == source]
        seconds = [c["seconds"] for c in clips if c["source"] == source]
        assert weights[mine].mean() == pytest.approx(1)
        assert abs(roc_auc_score(y, seconds) - 0.5) > 0.15
        assert roc_auc_score(y, seconds, sample_weight=weights[mine]) == pytest.approx(
            0.5, abs=0.05
        )


def test_load_clips_points_at_the_audio_and_missing_files_are_found(tmp_path):
    (tmp_path / "cut_test").mkdir()
    (tmp_path / "cut_test" / "a.flac").write_bytes(b"")
    manifest = [{"id": "a", "audio": "a.flac"}, {"id": "b", "audio": "b.flac"}]
    (tmp_path / "cut_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
    clips = load_clips(tmp_path, "cut_test")
    assert [c["set"] for c in clips] == ["cut_test", "cut_test"]
    assert clips[0]["audio_dir"] == str(tmp_path / "cut_test")
    rows = [{"audio_dir": c["audio_dir"], "audio": c["audio"]} for c in clips]
    assert missing_audio(rows) == [str(tmp_path / "cut_test" / "b.flac")]
