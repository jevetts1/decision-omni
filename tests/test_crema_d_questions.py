import json
from collections import Counter
from pathlib import Path

import pytest

from decision_omni.data.crema_d.questions import (
    INSTRUCTIONS,
    MISMATCHED,
    OUT_DIR,
    actor_splits,
    criteria,
    intensity,
    intensity_question,
    parse_name,
    project,
    question_row,
    questions,
)
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import Score, parse_question

ROW_KEYS = {
    "source",
    "kind",
    "id",
    "set",
    "audio",
    "audio_dir",
    "question",
    "score",
    "raw",
    "scale",
    "raters",
    "weight",
    "actor",
    "emotion",
    "intended_level",
    "sentence",
}
HEADER = (
    '"","A","D","F","H","N","S","fileName","numResponses","meanAngerResp","meanDisgustResp",'
    '"meanFearResp","meanHappyResp","meanNeutralResp","meanSadResp"\n'
)


def votes(**counts_and_means) -> dict:
    """A voice-only votes row: counts per letter, means per emotion, -1 where nobody chose it."""
    row = {letter: "0" for letter in "ADFHNS"}
    names = {"A": "Anger", "D": "Disgust", "F": "Fear", "H": "Happy", "N": "Neutral", "S": "Sad"}
    row |= {f"mean{name}Resp": "-1" for name in names.values()}
    for letter, (count, mean) in counts_and_means.items():
        row[letter] = str(count)
        row[f"mean{names[letter]}Resp"] = str(mean)
    row["numResponses"] = str(sum(int(row[letter]) for letter in "ADFHNS"))
    return row


def test_project_puts_the_scale_ends_on_0_and_9_and_keeps_fractions():
    assert project(0, (0, 100)) == 0
    assert project(100, (0, 100)) == 9
    assert project(50, (0, 100)) == pytest.approx(4.5)
    assert project(3.2, (1, 5)) == pytest.approx(4.95)


def test_only_the_end_levels_are_described():
    levels = criteria()
    assert len(levels) == 10
    assert levels[0] and levels[9]
    assert levels[1:9] == [""] * 8


def test_question_parses_as_a_ten_level_score_and_renders_both_ends():
    question = parse_question(intensity_question("1001_IEO_HAP_LO/intensity"))
    assert isinstance(question, Score) and len(question.criteria) == 10
    text = question_text(question)
    assert "from 0 (Not intense at all" in text and "to 9 (Extremely intense" in text
    assert "Levels:" not in text


def test_wording_is_fixed_by_the_clip_and_every_wording_is_used():
    ids = [f"clip{n}/intensity" for n in range(300)]
    first = [intensity_question(i)["instructions"] for i in ids]
    assert first == [intensity_question(i)["instructions"] for i in ids]
    assert set(first) == set(INSTRUCTIONS)


def test_no_emotion_responses_count_as_zero_intensity():
    assert intensity(votes(A=(2, 80), N=(2, 90))) == pytest.approx(40)
    assert intensity(votes(A=(1, 60), S=(1, 20))) == pytest.approx(40)
    assert intensity(votes(N=(9, 95))) == 0


def test_parse_name_reads_the_intended_emotion_and_level():
    assert parse_name("1001_IEO_HAP_LO") == {
        "actor": 1001,
        "emotion": "happy",
        "intended_level": "low",
        "sentence": "It's eleven o'clock.",
    }
    assert parse_name("1091_WSI_NEU_XX")["intended_level"] == "unspecified"


def test_actor_splits_are_seeded_80_10_10_and_each_actor_in_one():
    actors = list(range(1001, 1092))
    splits = actor_splits(actors)
    assert splits == actor_splits(list(reversed(actors)))
    assert set(splits) == set(actors)
    assert Counter(splits.values()) == {"train": 73, "devel": 9, "test": 9}


def test_question_row_has_the_shared_format():
    row = question_row("1040_ITH_SAD_XX", 50.0, "train")
    assert set(row) == ROW_KEYS
    assert row["audio"] == "1040_ITH_SAD_X.wav"  # misnamed in the mirror
    assert row["score"] == pytest.approx(4.5) and row["raw"] == 50.0
    assert row["scale"] == [0.0, 100.0] and row["raters"] is None and row["weight"] == 1.0


def test_questions_read_voice_rows_only_and_drop_mismatched_clips(tmp_path):
    bad = min(MISMATCHED)
    lines = [
        '"100001",2,0,0,0,2,0,"1001_IEO_ANG_HI",4,80,-1,-1,-1,90,-1',
        '"200001",0,0,0,0,4,0,"1001_IEO_ANG_HI",4,-1,-1,-1,-1,10,-1',  # face only
        f'"100002",0,0,0,0,4,0,"{bad}",4,-1,-1,-1,-1,50,-1',
    ]
    (tmp_path / "tabulatedVotes.csv").write_text(HEADER + "\n".join(lines) + "\n")
    rows = [row for split in questions(tmp_path).values() for row in split]
    assert [row["id"] for row in rows] == ["1001_IEO_ANG_HI/intensity"]
    assert rows[0]["raw"] == pytest.approx(40)


def written(split: str) -> list[dict]:
    with open(OUT_DIR / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.mark.skipif(not OUT_DIR.exists(), reason="CREMA-D questions not built")
def test_written_files_keep_actors_apart_and_point_at_audio():
    splits = {name: written(name) for name in ("train", "devel", "test")}
    actors = [{row["actor"] for row in rows} for rows in splits.values()]
    assert sum(map(len, actors)) == len(set().union(*actors)) == 91
    for rows in splits.values():
        for row in rows[:: max(1, len(rows) // 50)]:
            assert set(row) == ROW_KEYS
            assert (Path(row["audio_dir"]) / row["audio"]).exists()
            assert 0 <= row["score"] <= 9
