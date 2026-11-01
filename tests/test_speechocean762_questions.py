import json

import pytest

from decision_omni.data.speechocean762.questions import (
    KINDS,
    devel_speakers,
    load_recordings,
    main,
    project,
    question_row,
    read_table,
    split_recordings,
)
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import parse_question

EXPERTS = {
    "0001": {
        "accuracy": [7.0, 9.0, 8.0, 8.0, 9.0],
        "fluency": [10.0] * 5,
        "prosodic": [10.0, 9.0, 7.0, 8.0, 9.0],
        "completeness": [1.0] * 5,
    }
}
OFFICIAL = {"0001": {"accuracy": 8, "fluency": 10, "prosodic": 9, "completeness": 10.0}}
RECORDING = {
    "utt": "0001",
    "audio": "WAVE/SPEAKER0001/0001.WAV",
    "speaker": "0001",
    "age": 7,
    "text": "WE CALL IT BEAR",
}


def write_split(root, split: str, speakers: dict[str, int], per_speaker: int = 2) -> None:
    """A Kaldi folder with `per_speaker` recordings for each speaker (id: age)."""
    folder = root / split
    folder.mkdir(parents=True)
    utts = [(f"{spk}{n:04d}", spk) for spk in speakers for n in range(per_speaker)]
    (folder / "wav.scp").write_text("".join(f"{u}\tWAVE/SPEAKER{s}/{u}.WAV\n" for u, s in utts))
    (folder / "utt2spk").write_text("".join(f"{u} {s}\n" for u, s in utts))
    (folder / "text").write_text("".join(f"{u}\tTHREE TWO ONE\n" for u, _ in utts))
    (folder / "spk2age").write_text("".join(f"{s}\t{age}\n" for s, age in speakers.items()))


def test_read_table_splits_at_the_first_space_or_tab(tmp_path):
    path = tmp_path / "text"
    path.write_text("000010011\tWE CALL IT BEAR\n000010035 ZERO THREE\n\n")
    assert read_table(path) == {"000010011": "WE CALL IT BEAR", "000010035": "ZERO THREE"}


def test_load_recordings_joins_speaker_age_and_text(tmp_path):
    write_split(tmp_path, "train", {"0001": 7}, per_speaker=1)
    assert load_recordings("train", tmp_path) == [
        {
            "utt": "00010000",
            "audio": "WAVE/SPEAKER0001/00010000.WAV",
            "speaker": "0001",
            "age": 7,
            "text": "THREE TWO ONE",
        }
    ]


def test_label_is_the_experts_mean_projected_onto_0_to_9(tmp_path):
    row = question_row(RECORDING, "fluency", "train", EXPERTS, OFFICIAL, tmp_path)
    assert row["raters"] == EXPERTS["0001"]["fluency"]
    raw = sum(EXPERTS["0001"]["fluency"]) / 5
    assert row["raw"] == pytest.approx(raw)
    assert row["score"] == pytest.approx(raw * 0.9)
    assert row["median"] == OFFICIAL["0001"]["fluency"]
    assert "state" not in row
    assert row["scale"] == [0.0, 10.0]
    accuracy = question_row(RECORDING, "accuracy", "train", EXPERTS, OFFICIAL, tmp_path)
    assert accuracy["state"] == "The speaker was asked to read aloud: WE CALL IT BEAR"
    assert row["text"] == "WE CALL IT BEAR" and row["age"] == 7 and row["speaker"] == "0001"
    assert project(10.0, (0.0, 10.0)) == 9.0 and project(0.0, (0.0, 10.0)) == 0.0


def test_rows_render_as_score_questions_with_worded_ends(tmp_path):
    for kind, rating in KINDS.items():
        row = question_row(RECORDING, kind, "test", EXPERTS, OFFICIAL, tmp_path)
        assert row["question"]["instructions"] in rating.wordings
        text = question_text(parse_question(row["question"]))
        assert f"0. {rating.worst}\n" in text
        assert f"9. {rating.best}\n" in text
        assert row["question"]["criteria"][1:9] == [""] * 8


def test_devel_takes_a_tenth_of_children_and_of_adults_and_is_repeatable():
    recordings = [{"speaker": f"c{n}", "age": 8} for n in range(30)]
    recordings += [{"speaker": f"a{n}", "age": 25} for n in range(70)]
    devel = devel_speakers(recordings)
    assert devel == devel_speakers(recordings)
    assert sum(s.startswith("c") for s in devel) == 3
    assert sum(s.startswith("a") for s in devel) == 7


def test_no_speaker_is_in_both_train_and_devel(tmp_path):
    write_split(tmp_path, "train", {f"{n:04d}": 8 if n < 20 else 30 for n in range(40)})
    write_split(tmp_path, "test", {"9000": 9})
    splits = split_recordings(tmp_path)
    train = {r["speaker"] for r in splits["train"]}
    devel = {r["speaker"] for r in splits["devel"]}
    assert not train & devel
    assert len(devel) == 4
    assert {r["speaker"] for r in splits["test"]} == {"9000"}


def test_main_writes_two_questions_per_recording(tmp_path):
    write_split(tmp_path, "train", {f"{n:04d}": 8 if n < 10 else 30 for n in range(20)})
    write_split(tmp_path, "test", {"9000": 9})
    utts = [
        line.split()[0]
        for split in ("train", "test")
        for line in (tmp_path / split / "utt2spk").read_text().splitlines()
    ]
    (tmp_path / "resource").mkdir()
    (tmp_path / "resource" / "scores-detail.json").write_text(
        json.dumps({u: EXPERTS["0001"] for u in utts})
    )
    (tmp_path / "resource" / "scores.json").write_text(
        json.dumps({u: OFFICIAL["0001"] for u in utts})
    )
    main(tmp_path, tmp_path / "out")
    for split, recordings in (("train", 36), ("devel", 4), ("test", 2)):
        rows = [
            json.loads(line)
            for line in (tmp_path / "out" / f"{split}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == recordings * 2
        assert {row["kind"] for row in rows} == {"accuracy", "fluency"}
        assert {row["set"] for row in rows} == {split}
