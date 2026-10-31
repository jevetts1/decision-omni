import json

import pytest

from decision_omni.data.slurp.split import build_split, check_no_leakage


def record(slurp_id, sentence, files):
    return {
        "slurp_id": slurp_id,
        "sentence": sentence,
        "scenario": "email",
        "action": "sendemail",
        "intent": "sendemail",  # broken the way 229 SLURP records are
        "recordings": [{"file": file} for file in files],
    }


@pytest.fixture
def slurp_root(tmp_path):
    """Twenty speakers in two groups of ten, each with one test and one train recording, plus a
    train sentence and a synthetic sentence that repeat test sentences."""
    speakers = [f"FE-{i}" for i in range(10)] + [f"MO-{i}" for i in range(10)]
    splits = {
        "test": [record(i, f"test {i}", [f"t{i}.flac"]) for i in range(20)],
        "devel": [],
        "train": [record(100 + i, f"train {i}", [f"r{i}.flac"]) for i in range(20)]
        + [record(200, "test 0", ["leak.flac"])],
        "train_synthetic": [record(0, "test 0", ["s0.flac"]), record(300, "new", ["s1.flac"])],
    }
    metadata = {i: {"recordings": {f"t{i}.flac": {"usrid": speakers[i]}}} for i in range(20)}
    metadata |= {100 + i: {"recordings": {f"r{i}.flac": {"usrid": speakers[i]}}} for i in range(20)}
    metadata[200] = {"recordings": {"leak.flac": {"usrid": speakers[0]}}}
    (tmp_path / "text").mkdir()
    for name, records in splits.items():
        lines = "".join(json.dumps(r) + "\n" for r in records)
        (tmp_path / "text" / f"{name}.jsonl").write_text(lines)
    (tmp_path / "text" / "metadata.json").write_text(json.dumps(metadata))
    return tmp_path


def test_repeated_test_sentences_leave_train(slurp_root):
    train = build_split(slurp_root)["train"]
    assert not any(row["sentence"].startswith("test") for row in train)
    assert [row["audio"] for row in train if row["speaker"] is None] == ["slurp_synth/s1.flac"]


def test_held_out_speakers_are_only_in_test(slurp_root):
    split = build_split(slurp_root)
    unseen = {row["speaker"] for row in split["test"] if row["unseen_speaker"]}
    assert not unseen & {row["speaker"] for row in split["train"]}


def test_held_out_speakers_are_stratified(slurp_root):
    split = build_split(slurp_root)
    unseen = {row["speaker"] for row in split["test"] if row["unseen_speaker"]}
    assert sorted(speaker.split("-")[0] for speaker in unseen) == ["FE", "MO"]


def test_intent_is_rebuilt(slurp_root):
    assert {row["intent"] for row in build_split(slurp_root)["test"]} == {"email_sendemail"}


def test_leak_is_refused(slurp_root):
    split = build_split(slurp_root)
    split["train"].append(split["test"][0])
    with pytest.raises(ValueError):
        check_no_leakage(split, set())
