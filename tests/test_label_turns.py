import json

from decision_omni.harness.label_turns import pick, save_label, unlabelled


def write_turn(folder, stem, **extra):
    path = folder / f"{stem}.json"
    path.write_text(json.dumps({"audio": f"{stem}.wav", "snapshot": None, **extra}))
    return path


def test_pick_takes_a_one_based_number_in_range():
    assert pick("1", ["a", "b"]) == "a"
    assert pick("2", ["a", "b"]) == "b"
    for answer in ["0", "3", "", "b", "-1"]:
        assert pick(answer, ["a", "b"]) is None


def test_unlabelled_skips_labelled_turns_and_sorts_by_time(tmp_path):
    write_turn(tmp_path, "20261109-120000")
    write_turn(tmp_path, "20261109-110000")
    write_turn(tmp_path, "20261109-100000", label={"action": "none"})
    assert [p.stem for p in unlabelled(tmp_path)] == ["20261109-110000", "20261109-120000"]


def test_save_label_keeps_the_rest_of_the_turn(tmp_path):
    path = write_turn(tmp_path, "20261109-120000")
    save_label(path, "app_open", "Spotify")
    record = json.loads(path.read_text())
    assert record["audio"] == "20261109-120000.wav"
    assert record["label"]["action"] == "app_open"
    assert record["label"]["target"] == "Spotify"
    assert unlabelled(tmp_path) == []
