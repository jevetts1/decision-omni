from decision_omni.experiments.choice.baseline import rotated
from decision_omni.experiments.quality.baseline import expected_mos, nearest_level


def test_rotated_moves_intents_and_keeps_none_last():
    question = {"criteria": {"a": None, "b": None, "c": None, "none_of_these": None}}
    assert list(rotated(question)["criteria"]) == ["b", "c", "a", "none_of_these"]


def test_expected_mos_is_score_plus_one():
    assert expected_mos([1, 0, 0, 0, 0]) == 1
    assert expected_mos([0, 0, 0, 0, 1]) == 5
    assert expected_mos([0.5, 0, 0, 0, 0.5]) == 3


def test_nearest_level_rounds_halves_up():
    assert [nearest_level(m) for m in (1.0, 1.49, 1.5, 2.5, 4.75, 5.0)] == [0, 0, 1, 2, 4, 4]
