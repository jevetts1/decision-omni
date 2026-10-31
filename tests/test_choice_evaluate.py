import math

import numpy as np
import pytest

from decision_omni.experiments.choice.evaluate import answer

WEIGHT = np.zeros((26, 3), dtype=np.float32)
WEIGHT[0, 0] = 1.0  # A reads feature 0
WEIGHT[2, 1] = 1.0  # C reads feature 1
HEAD = {"weight": WEIGHT, "bias": np.zeros(26), "temperature": 1.0}
HIDDEN = np.array([[0.0, 2.0, 0.0]], dtype=np.float32)
ROW = {
    "audio": "a.flac",
    "answer": "play_music",
    "unseen_speaker": False,
    "question": {"criteria": {"play_music": None, "none_of_these": None}},
}


def test_probabilities_follow_the_question_letters_in_option_order():
    (result,) = answer(HEAD, HIDDEN, [{**ROW, "letters": ["C", "A"]}])
    assert result["probabilities"]["play_music"] == pytest.approx(math.exp(2) / (math.exp(2) + 1))
    assert result["correct"] and not result["letters_in_order"]


def test_letters_in_order_read_a_then_b():
    (result,) = answer(HEAD, HIDDEN, [{**ROW, "letters": ["A", "B"]}])
    assert result["probabilities"]["play_music"] == pytest.approx(0.5)
    assert result["letters_in_order"]


def test_bias_and_temperature_apply_before_the_softmax():
    head = {**HEAD, "bias": np.eye(26)[0] * 2.0, "temperature": 2.0}  # A gets +2, then halved
    (result,) = answer(head, HIDDEN, [{**ROW, "letters": ["C", "A"]}])
    assert result["probabilities"]["play_music"] == pytest.approx(0.5)


def test_lora_head_reads_the_trained_head_and_its_vectors_folder(tmp_path):
    import torch

    from decision_omni.experiments.choice.cache import LORA_VECTORS_DIR
    from decision_omni.experiments.choice.evaluate import lora_head

    trainable = {"heads.choice.weight": torch.ones(26, 3), "heads.choice.bias": torch.zeros(26)}
    torch.save({"trainable": trainable, "temperature": 1.2, "seen": 5000}, tmp_path / "best.pt")
    head = lora_head(tmp_path / "best.pt")
    assert head["weight"].shape == (26, 3) and head["temperature"] == 1.2
    assert head["vectors"] == LORA_VECTORS_DIR
    other = lora_head(tmp_path / "best.pt", tmp_path / "vectors", "LoRA renamed + head")
    assert other["name"] == "LoRA renamed + head" and other["vectors"] == tmp_path / "vectors"


def test_renamed_options_are_scored_by_their_intents():
    row = {
        **ROW,
        "letters": ["C", "A"],
        "question": {"criteria": {"start song": "Play a song", "nothing listed": None}},
        "intents": ["play_music", "none_of_these"],
    }
    (result,) = answer(HEAD, HIDDEN, [row])
    assert set(result["probabilities"]) == {"play_music", "none_of_these"}
    assert result["correct"]
