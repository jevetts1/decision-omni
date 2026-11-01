import math

import pytest
import torch
from torch import nn

from decision_omni.model.confidence import choice_confidence, score_confidence
from decision_omni.model.heads import AnswerCodeHead
from decision_omni.model.prompts import choice_letters, question_text
from decision_omni.model.schema import Choice, Noul, Score, parse_question


def test_choice_confidence_ends():
    assert choice_confidence([1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert choice_confidence([1 / 3] * 3) == pytest.approx(0.0)


def test_score_confidence_ends():
    assert score_confidence([0.0, 0.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert score_confidence([0.2] * 5) == pytest.approx(0.0)


def test_score_confidence_falls_with_distance():
    near = score_confidence([0.0, 0.2, 0.8, 0.0, 0.0])
    far = score_confidence([0.2, 0.0, 0.8, 0.0, 0.0])
    assert 0 < far < near < 1


def test_untrained_head_matches_lm_head():
    torch.manual_seed(0)
    lm_head = nn.Linear(8, 50, bias=False)
    head = AnswerCodeHead.from_lm_head(lm_head, [3, 7, 11])
    hidden = torch.randn(2, 8)
    assert torch.allclose(head(hidden), lm_head(hidden)[:, [3, 7, 11]])


def test_head_scores_bfloat16_hidden_states_in_float32():
    torch.manual_seed(0)
    lm_head = nn.Linear(8, 50, bias=False, dtype=torch.bfloat16)
    head = AnswerCodeHead.from_lm_head(lm_head, [3, 7])
    hidden = torch.randn(1, 8, dtype=torch.bfloat16)
    logits = head(hidden)
    assert logits.dtype == torch.float32
    assert torch.equal(logits, hidden.float() @ lm_head.weight[[3, 7]].float().T)


def test_head_applies_bias_then_temperature():
    torch.manual_seed(0)
    weight, bias, hidden = torch.randn(4, 8), torch.randn(4), torch.randn(2, 8)
    head = AnswerCodeHead(weight, bias, temperature=2.0)
    assert torch.allclose(head(hidden), (hidden @ weight.T + bias) / 2)


def test_saved_head_loads_with_its_bias_and_temperature(tmp_path):
    torch.manual_seed(0)
    saved = {
        "weight": torch.randn(4, 8),
        "bias": torch.randn(4),
        "temperature": 1.5,
        "lambda": 0.01,
    }
    torch.save(saved, tmp_path / "head.pt")
    head = AnswerCodeHead.load(tmp_path / "head.pt")
    hidden = torch.randn(1, 8)
    assert torch.allclose(head(hidden), (hidden @ saved["weight"].T + saved["bias"]) / 1.5)


def test_head_scores_only_the_question_codes_in_its_order():
    head = AnswerCodeHead(torch.randn(4, 8))
    hidden = torch.randn(1, 8)
    assert torch.equal(head(hidden, [2, 0]), head(hidden)[:, [2, 0]])


def test_selecting_codes_matches_masking_the_rest():
    head = AnswerCodeHead(torch.randn(4, 8))
    hidden = torch.randn(1, 8)
    masked = head(hidden).masked_fill(torch.tensor([False, True, False, True]), -math.inf)
    assert torch.allclose(head(hidden, [0, 2]).softmax(-1), masked.softmax(-1)[:, [0, 2]])


def test_parse_question_types():
    choice = parse_question(
        {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "Money", "other": None},
        }
    )
    assert choice == Choice("Which team?", {"billing": "Money", "other": None})
    assert parse_question({"type": "noul", "instructions": "Is it a refund?"}) == Noul(
        "Is it a refund?"
    )
    score = parse_question(
        {"type": "score", "instructions": "How bad?", "criteria": ["fine", "broken"]}
    )
    assert score == Score("How bad?", ["fine", "broken"])


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "choice", "instructions": "x", "criteria": {"only": None}},
        {"type": "score", "instructions": "x", "criteria": [str(i) for i in range(11)]},
        {"type": "noul"},
        {"type": "box", "instructions": "x"},
    ],
)
def test_parse_question_rejects(raw):
    with pytest.raises(ValueError):
        parse_question(raw)


def test_choice_prompt_lists_lettered_options():
    text = question_text(Choice("Which team?", {"billing": "Money", "other": None}))
    assert "A. billing: Money\nB. other\n" in text


def test_score_prompt_with_only_the_ends_described_names_the_scale_in_one_line():
    text = question_text(Score("How noisy?", ["noisy"] + [""] * 8 + ["clean"]))
    assert text == "Question: How noisy?\n\nAnswer with a number from 0 (noisy) to 9 (clean)."
    listed = question_text(Score("How bad?", ["fine", "slightly", "broken"]))
    assert "Levels:\n0. fine\n1. slightly\n2. broken" in listed


def test_choice_prompt_takes_given_letters():
    text = question_text(Choice("Which team?", {"billing": "Money", "other": None}), ["Q", "C"])
    assert "Q. billing: Money\nC. other\n" in text


@pytest.mark.parametrize("letters", [["A"], ["A", "A"], ["A", "1"]])
def test_choice_letters_rejects(letters):
    with pytest.raises(ValueError):
        choice_letters(2, letters)
