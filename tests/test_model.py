import math

import pytest
import torch
from torch import nn

from decision_omni.model.confidence import choice_confidence, score_confidence
from decision_omni.model.heads import AnswerCodeHead
from decision_omni.model.prompts import question_text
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


def test_head_masks_unused_codes():
    head = AnswerCodeHead(torch.randn(4, 8))
    logits = head(torch.randn(1, 8), n_options=2)
    assert torch.isfinite(logits[0, :2]).all()
    assert all(math.isinf(x) for x in logits[0, 2:].tolist())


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
