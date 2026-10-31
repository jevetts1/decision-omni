import torch
import torch.nn.functional as F

from decision_omni.experiments.choice.train_head import (
    cross_entropy,
    head_logits,
    raw_head,
    targets,
)

ROW = {
    "question": {"criteria": {"play_music": None, "weather_query": None, "none_of_these": None}},
    "answer": "weather_query",
    "letters": ["Q", "C", "X"],
}


def test_targets_mark_the_question_letters_and_the_answer_code():
    mask, answer = targets([ROW])
    assert mask[0].nonzero().flatten().tolist() == [2, 16, 23]  # C, Q, X
    assert answer.tolist() == [2]  # weather_query is labelled C


def test_cross_entropy_counts_only_the_question_letters():
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 26)
    mask, answer = targets([ROW])
    own = logits[0, :, [16, 2, 23]]  # Q, C, X: the options in order
    expected = F.cross_entropy(own, torch.tensor([1]))
    assert torch.allclose(cross_entropy(logits, mask, answer), expected[None])


def test_raw_head_gives_the_same_logits_as_the_standardised_one():
    torch.manual_seed(0)
    h = torch.randn(5, 4) * 3 + 10
    mean, std = h.mean(0), h.std(0)
    w_z, b = torch.randn(26, 4), torch.randn(26)
    weight, bias = raw_head(w_z, b, mean, std)
    standardised = head_logits((h - mean) / std, w_z[None], b[None])[0]
    assert torch.allclose(h @ weight.T + bias, standardised, atol=1e-5)


def test_zero_shot_start_has_no_bias_in_raw_units():
    torch.manual_seed(0)
    weight, mean, std = torch.randn(26, 4), torch.randn(4), torch.rand(4) + 0.5
    back, bias = raw_head(weight * std, weight @ mean, mean, std)
    assert torch.allclose(back, weight) and torch.allclose(bias, torch.zeros(26), atol=1e-6)
