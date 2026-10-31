import pytest
import torch
from torch import nn

from decision_omni.experiments.choice.train_lora import (
    WARM_UP,
    learning_rate_factor,
    load_trainable,
    trainable_state,
)


def test_learning_rate_warms_up_then_decays_to_zero():
    total = 1000
    assert learning_rate_factor(0, total) == pytest.approx(1 / WARM_UP)
    assert learning_rate_factor(WARM_UP - 1, total) == pytest.approx(1.0)
    assert learning_rate_factor(WARM_UP, total) == pytest.approx(1.0)
    middle = WARM_UP + (total - WARM_UP) // 2
    assert learning_rate_factor(middle, total) == pytest.approx(0.5, abs=0.01)
    assert learning_rate_factor(total, total) == pytest.approx(0.0, abs=1e-9)


def model() -> nn.Module:
    m = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    m[0].requires_grad_(False)
    return m


def test_trainable_state_saves_only_what_trains_and_loads_back():
    torch.manual_seed(0)
    source, target = model(), model()
    state = trainable_state(source)
    assert set(state) == {"1.weight", "1.bias"}
    load_trainable(target, state)
    assert torch.equal(target[1].weight, source[1].weight)
    assert not torch.equal(target[0].weight, source[0].weight)


def test_loading_a_state_for_another_model_fails():
    with pytest.raises(ValueError):
        load_trainable(model(), {"0.weight": torch.zeros(4, 4)})
