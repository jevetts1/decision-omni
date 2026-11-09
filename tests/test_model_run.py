import pytest
import torch
from torch import nn

from decision_omni.model.run import copy_trained, names_of


def small_model() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))


def test_names_of_finds_the_parameters_names():
    model = small_model()
    assert names_of(model, list(model[1].parameters())) == {"1.weight", "1.bias"}


def test_copy_trained_copies_by_name():
    model = small_model()
    state = {"1.weight": torch.ones(2, 2), "1.bias": torch.full((2,), 2.0)}
    copy_trained(model, state, {"1.weight", "1.bias"})
    assert torch.equal(model[1].weight, torch.ones(2, 2))
    assert torch.equal(model[1].bias, torch.full((2,), 2.0))


def test_copy_trained_refuses_a_missing_or_extra_tensor():
    model = small_model()
    with pytest.raises(ValueError, match="missing"):
        copy_trained(model, {"1.weight": torch.ones(2, 2)}, {"1.weight", "1.bias"})
    with pytest.raises(ValueError, match="extra"):
        copy_trained(model, {"1.weight": torch.ones(2, 2), "0.bias": torch.ones(2)}, {"1.weight"})
