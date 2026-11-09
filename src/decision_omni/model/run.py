"""A trained run loaded for use: the frozen body with the run's LoRA, its three heads and the
temperatures fitted on devel. The harness and the model server load the model through here, so
they don't import experiment code.

The LoRA's rank, alpha and target layers come from the checkpoint's own `config`, which every
mixed-run checkpoint has, so nothing here repeats a training setting.
"""

from pathlib import Path

import torch
from torch import nn

from .decision_model import WEIGHTS_DIR, DecisionModel
from .lora import add_lora

HARNESS_RUN = Path("artifacts/lora_mix/chosen.pt")  # mix 1, kept by rule C (milestone 4)


def names_of(model: nn.Module, parameters: list[nn.Parameter]) -> set[str]:
    """The names `model` gives these parameters."""
    wanted = {id(p) for p in parameters}
    return {name for name, p in model.named_parameters() if id(p) in wanted}


def copy_trained(model: nn.Module, state: dict[str, torch.Tensor], expected: set[str]) -> None:
    """Copy a run's saved tensors into the model by name. ValueError unless the file has exactly
    the `expected` names: one left out would leave its LoRA at zero, which switches it off."""
    if set(state) != expected:
        missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
        raise ValueError(
            f"checkpoint doesn't match the model: missing {missing[:3]}, extra {extra[:3]}"
        )
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


def load_run(path: Path = HARNESS_RUN, model_dir: Path = WEIGHTS_DIR) -> DecisionModel:
    """The model with a run's LoRA and heads, and its fitted temperatures if the file has them
    (a devel check's checkpoint doesn't)."""
    saved = torch.load(path, map_location="cpu")
    config = saved["config"]
    model = DecisionModel.load(str(model_dir))
    lora = add_lora(model.body.language_model, config["targets"], config["rank"], config["alpha"])
    expected = names_of(model, lora + list(model.heads.parameters()))
    copy_trained(model, saved["trainable"], expected)
    for kind, temperature in saved.get("temperatures", {}).items():
        model.heads[kind].temperature.fill_(temperature)
    model.requires_grad_(False)
    return model
