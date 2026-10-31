"""LoRA: small trainable low-rank updates inside the frozen language model's linear layers.

A frozen linear layer computes W x. LoRA adds (alpha / r) B A x, with A [r, d_in] and B [d_out, r]
for a rank r much smaller than either dimension. B starts at zero, so before training the model is
exactly the frozen one, as the answer-code heads start at zero-shot; A starts small and random so
gradients reach B from the first step. Only A and B train. They are kept in float32, like the
heads, while the frozen weights stay in bfloat16.
"""

import math

import torch
from torch import nn

ATTENTION = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
FEED_FORWARD = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (alpha / r) B A x."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        device = base.weight.device
        a = torch.randn(rank, base.in_features, device=device) / math.sqrt(base.in_features)
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.float() @ self.a.T @ self.b.T) * self.scale
        return self.base(x) + update.to(x.dtype)


def add_lora(
    language_model: nn.Module, targets: list[str], rank: int, alpha: float
) -> list[nn.Parameter]:
    """Wrap each target linear layer (e.g. "self_attn.q_proj") in every decoder layer with
    LoRA, and return the new trainable parameters."""
    parameters = []
    for layer in language_model.layers:
        for target in targets:
            parent_name, name = target.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            wrapped = LoRALinear(getattr(parent, name), rank, alpha)
            setattr(parent, name, wrapped)
            parameters += [wrapped.a, wrapped.b]
    return parameters
