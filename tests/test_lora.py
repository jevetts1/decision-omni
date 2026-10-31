import torch
from torch import nn

from decision_omni.model.lora import LoRALinear, add_lora


def test_lora_starts_as_the_frozen_layer():
    torch.manual_seed(0)
    base = nn.Linear(8, 4, bias=False)
    x = torch.randn(3, 8)
    assert torch.equal(LoRALinear(base, rank=2, alpha=4)(x), base(x))


def test_only_the_low_rank_matrices_get_gradients():
    torch.manual_seed(0)
    base = nn.Linear(8, 4, bias=False).requires_grad_(False)
    lora = LoRALinear(base, rank=2, alpha=4)
    lora(torch.randn(3, 8)).sum().backward()
    assert base.weight.grad is None
    assert lora.b.grad is not None and lora.b.grad.abs().sum() > 0


def test_update_is_scaled_b_a_x():
    torch.manual_seed(0)
    base = nn.Linear(8, 4, bias=False)
    lora = LoRALinear(base, rank=2, alpha=4)
    with torch.no_grad():
        lora.b.copy_(torch.randn(4, 2))
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x) + 2 * (x @ lora.a.T @ lora.b.T), atol=1e-6)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8)


def test_add_lora_wraps_every_layer_and_returns_its_parameters():
    model = nn.Module()
    model.layers = nn.ModuleList([Block(), Block()])
    parameters = add_lora(model, ["self_attn.q_proj"], rank=2, alpha=4)
    assert all(isinstance(block.self_attn.q_proj, LoRALinear) for block in model.layers)
    assert sum(p.numel() for p in parameters) == 2 * (2 * 8 + 8 * 2)
