from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn


class AnswerCodeHead(nn.Module):
    """Scores a fixed set of answer-code tokens from a hidden state: (W . h + b) / T.

    Built from the language model's output layer, with no bias and a temperature of 1, it gives
    exactly the logits the model assigns to those tokens, so the untrained head is the zero-shot
    readout and training moves on from there. A trained head (`load`) has its own rows, a bias per
    code and a temperature fitted on held-out data.

    It keeps its weights and logits in float32 whatever the body runs in: bfloat16 logits around
    20 come in steps of 0.125, which ties many Yes/No answers at exactly 0.5.
    """

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None, temperature: float = 1.0
    ):
        super().__init__()
        weight = weight.detach().to(torch.float32, copy=True)
        self.weight = nn.Parameter(weight)  # [n_codes, hidden]
        bias = torch.zeros(len(weight)) if bias is None else bias.detach()
        self.bias = nn.Parameter(bias.to(torch.float32, copy=True))  # [n_codes]
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    @classmethod
    def from_lm_head(cls, lm_head: nn.Linear, token_ids: list[int]) -> "AnswerCodeHead":
        return cls(lm_head.weight[token_ids])

    @classmethod
    def load(cls, path: str | Path) -> "AnswerCodeHead":
        """A head saved by `experiments/choice/train_head.py`: weight [n_codes, hidden], bias
        [n_codes] and temperature, in the hidden state's own units."""
        saved = torch.load(path)
        return cls(saved["weight"], saved["bias"], saved["temperature"])

    @property
    def n_codes(self) -> int:
        return self.weight.shape[0]

    def forward(self, hidden: torch.Tensor, codes: Sequence[int] | None = None) -> torch.Tensor:
        """[batch, hidden] -> [batch, len(codes)]: the logits of the codes a question uses, in
        its order (every code if None). A softmax over them is the same as masking every other
        code to -inf."""
        logits = (hidden.to(self.weight.dtype) @ self.weight.T + self.bias) / self.temperature
        return logits if codes is None else logits[:, list(codes)]
