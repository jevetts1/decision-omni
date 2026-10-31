import torch
from torch import nn


class AnswerCodeHead(nn.Module):
    """Scores a fixed set of answer-code tokens from a hidden state.

    Built from the language model's output layer, it starts out giving exactly the logits the
    model assigns to those tokens, so the untrained head is the zero-shot readout and training
    it moves on from there.

    It keeps its weights and logits in float32 whatever the body runs in: bfloat16 logits around
    20 come in steps of 0.125, which ties many Yes/No answers at exactly 0.5.
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        weight = weight.detach().to(torch.float32, copy=True)
        self.weight = nn.Parameter(weight)  # [n_codes, hidden]

    @classmethod
    def from_lm_head(cls, lm_head: nn.Linear, token_ids: list[int]) -> "AnswerCodeHead":
        return cls(lm_head.weight[token_ids])

    @property
    def n_codes(self) -> int:
        return self.weight.shape[0]

    def forward(self, hidden: torch.Tensor, n_options: int | None = None) -> torch.Tensor:
        """[batch, hidden] -> [batch, n_codes]; codes past `n_options` are masked to -inf."""
        logits = hidden.to(self.weight.dtype) @ self.weight.T
        if n_options is not None and n_options < self.n_codes:
            masked = torch.arange(self.n_codes, device=logits.device) >= n_options
            logits = logits.masked_fill(masked, float("-inf"))
        return logits
