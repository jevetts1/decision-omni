"""How long a LoRA training step takes on this Mac, and how much GPU memory it needs (milestone 3).

Loads the model with the A, B, C choice head, adds LoRA (rank 16) and trains on the first train
questions one at a time: forward pass, cross-entropy over the question's letters, backward pass,
AdamW step on the LoRA matrices and the head. Three setups, each on a freshly loaded model:
attention only, attention and feed-forward, and the same with gradient checkpointing (activations
recomputed during the backward pass instead of kept).

Checks: before training, the model with LoRA gives exactly the cached vectors (B starts at zero),
and after one pass the loss on the same questions has fallen (gradients reach the LoRA matrices).

Run from the repo root with `python -m decision_omni.experiments.choice.lora_cost`.
"""

import gc
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from ...data.slurp.questions import option_intents
from ...model.decision_model import DecisionModel, load_audio
from ...model.lora import ATTENTION, FEED_FORWARD, add_lora
from ...model.prompts import CHOICE_CODES
from ...model.schema import parse_question
from ...tools.vectors import load_vectors
from .baseline import audio_path
from .cache import MODEL_DIR, VECTORS_DIR, question_set
from .train_head import HEAD

QUESTIONS = 12
WARM_UP = 2  # steps left out of the timing: the first includes GPU setup
RANK, ALPHA = 16, 32
LEARNING_RATE = 1e-4
SETUPS = [
    ("attention", ATTENTION, False),
    ("attention + feed-forward", ATTENTION + FEED_FORWARD, False),
    ("attention + feed-forward, checkpointing", ATTENTION + FEED_FORWARD, True),
]
GB = 1024**3


def question_inputs(model: DecisionModel, row: dict) -> dict:
    return model.inputs(
        parse_question(row["question"]),
        audio=load_audio(audio_path(row)),
        letters=row["letters"],
    )


def question_loss(model: DecisionModel, row: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy over the question's own letters, and the hidden state the head read."""
    hidden = model.body(**question_inputs(model, row)).last_hidden_state[:, -1]
    codes = [CHOICE_CODES.index(letter) for letter in row["letters"]]
    answer = option_intents(row).index(row["answer"])
    target = torch.tensor([answer], device=hidden.device)
    return F.cross_entropy(model.heads["choice"](hidden, codes), target), hidden


@torch.no_grad()
def mean_loss(model: DecisionModel, rows: list[dict]) -> float:
    return statistics.fmean(question_loss(model, row)[0].item() for row in rows)


def measure(targets: list[str], checkpointing: bool, rows: list[dict], cached: np.ndarray) -> dict:
    model = DecisionModel.load(MODEL_DIR, choice_head=HEAD)
    loaded = torch.mps.driver_allocated_memory()
    parameters = add_lora(model.body.language_model, targets, RANK, ALPHA)
    head = list(model.heads["choice"].parameters())
    for parameter in head:
        parameter.requires_grad_(True)
    if checkpointing:
        model.body.gradient_checkpointing_enable({"use_reentrant": False})
        model.body.language_model.train()  # checkpointing only runs in training mode

    with torch.no_grad():
        _, hidden = question_loss(model, rows[0])
    start_difference = (hidden[0].float().cpu() - torch.from_numpy(cached[0])).abs().max().item()
    before = mean_loss(model, rows)

    optimiser = torch.optim.AdamW(parameters + head, lr=LEARNING_RATE, weight_decay=0)
    seconds = []
    for row in rows:
        began = time.perf_counter()
        loss, _ = question_loss(model, row)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        torch.mps.synchronize()
        seconds.append(time.perf_counter() - began)
    peak = torch.mps.driver_allocated_memory()
    after = mean_loss(model, rows)

    result = {
        "trainable": sum(p.numel() for p in parameters),
        "seconds": statistics.median(seconds[WARM_UP:]),
        "memory_loaded": loaded / GB,
        "memory_training": peak / GB,
        "start_difference": start_difference,
        "loss_before": before,
        "loss_after": after,
    }
    del model, optimiser, parameters, head
    gc.collect()
    torch.mps.empty_cache()
    return result


def main() -> None:
    rows = question_set("train")[:QUESTIONS]
    cached = load_vectors("train", VECTORS_DIR)["hidden"][:QUESTIONS]
    options = statistics.fmean(len(row["question"]["criteria"]) for row in rows)
    print(f"{QUESTIONS} train questions, {options:.1f} options on average, rank {RANK}", flush=True)
    for name, targets, checkpointing in SETUPS:
        r = measure(targets, checkpointing, rows, cached)
        print(
            f"{name:42} {r['trainable'] / 1e6:5.1f}M trainable  "
            f"{r['seconds'] * 1000:5.0f} ms per question  "
            f"GPU memory {r['memory_loaded']:.1f} GB loaded, {r['memory_training']:.1f} GB training  "
            f"start difference {r['start_difference']:.1e}  "
            f"loss {r['loss_before']:.3f} -> {r['loss_after']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
