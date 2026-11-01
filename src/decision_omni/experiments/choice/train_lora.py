"""Train LoRA and the choice head together on SLURP questions (milestone 3).

Starts from the frozen model with the A, B, C head from `train_head.py`, adds rank-16 LoRA to
every attention and feed-forward projection of the language model (`model/lora.py`), and trains
both on the real train questions, shuffled, in one pass. Each question runs forward and backward
on its own (audio lengths differ); gradients add up over ACCUMULATE questions per update, are
clipped to a norm of MAX_GRAD_NORM, and AdamW steps with a learning rate that warms up over
WARM_UP updates and then decays along a cosine.

Every DEVEL_EVERY training questions it scores DEVEL_SIZE devel questions and keeps the state with
the lowest devel cross-entropy (artifacts/lora/best.pt). The latest state is saved at each check
too, so a stopped run continues with `--resume`, and every check's trained weights are kept in
checkpoints/<questions seen>.pt (about 120 MB each), so earlier checkpoints can be scored on the
held-out sets: one that has changed the body less may carry over to unseen intents better. At the end a temperature is fitted on the devel
questions with the best state.

With `--renamed` it trains on train_renamed and devel_renamed instead (`data/slurp/names.py`:
75% of the options renamed) and saves to artifacts/lora_renamed/. With `--regrouped` it trains on
train_regrouped and devel_regrouped (`data/slurp/regroup.py`: half intent questions, a quarter
asking for the area, a quarter with mixed levels) and saves to artifacts/lora_regrouped/.

Run from the repo root, keeping the Mac awake:
`caffeinate -i uv run python -m decision_omni.experiments.choice.train_lora [--renamed |
--regrouped]`. About 3 hours, 3.5 with `--renamed`. Progress goes to the terminal and TensorBoard (`runs/`).
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from ...model.decision_model import DecisionModel
from ...model.lora import ATTENTION, FEED_FORWARD, add_lora
from ...tools.tracking import close, log_settings, run_writers
from .cache import MODEL_DIR, load_questions, stratified_by_intent
from .lora_cost import question_inputs, question_loss
from .train_head import HEAD, accuracy, cross_entropy, fit_temperature, targets

OUT = Path("artifacts/lora")
OUT_RENAMED = Path("artifacts/lora_renamed")  # trained with `--renamed`
OUT_REGROUPED = Path("artifacts/lora_regrouped")  # trained with `--regrouped`
VERSIONS = {"": OUT, "_renamed": OUT_RENAMED, "_regrouped": OUT_REGROUPED}  # file suffix: out
RANK, ALPHA = 16, 32
TARGETS = ATTENTION + FEED_FORWARD
LEARNING_RATE = 1e-4
WARM_UP = 50  # updates
ACCUMULATE = 8  # questions per update
MAX_GRAD_NORM = 1.0
DEVEL_SIZE = 2000
DEVEL_EVERY = 5000  # training questions between devel checks
PRINT_EVERY = 500
SEED = 0
CONFIG = {"rank": RANK, "alpha": ALPHA, "targets": TARGETS}  # saved with each checkpoint


def lora_model() -> tuple[DecisionModel, list[torch.nn.Parameter]]:
    """The model with the A, B, C choice head and LoRA added; returns it and what trains."""
    model = DecisionModel.load(MODEL_DIR, choice_head=HEAD)
    head = model.heads["choice"]
    head.temperature.fill_(1.0)  # trained at 1, refitted on devel at the end
    parameters = add_lora(model.body.language_model, TARGETS, RANK, ALPHA)
    parameters += list(head.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    return model, parameters


def load_lora(path: Path = OUT / "best.pt") -> DecisionModel:
    """The model with the LoRA matrices, choice head and temperature saved by a finished run,
    ready to answer (nothing trainable)."""
    saved = torch.load(path)
    if saved.get("config", CONFIG) != CONFIG:
        raise ValueError(f"{path} was trained with {saved['config']}, not {CONFIG}")
    model, _ = lora_model()
    load_trainable(model, saved["trainable"])
    model.heads["choice"].temperature.fill_(saved["temperature"])
    model.requires_grad_(False)
    return model


def trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Every trainable tensor by name: the LoRA matrices and the head."""
    return {
        name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad
    }


def load_trainable(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    if set(state) != {name for name, p in parameters.items() if p.requires_grad}:
        raise ValueError("saved state doesn't match this model's trainable parameters")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


def learning_rate_factor(update: int, total: int) -> float:
    """Linear warm-up over WARM_UP updates, then a cosine decay to 0 by the last update."""
    if update < WARM_UP:
        return (update + 1) / WARM_UP
    progress = (update - WARM_UP) / max(1, total - WARM_UP)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def choice_logits(model: DecisionModel, rows: list[dict]) -> torch.Tensor:
    """All 26 choice logits for each question, [n, 26]."""
    logits = []
    for row in rows:
        hidden = model.body(**question_inputs(model, row)).last_hidden_state[:, -1]
        logits.append(model.heads["choice"](hidden)[0].float().cpu())
    return torch.stack(logits)


def devel_scores(model: DecisionModel, rows: list[dict], devel_targets: tuple) -> dict:
    logits = choice_logits(model, rows)[None]
    return {
        "cross_entropy": cross_entropy(logits, *devel_targets).item(),
        "accuracy": accuracy(logits, *devel_targets).item(),
    }


def train(
    model, parameters, train_rows, devel_rows, writers, resume: dict | None, out: Path
) -> float:
    """One pass over train_rows, saving checkpoints to `out`; returns the best devel
    cross-entropy."""
    optimiser = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0)
    total = math.ceil(len(train_rows) / ACCUMULATE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda update: learning_rate_factor(update, total)
    )
    devel_targets = targets(devel_rows)
    seen, best = 0, math.inf
    if resume:
        load_trainable(model, resume["trainable"])
        optimiser.load_state_dict(resume["optimiser"])
        scheduler.load_state_dict(resume["scheduler"])
        seen, best = resume["seen"], resume["best"]

    def check() -> None:
        nonlocal best
        scores = devel_scores(model, devel_rows, devel_targets)
        for name, value in scores.items():
            writers["devel"].add_scalar(name, value, seen)
        state = {"trainable": trainable_state(model), "seen": seen, "config": CONFIG}
        (out / "checkpoints").mkdir(exist_ok=True)
        torch.save(state, out / "checkpoints" / f"{seen:06d}.pt")
        if scores["cross_entropy"] < best:
            best = scores["cross_entropy"]
            torch.save(state, out / "best.pt")
        latest = {
            **state,
            "optimiser": optimiser.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best": best,
        }
        torch.save(latest, out / "latest.pt")
        print(
            f"devel at {seen:,}: cross-entropy {scores['cross_entropy']:.3f}, "
            f"accuracy {scores['accuracy']:.1%} (best {best:.3f})",
            flush=True,
        )

    if seen == 0:
        check()
    began, recent = time.perf_counter(), []
    for start in range(seen, len(train_rows), ACCUMULATE):
        batch = train_rows[start : start + ACCUMULATE]
        losses = []
        for row in batch:
            loss, _ = question_loss(model, row)
            (loss / len(batch)).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
        optimiser.step()
        scheduler.step()
        optimiser.zero_grad()
        seen += len(batch)
        recent += losses
        writers["fit"].add_scalar("cross_entropy", statistics.fmean(losses), seen)
        writers["fit"].add_scalar("learning_rate", scheduler.get_last_lr()[0], seen)
        if seen % PRINT_EVERY < ACCUMULATE:
            rate = (time.perf_counter() - began) / (seen - (resume or {}).get("seen", 0))
            hours = rate * (len(train_rows) - seen) / 3600
            print(
                f"  {seen:,}/{len(train_rows):,}  fit cross-entropy {statistics.fmean(recent):.3f}  "
                f"{rate * 1000:.0f} ms per question, {hours:.1f} h to go",
                flush=True,
            )
            recent = []
        if seen % DEVEL_EVERY < ACCUMULATE or seen == len(train_rows):
            check()
    return best


def main(resume: bool, suffix: str) -> None:
    out = VERSIONS[suffix]
    out.mkdir(parents=True, exist_ok=True)
    train_rows = load_questions("train" + suffix)
    random.Random(SEED).shuffle(train_rows)
    devel_rows = stratified_by_intent(load_questions("devel" + suffix), DEVEL_SIZE)
    model, parameters = lora_model()
    saved = torch.load(out / "latest.pt") if resume else None
    trainable = sum(p.numel() for p in parameters)
    print(
        f"{len(train_rows):,} train questions, {len(devel_rows):,} devel, "
        f"{trainable / 1e6:.1f}M trainable" + (f", resuming at {saved['seen']:,}" if saved else ""),
        flush=True,
    )
    writers = run_writers("lora" + suffix.replace("_", "-") + ("-resumed" if resume else ""))
    best = train(model, parameters, train_rows, devel_rows, writers, saved, out)

    load_trainable(model, torch.load(out / "best.pt")["trainable"])
    devel_targets = targets(devel_rows)
    temperature = fit_temperature(choice_logits(model, devel_rows), *devel_targets)
    best_state = torch.load(out / "best.pt")
    torch.save({**best_state, "temperature": temperature}, out / "best.pt")
    print(
        f"best devel cross-entropy {best:.3f} at {best_state['seen']:,}; temperature {temperature:.3f}"
    )
    settings = {
        "questions": "train" + suffix,
        "targets": "attention + feed-forward",
        "rank": RANK,
        "alpha": ALPHA,
        "learning_rate": LEARNING_RATE,
        "warm_up_updates": WARM_UP,
        "questions_per_update": ACCUMULATE,
        "max_grad_norm": MAX_GRAD_NORM,
        "train_questions": len(train_rows),
        "devel_questions": len(devel_rows),
        "trainable": trainable,
        "best_at": best_state["seen"],
        "temperature": temperature,
    }
    log_settings(writers["summary"], settings, {"devel_cross_entropy": best})
    close(writers)


if __name__ == "__main__":
    flags = sys.argv[1:]
    suffix = "_renamed" if "--renamed" in flags else "_regrouped" if "--regrouped" in flags else ""
    main(resume="--resume" in flags, suffix=suffix)
