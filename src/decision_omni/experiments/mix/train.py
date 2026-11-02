"""Train one LoRA and the three heads on the mixed question set (milestone 4).

As `experiments/choice/train_lora.py` (rank-16 LoRA on every attention and feed-forward projection,
8 questions per update, gradients clipped, AdamW with warm-up and cosine decay, one pass), but over
the mix (`mix.py`) and with all three heads training. The choice head starts from the A, B, C head
as in runs 1-3; the noul and score heads start from the output layer's rows (the zero-shot
readout). The audio encoder's output comes from the cache (`inputs.py`), filled as clips are first
used.

Losses, each multiplied by the row's `weight` (turn clips' length weights; 1 elsewhere):
- choice: cross-entropy over the question's own letters;
- noul: cross-entropy over Yes and No;
- score: a float label on 0-9 becomes a two-level target, its weight split between the two
  nearest levels (7.38 -> 62% on 7, 38% on 8), with cross-entropy over the digit codes; the
  expected level of that target is the label exactly (decisions table, Score targets).

Every DEVEL_EVERY questions it scores the devel sample (`mix.devel_mix`) and logs cross-entropy
and accuracy (absolute error for scores) per dataset. The kept state is the one with the lowest mean
of the datasets' devel losses, each dataset counted once, so four noul datasets don't outvote three
score ones. Every check's weights are kept in checkpoints/. At the end each head gets a temperature
fitted on its devel questions.

Run from the repo root, keeping the Mac awake and capping GPU memory (see `profile.py`):

    caffeinate -i env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \\
        python -m decision_omni.experiments.mix.train [--smoke] [--resume]

The run's questions are saved to mix.json beside its checkpoints; a run whose folder already has
one (a resumed run, or one prepared ahead) reads it instead of drawing. `--out DIR` trains into
another folder; `--extend PATH` starts from a recorded run's mix.json plus the datasets it didn't
have (run 2: `--out artifacts/lora_mix_stop --extend artifacts/lora_mix/mix.json`).
`--smoke` trains on SMOKE_QUESTIONS questions with a small devel sample, into its own folder, to
check the whole run end to end. Progress goes to the terminal and TensorBoard (`runs/`).
"""

import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from ...data.choice import option_intents
from ...model.decision_model import DecisionModel
from ...model.lora import add_lora
from ...model.prompts import CHOICE_CODES
from ...tools.tracking import close, log_settings, resumed_writers, run_folder, run_writers
from ..choice.cache import MODEL_DIR
from ..choice.train_head import HEAD
from ..choice.train_lora import (
    ACCUMULATE,
    ALPHA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    RANK,
    TARGETS,
    WARM_UP,
    learning_rate_factor,
    load_trainable,
    trainable_state,
)
from . import mix
from .inputs import audio_file, cached_audio, question_inputs

OUT = Path("artifacts/lora_mix")
OUT_SMOKE = Path("artifacts/lora_mix_smoke")
DEVEL_EVERY = 10_000
PRINT_EVERY = 500
SMOKE_QUESTIONS = 320
SMOKE_DEVEL = 8  # per dataset
TEMPERATURES = torch.logspace(-1, 1, 201)  # 0.1 to 10
CONFIG = {"rank": RANK, "alpha": ALPHA, "targets": TARGETS, "heads": "choice, noul, score"}


def mix_model() -> tuple[DecisionModel, list[torch.nn.Parameter]]:
    """The model with LoRA added and all three heads trainable, at temperature 1."""
    model = DecisionModel.load(MODEL_DIR, choice_head=HEAD)
    parameters = add_lora(model.body.language_model, TARGETS, RANK, ALPHA)
    for head in model.heads.values():
        head.temperature.fill_(1.0)  # trained at 1, refitted on devel at the end
        parameters += list(head.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    return model, parameters


def score_target(score: float, levels: int) -> torch.Tensor:
    """The label's weight split between its two nearest levels, so the expected level is the
    label: 7.38 -> 0.62 on 7, 0.38 on 8."""
    score = min(max(score, 0.0), levels - 1.0)
    low = min(int(score), levels - 2)
    target = torch.zeros(levels)
    target[low], target[low + 1] = low + 1 - score, score - low
    return target


def head_and_target(model: DecisionModel, row: dict, hidden: torch.Tensor):
    """The question's logits over its own codes, [1, codes], and its target distribution."""
    question = row["question"]
    if question["type"] == "choice":
        logits = model.heads["choice"](hidden, [CHOICE_CODES.index(x) for x in row["letters"]])
        target = F.one_hot(torch.tensor(option_intents(row).index(row["answer"])), logits.shape[1])
    elif question["type"] == "noul":
        logits = model.heads["noul"](hidden)  # Yes, No
        target = torch.tensor([1.0, 0.0] if row["answer"] else [0.0, 1.0])
    else:
        levels = len(question["criteria"])
        logits = model.heads["score"](hidden, range(levels))
        target = score_target(row["score"], levels)
    return logits, target.to(logits.device, logits.dtype)[None]


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a target distribution; with a one-hot target, the usual one."""
    return -(target * logits.log_softmax(-1)).sum(-1).mean()


def forward(model: DecisionModel, row: dict):
    """The question's logits and target, through the body with its cached audio."""
    audio = audio_file(row)
    clip = cached_audio(model, audio) if audio is not None else None
    hidden = model.body(**question_inputs(model, row, clip)).last_hidden_state[:, -1]
    return head_and_target(model, row, hidden)


def row_result(row: dict, logits: torch.Tensor, target: torch.Tensor) -> dict:
    """Loss, and accuracy (choice, noul) or absolute error in levels (score)."""
    result = {"loss": soft_cross_entropy(logits, target).item(), "weight": row.get("weight", 1.0)}
    if row["question"]["type"] == "score":
        levels = torch.arange(logits.shape[1], device=logits.device, dtype=logits.dtype)
        expected = (logits.softmax(-1)[0] * levels).sum().item()
        result["error"] = abs(expected - row["score"])
    else:
        result["accuracy"] = float(logits.argmax().item() == target.argmax().item())
    return result


@torch.no_grad()
def devel_scores(model: DecisionModel, rows: list[dict]) -> dict[str, dict[str, float]]:
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row_result(row, *forward(model, row)))
    return summarised(by_dataset)


def summarised(by_dataset: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    """Per dataset, weighted means of each result; plus `mean_loss` over datasets."""
    scores = {}
    for dataset, results in by_dataset.items():
        total = sum(r["weight"] for r in results)
        keys = [k for k in results[0] if k != "weight"]
        scores[dataset] = {k: sum(r[k] * r["weight"] for r in results) / total for k in keys}
    scores["all"] = {"mean_loss": statistics.fmean(s["loss"] for s in scores.values())}
    return scores


def print_check(seen: int, scores: dict, best: float) -> None:
    print(f"devel at {seen:,}: mean loss {scores['all']['mean_loss']:.3f} (best {best:.3f})")
    for dataset, values in scores.items():
        if dataset != "all":
            print(f"    {dataset:<22}" + "  ".join(f"{k} {v:.3f}" for k, v in values.items()))
    sys.stdout.flush()


def log_fit(writer, recent: dict[str, list[tuple[float, float]]], seen: int) -> None:
    """Fit cross-entropy since the last log under the tags devel uses, so TensorBoard draws fit
    and devel on one chart: overall, the mean of every question's weighted loss (what training
    minimises); per dataset, weighted as devel's is."""
    pairs = [pair for dataset_pairs in recent.values() for pair in dataset_pairs]
    writer.add_scalar("cross_entropy", statistics.fmean(l * w for l, w in pairs), seen)
    for dataset, dataset_pairs in recent.items():
        value = sum(l * w for l, w in dataset_pairs) / sum(w for _, w in dataset_pairs)
        writer.add_scalar(f"{dataset}/cross_entropy", value, seen)


def log_devel(writer, scores: dict[str, dict[str, float]], seen: int) -> None:
    """Devel results under the fit tags: overall, the mean of the datasets' cross-entropies (the
    number the kept state is chosen by); per dataset, cross-entropy and accuracy or error."""
    writer.add_scalar("cross_entropy", scores["all"]["mean_loss"], seen)
    for dataset, values in scores.items():
        if dataset != "all":
            for name, value in values.items():
                tag = "cross_entropy" if name == "loss" else name
                writer.add_scalar(f"{dataset}/{tag}", value, seen)


def train(model, parameters, train_rows, devel_rows, writers, resume, out: Path) -> float:
    """One pass over train_rows, saving checkpoints to `out`; returns the best devel mean loss."""
    optimiser = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0)
    total = math.ceil(len(train_rows) / ACCUMULATE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda update: learning_rate_factor(update, total)
    )
    seen, best = 0, math.inf
    if resume:
        load_trainable(model, resume["trainable"])
        optimiser.load_state_dict(resume["optimiser"])
        scheduler.load_state_dict(resume["scheduler"])
        seen, best = resume["seen"], resume["best"]
    devel_every = DEVEL_EVERY if len(train_rows) > DEVEL_EVERY else len(train_rows) // 2

    def check() -> None:
        nonlocal best
        scores = devel_scores(model, devel_rows)
        log_devel(writers["devel"], scores, seen)
        state = {"trainable": trainable_state(model), "seen": seen, "config": CONFIG}
        (out / "checkpoints").mkdir(exist_ok=True)
        torch.save(state, out / "checkpoints" / f"{seen:06d}.pt")
        if scores["all"]["mean_loss"] < best:
            best = scores["all"]["mean_loss"]
            torch.save(state, out / "best.pt")
        extra = {
            "optimiser": optimiser.state_dict(),
            "scheduler": scheduler.state_dict(),
            "run": str(run_folder(writers)),
        }
        torch.save({**state, **extra, "best": best}, out / "latest.pt")
        print_check(seen, scores, best)

    if seen == 0:
        check()
    began, start_seen = time.perf_counter(), seen
    recent, recent_by_dataset = defaultdict(list), defaultdict(list)
    for start in range(seen, len(train_rows), ACCUMULATE):
        batch = train_rows[start : start + ACCUMULATE]
        for row in batch:
            logits, target = forward(model, row)
            unweighted = soft_cross_entropy(logits, target)
            weight = row.get("weight", 1.0)
            (unweighted * weight / len(batch)).backward()
            recent[row["question"]["type"]].append(unweighted.item() * weight)
            recent_by_dataset[row["dataset"]].append((unweighted.item(), weight))
        torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
        optimiser.step()
        scheduler.step()
        optimiser.zero_grad()
        seen += len(batch)
        writers["fit"].add_scalar("learning_rate", scheduler.get_last_lr()[0], seen)
        if seen % PRINT_EVERY < ACCUMULATE:
            rate = (time.perf_counter() - began) / (seen - start_seen)
            hours = rate * (len(train_rows) - seen) / 3600
            by_type = "  ".join(f"{k} {statistics.fmean(v):.3f}" for k, v in sorted(recent.items()))
            print(
                f"  {seen:,}/{len(train_rows):,}  fit loss {by_type}  "
                f"{rate * 1000:.0f} ms per question, {hours:.1f} h to go",
                flush=True,
            )
            log_fit(writers["fit"], recent_by_dataset, seen)
            recent, recent_by_dataset = defaultdict(list), defaultdict(list)
        if seen % devel_every < ACCUMULATE or seen == len(train_rows):
            check()
    return best


@torch.no_grad()
def fit_temperatures(model: DecisionModel, rows: list[dict]) -> dict[str, float]:
    """For each head, the temperature from TEMPERATURES with the lowest mean devel loss on its
    own questions."""
    pairs = defaultdict(list)
    for row in rows:
        logits, target = forward(model, row)
        pairs[row["question"]["type"]].append((logits.float().cpu(), target.float().cpu()))
    return {kind: best_temperature(kind_pairs) for kind, kind_pairs in pairs.items()}


def best_temperature(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """The temperature from TEMPERATURES with the lowest mean loss over (logits, target) pairs."""
    losses = [
        statistics.fmean(soft_cross_entropy(l / t, y).item() for l, y in pairs)
        for t in TEMPERATURES
    ]
    return TEMPERATURES[losses.index(min(losses))].item()


def main(resume: bool, smoke: bool, out: Path | None = None, extend: Path | None = None) -> None:
    out = out or (OUT_SMOKE if smoke else OUT)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "mix.json").exists():
        train_rows, devel_rows = mix.load_mix(out / "mix.json")
    else:
        if extend:
            train_rows, devel_rows = mix.extended_mix(extend)
        else:
            train_rows, devel_rows = mix.training_mix(), mix.devel_mix()
        mix.save_mix(train_rows, devel_rows, out / "mix.json")
    if smoke:
        train_rows = train_rows[:SMOKE_QUESTIONS]
        devel_rows = [
            row for i, row in enumerate(devel_rows) if i % mix.DEVEL_PER_DATASET < SMOKE_DEVEL
        ]
    model, parameters = mix_model()
    saved = torch.load(out / "latest.pt") if resume else None
    trainable = sum(p.numel() for p in parameters)
    print(
        f"{len(train_rows):,} train questions, {len(devel_rows):,} devel, "
        f"{trainable / 1e6:.1f}M trainable" + (f", resuming at {saved['seen']:,}" if saved else ""),
        flush=True,
    )
    if saved and "run" in saved:
        writers = resumed_writers(Path(saved["run"]), saved["seen"])
    else:
        writers = run_writers(out.name.replace("_", "-"))
    best = train(model, parameters, train_rows, devel_rows, writers, saved, out)

    best_state = torch.load(out / "best.pt")
    load_trainable(model, best_state["trainable"])
    temperatures = fit_temperatures(model, devel_rows)
    torch.save({**best_state, "temperatures": temperatures}, out / "best.pt")
    print(f"best devel mean loss {best:.3f} at {best_state['seen']:,}; temperatures {temperatures}")
    settings = {
        "mix_cap": mix.CAP,
        "when2call_calls": mix.WHEN2CALL_CALLS,
        "datasets": ", ".join(mix.DATASETS),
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
        **{f"temperature_{kind}": t for kind, t in temperatures.items()},
    }
    log_settings(writers["summary"], settings, {"devel_mean_loss": best})
    close(writers)


def flag_value(flags: list[str], name: str) -> Path | None:
    return Path(flags[flags.index(name) + 1]) if name in flags else None


if __name__ == "__main__":
    flags = sys.argv[1:]
    main(
        resume="--resume" in flags,
        smoke="--smoke" in flags,
        out=flag_value(flags, "--out"),
        extend=flag_value(flags, "--extend"),
    )
