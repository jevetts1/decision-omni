"""Train the choice head on cached SLURP question vectors (milestone 3).

The head starts as the output layer's 26 rows for A-Z, the zero-shot model. Training moves them
so the right option's letter gets the highest logit: cross-entropy over each question's own
letters.

Inputs are standardised on the train questions, as for the probes: across dimensions of the last
hidden state the spread runs from 0.004 to 4.2, and some dimensions sit at large near-constant
offsets (-68.8 with a spread of 2.65), so in raw units no one learning rate suits every weight.
The rows move into standardised units (W_z = W * spread) with a bias per letter that takes up the
offsets (b = W . mean), so the starting head gives exactly the zero-shot logits.

The penalty pulls the rows towards the zero-shot rows rather than towards zero (L2-SP):
lambda * ||W_z - W_z0||^2. The biases aren't penalised. A small lambda lets the rows move freely;
a very large one keeps them at zero-shot, so only the biases (letter preferences) train. One head
per lambda, fitted side by side; lambda is chosen by devel cross-entropy (devel has no iot). A
temperature is then fitted on devel.

Run from the repo root with `python -m decision_omni.experiments.choice.train_head` after caching
train and devel. The chosen head, in the hidden state's own units, goes to artifacts/choice_head.pt,
and the plots to artifacts/plots/choice_training.png and choice_lambda.png.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure

from ...data.slurp.questions import RANDOM_LETTERS, option_intents
from ...model.decision_model import default_device, output_rows
from ...model.prompts import CHOICE_CODES
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.tracking import close, log_settings, run_writers
from ...tools.vectors import load_vectors, standardiser
from .cache import VECTORS_DIR, question_set

HEAD = Path("artifacts/choice_head.pt")
LAMBDAS = np.logspace(-6, 1, 15)  # half-decade steps from 0.000001 to 10
STEPS = 2000  # full batch: every step is one pass over the train questions
LEARNING_RATE = 0.001  # 0.01 overshot: devel cross-entropy jumped from 1.38 to 2.1 in 10 steps
SHOWN = [0, 6, 12]  # positions in LAMBDAS (0.000001, 0.001, 1) whose training curves are drawn
TEMPERATURES = np.logspace(-1, 1, 201)  # 0.1 to 10


def targets(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Which codes each question uses, [n, 26] (True = one of its letters), and the code of its
    right answer, [n]."""
    mask = torch.zeros(len(rows), len(CHOICE_CODES), dtype=torch.bool)
    answer = torch.zeros(len(rows), dtype=torch.long)
    for i, row in enumerate(rows):
        codes = [CHOICE_CODES.index(letter) for letter in row["letters"]]
        mask[i, codes] = True
        answer[i] = codes[option_intents(row).index(row["answer"])]
    return mask, answer


def head_logits(z: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[n, d] inputs, [k, 26, d] rows and [k, 26] biases for k heads -> [k, n, 26]."""
    return torch.einsum("nd,kcd->knc", z, w) + b[:, None, :]


def cross_entropy(logits: torch.Tensor, mask: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
    """[k, n, 26] logits -> each head's mean cross-entropy over its questions' own letters, [k]."""
    logits = logits.masked_fill(~mask, float("-inf"))
    k, n, codes = logits.shape
    losses = F.cross_entropy(logits.reshape(k * n, codes), answer.repeat(k), reduction="none")
    return losses.view(k, n).mean(1)


def accuracy(logits: torch.Tensor, mask: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
    """[k, n, 26] logits -> each head's share of questions answered right, [k]."""
    top = logits.masked_fill(~mask, float("-inf")).argmax(-1)
    return (top == answer).float().mean(1)


def fit_heads(
    fit: tuple, devel: tuple, start: tuple, lams: np.ndarray, writers: dict | None = None
) -> dict:
    """One head per lambda by full-batch Adam with a cosine learning-rate schedule, from the
    zero-shot rows `start` = (W_z0 [26, d], b0 [26]). `fit` and `devel` are (z, mask, answer).

    Returns rows [k, 26, d], biases [k, 26], and the cross-entropy (without the penalty) on the fit
    and devel questions before every step and after the last, [steps + 1, k]. With `writers`
    (from `tracking.run_writers`), both losses go to TensorBoard as they are computed.
    """
    names = [f"cross_entropy/λ {lam:g}" for lam in lams]
    w0 = start[0].expand(len(lams), -1, -1)
    w = w0.clone().requires_grad_()
    b = start[1].expand(len(lams), -1).clone().requires_grad_()
    lams = torch.as_tensor(lams, dtype=torch.float32, device=w.device)
    optimiser = torch.optim.Adam([w, b], lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, STEPS)
    history = {"fit": [], "devel": []}
    for step in range(STEPS + 1):
        loss = cross_entropy(head_logits(fit[0], w, b), *fit[1:])
        with torch.no_grad():
            history["fit"].append(loss.tolist())
            history["devel"].append(cross_entropy(head_logits(devel[0], w, b), *devel[1:]).tolist())
            for split in ("fit", "devel") if writers else ():
                for name, value in zip(names, history[split][-1]):
                    writers[split].add_scalar(name, value, step)
        if step == STEPS:
            break
        optimiser.zero_grad()
        (loss + lams * (w - w0).pow(2).sum((1, 2))).sum().backward()
        optimiser.step()
        schedule.step()
    return {
        "w": w.detach(),
        "b": b.detach(),
        **{name: np.array(values) for name, values in history.items()},
    }


def fit_temperature(logits: torch.Tensor, mask: torch.Tensor, answer: torch.Tensor) -> float:
    """The temperature T (logits / T) with the lowest devel cross-entropy, from a grid."""
    losses = [cross_entropy(logits[None] / t, mask, answer).item() for t in TEMPERATURES]
    return float(TEMPERATURES[int(np.argmin(losses))])


def raw_head(w_z: torch.Tensor, b: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """A head in standardised units back in the hidden state's own: z = (h - mean) / std, so
    W_z . z + b = (W_z / std) . h + (b - (W_z / std) . mean)."""
    weight = w_z / std
    return weight, b - weight @ mean


def load_set(name: str, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = question_set(name)
    vectors = load_vectors(name, VECTORS_DIR)
    if list(vectors["ids"]) != [row["audio"] for row in rows]:
        raise ValueError(f"{name}: cached vectors are not in question order")
    if list(vectors.get("letters", [])) != ["".join(row["letters"]) for row in rows]:
        raise ValueError(f"{name}: cached vectors were made with other letters; cache again")
    mask, answer = targets(rows)
    hidden = torch.from_numpy(vectors["hidden"])
    return hidden.to(device), mask.to(device), answer.to(device)


def plot_training(result: dict, path: Path) -> Figure:
    fig = Figure(figsize=(7, 4.2), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Choice head training, from the zero-shot rows", "step (log scale after 1)")
    ax.set_xscale("symlog", linthresh=1)
    for colour, i in zip(SERIES, SHOWN):
        lam = LAMBDAS[i]
        ax.plot(result["devel"][:, i], color=colour, linewidth=1.5, label=f"λ = {lam:g}, devel")
        ax.plot(
            result["fit"][:, i],
            color=colour,
            linewidth=1.5,
            linestyle="--",
            label=f"λ = {lam:g}, fit",
        )
    ax.set_ylabel("cross-entropy (lower is better)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig


def plot_lambdas(result: dict, devel_accuracy: np.ndarray, best: float, path: Path) -> Figure:
    fig = Figure(figsize=(11, 4.2), facecolor=SURFACE)
    loss_ax, accuracy_ax = fig.subplots(1, 2)
    style(loss_ax, "Cross-entropy after training", "λ (log scale)")
    loss_ax.set_xscale("log")
    loss_ax.plot(LAMBDAS, result["devel"][-1], color=SERIES[0], marker="o", label="devel")
    loss_ax.plot(LAMBDAS, result["fit"][-1], color=SERIES[0], linestyle="--", label="fit")
    loss_ax.axhline(result["devel"][0, 0], color=MUTED, linestyle=":", label="zero-shot, devel")
    loss_ax.axvline(best, color=MUTED, linewidth=1)
    loss_ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    style(accuracy_ax, "Devel accuracy after training", "λ (log scale)")
    accuracy_ax.set_xscale("log")
    accuracy_ax.plot(LAMBDAS, devel_accuracy, color=SERIES[1], marker="o")
    accuracy_ax.axvline(best, color=MUTED, linewidth=1)
    accuracy_ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig


def main() -> None:
    device = default_device()
    hidden, fit_mask, fit_answer = load_set("train", device)
    devel_hidden, devel_mask, devel_answer = load_set("devel", device)
    mean, std = (torch.from_numpy(a).to(device) for a in standardiser(hidden.cpu().numpy()))
    fit = ((hidden - mean) / std, fit_mask, fit_answer)
    devel = ((devel_hidden - mean) / std, devel_mask, devel_answer)
    weight = torch.from_numpy(output_rows(CHOICE_CODES)).to(device)
    start = (weight * std, weight @ mean)
    print(
        f"fit {len(fit[0]):,} questions, devel {len(devel[0]):,}, {len(LAMBDAS)} lambdas",
        flush=True,
    )

    writers = run_writers("choice-head")
    result = fit_heads(fit, devel, start, LAMBDAS, writers)
    devel_logits = head_logits(devel[0], result["w"], result["b"])
    devel_accuracy = accuracy(devel_logits, devel_mask, devel_answer).cpu().numpy()
    zero_shot = accuracy(head_logits(devel[0], start[0][None], start[1][None]), *devel[1:])
    print(
        f"zero-shot: devel cross-entropy {result['devel'][0, 0]:.3f}, accuracy {zero_shot.item():.1%}"
    )
    for lam, fit_loss, devel_loss, acc in zip(
        LAMBDAS, result["fit"][-1], result["devel"][-1], devel_accuracy
    ):
        print(f"λ {lam:<8g} fit {fit_loss:.3f}  devel {devel_loss:.3f}  devel accuracy {acc:.1%}")

    best = int(np.argmin(result["devel"][-1]))
    temperature = fit_temperature(devel_logits[best], devel_mask, devel_answer)
    print(f"chosen λ {LAMBDAS[best]:g}; temperature {temperature:.3f}")
    head_weight, head_bias = raw_head(result["w"][best], result["b"][best], mean, std)
    HEAD.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "weight": head_weight.cpu(),
            "bias": head_bias.cpu(),
            "temperature": temperature,
            "lambda": float(LAMBDAS[best]),
        },
        HEAD,
    )
    PLOTS.mkdir(parents=True, exist_ok=True)
    summary = writers["summary"]
    summary.add_figure("training", plot_training(result, PLOTS / "choice_training.png"))
    summary.add_figure(
        "lambda", plot_lambdas(result, devel_accuracy, LAMBDAS[best], PLOTS / "choice_lambda.png")
    )
    settings = {
        "letters": "random" if RANDOM_LETTERS["train"] else "A, B, C",
        "train_questions": len(fit[0]),
        "devel_questions": len(devel[0]),
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "lambdas": f"{LAMBDAS[0]:g} to {LAMBDAS[-1]:g}, {len(LAMBDAS)} values",
        "chosen_lambda": float(LAMBDAS[best]),
        "temperature": temperature,
    }
    metrics = {
        "devel_accuracy": float(devel_accuracy[best]),
        "devel_cross_entropy": float(result["devel"][-1, best]),
        "zero_shot_devel_accuracy": zero_shot.item(),
    }
    log_settings(summary, settings, metrics)
    close(writers)
    print(f"TensorBoard run: {Path(summary.log_dir).parent}  (uv run tensorboard --logdir runs)")


if __name__ == "__main__":
    main()
