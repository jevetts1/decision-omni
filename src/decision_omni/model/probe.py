"""Linear readout ("probe") for Smart Turn "finished?" on the saved vectors (milestone 2).

Splits the train sample into fit and validation clips (the same share of each source and label),
standardises each feature with the fit clips' mean and spread, and fits logistic regression by
full-batch gradient descent: mean cross-entropy + lambda * |w|^2, intercept not penalised. Each
lambda is also fitted with scikit-learn's L-BFGS solver as an independent check.

This first version reads the last layer, the vector the zero-shot head reads, so a run can also
start from the head itself: step 0 is then the zero-shot answer.

Run from the repo root with `python -m decision_omni.model.probe` after
`decision_omni.model.extract train`; plots go to artifacts/plots/.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

from ..data.smart_turn.sample import SMART_TURN_DIR
from .decision_model import single_token_ids
from .evaluate_smart_turn import load_manifest
from .extract import load_vectors
from .metrics import auc
from .prompts import NOUL_CODES

MODEL_DIR = Path("models/Qwen2.5-Omni-3B")
PLOTS = Path("artifacts/plots")
VALIDATION_SIZE = 2000
SEED = 0
LAMBDAS = np.logspace(-5, 0, 11)  # half-decade steps from 0.00001 to 1
STEPS = 2000  # full batch, so every step is one pass over the fit clips
LEARNING_RATE = 0.01
SHOWN = [0, 4, 8]  # positions in LAMBDAS (0.00001, 0.001, 0.1) whose training curves are drawn

# Colours from the dataviz skill's reference palette (light mode)
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def split_fit_validation(clips: list[dict], n_validation: int = VALIDATION_SIZE):
    """Indices of the fit and validation clips, with the same share of each source and label."""
    groups = defaultdict(list)
    for i, clip in enumerate(clips):
        groups[clip["source"], clip["finished"]].append(i)
    rng = random.Random(SEED)
    fraction = n_validation / len(clips)
    validation = {
        i
        for key in sorted(groups)
        for i in rng.sample(groups[key], round(fraction * len(groups[key])))
    }
    fit = [i for i in range(len(clips)) if i not in validation]
    return np.array(fit), np.array(sorted(validation))


def standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each feature's mean and spread on these clips; a constant feature keeps a spread of 1."""
    mean, std = x.mean(0), x.std(0)
    return mean, np.where(std > 0, std, 1)


def output_rows(codes: list[str], model_dir: Path = MODEL_DIR) -> np.ndarray:
    """The output layer's rows for these single-token codes, read from the weights file without
    loading the model: [len(codes), hidden]. They are the untrained head's weights."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ids = single_token_ids(tokenizer, codes)
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(name for name in weight_map if name.endswith("lm_head.weight"))
    with safe_open(model_dir / weight_map[key], framework="pt") as f:
        return f.get_slice(key)[ids].float().numpy()


def noul_direction(model_dir: Path = MODEL_DIR) -> np.ndarray:
    """w_Yes - w_No from the output layer: the zero-shot head's logit is this dotted with h."""
    rows = output_rows(NOUL_CODES, model_dir)
    return rows[0] - rows[1]


def head_start(direction: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """The zero-shot head as weights and bias on standardised inputs.

    The head's logit is d . h, and h = mean + std * z, so d . h = (d * std) . z + d . mean.
    """
    return direction * std, float(direction @ mean)


def mean_cross_entropy(x, y, w, b, clip_weights=None):
    """[n, d] inputs, [k, d] weights -> each of the k probes' mean cross-entropy, [k].

    With clip_weights [n], each clip's loss counts in proportion to its weight.
    """
    logits = x @ w.T + b
    targets = y[:, None].expand_as(logits)
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if clip_weights is None:
        return losses.mean(0)
    return (losses * clip_weights[:, None]).sum(0) / clip_weights.sum()


def length_weights(seconds: np.ndarray, y: np.ndarray, bins: int = 10, cap: float = 10):
    """Clip weights that give both labels the same total weight within each length band.

    The bands hold equal numbers of clips. A clip's weight is (clips in its band / 2) / (clips
    with its label in its band), capped so a few clips can't dominate.
    """
    edges = np.quantile(seconds, np.linspace(0, 1, bins + 1))
    band = np.clip(np.searchsorted(edges, seconds, side="right") - 1, 0, bins - 1)
    weights = np.ones(len(y))
    for b in range(bins):
        in_band = band == b
        for label in (0, 1):
            mask = in_band & (y == label)
            if mask.any():
                weights[mask] = in_band.sum() / 2 / mask.sum()
    return np.minimum(weights, cap)


def fit_probe(
    x, y, lams, x_val, y_val, start=None, steps=STEPS, lr=LEARNING_RATE, clip_weights=None
) -> dict:
    """One logistic regression per lambda by full-batch Adam, from zero or from `start`.

    The probes are fitted side by side as rows of one weight matrix. Each lambda's loss only
    depends on its own row and Adam steps each weight by its own gradient, so adding the losses
    up fits them independently. The learning rate decays to zero along a cosine by the last
    step, so each fit settles on its minimum instead of overshooting it when gradients get small.

    Returns weights [k, d], biases [k], and the cross-entropy (without the penalty) on the fit
    and validation clips before every step and after the last, [steps + 1, k].
    """
    x, y, x_val, y_val = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y, x_val, y_val))
    if clip_weights is not None:
        clip_weights = torch.as_tensor(clip_weights, dtype=torch.float32)
    lams = torch.as_tensor(lams, dtype=torch.float32)
    w = torch.zeros(len(lams), x.shape[1])
    b = torch.zeros(len(lams))
    if start is not None:
        w[:], b[:] = torch.as_tensor(start[0], dtype=torch.float32), float(start[1])
    w.requires_grad_()
    b.requires_grad_()
    optimiser = torch.optim.Adam([w, b], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    history = {"train": [], "validation": []}
    for step in range(steps + 1):
        loss = mean_cross_entropy(x, y, w, b, clip_weights)
        with torch.no_grad():
            history["train"].append(loss.tolist())
            history["validation"].append(mean_cross_entropy(x_val, y_val, w, b).tolist())
        if step == steps:
            break
        optimiser.zero_grad()
        (loss + lams * w.pow(2).sum(1)).sum().backward()
        optimiser.step()
        schedule.step()
    return {
        "w": w.detach().numpy(),
        "b": b.detach().numpy(),
        **{name: np.array(values) for name, values in history.items()},
    }


def sklearn_probe(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """The same fit by L-BFGS. Its C * sum(loss) + |w|^2 / 2 has our minimum at C = 1/(2 lam n)."""
    model = LogisticRegression(C=1 / (2 * lam * len(y)), max_iter=10_000, tol=1e-8)
    model.fit(x, y)
    return model.coef_[0], float(model.intercept_[0])


def cross_entropy(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    logits = torch.as_tensor(x @ w + b, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logits, torch.as_tensor(y)).item()


def scores(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> dict:
    """Accuracy at 0.5 and AUC, as in the baseline table."""
    p = 1 / (1 + np.exp(-(x @ w + b)))
    rows = [{"p": float(pi), "finished": bool(yi)} for pi, yi in zip(p, y)]
    return {"accuracy": float(np.mean((p >= 0.5) == y)), "auc": auc(rows, "p", "finished")}


def summary(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> str:
    s = scores(x, y, w, b)
    return f"accuracy {s['accuracy']:.1%}, AUC {s['auc']:.3f}"


def style(ax, title: str, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(side == "bottom")
    ax.spines["bottom"].set_color(GRID)


def plot_training(runs: dict, path: Path) -> None:
    """Fit and validation loss per step, from zero and from the zero-shot head, for a few lambdas."""
    fig = Figure(figsize=(11, 4.2), facecolor=SURFACE)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (start, title) in zip(
        axes, [("zero", "Started from zero"), ("head", "Started from the zero-shot head")]
    ):
        style(ax, title, "step (one pass over the 8,000 fit clips; log scale after 1)")
        ax.set_xscale("symlog", linthresh=1)
        ax.axhline(np.log(2), color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(
            "always 0.5", (STEPS, np.log(2)), color=MUTED, fontsize=8, ha="right", va="bottom"
        )
        for colour, i in zip(SERIES, SHOWN):
            run, lam = runs[start], LAMBDAS[i]
            ax.plot(
                run["validation"][:, i],
                color=colour,
                linewidth=1.5,
                label=f"λ = {lam:g}, validation",
            )
            ax.plot(
                run["train"][:, i],
                color=colour,
                linewidth=1.5,
                linestyle="--",
                label=f"λ = {lam:g}, fit",
            )
    axes[0].set_ylabel("cross-entropy (lower is better)", color=MUTED)
    axes[0].set_ylim(0, 0.75)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def plot_lambdas(results: list[dict], best: float, path: Path) -> None:
    """Final fit and validation loss against lambda, with scikit-learn's validation loss."""
    fig = Figure(figsize=(7, 4.2), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Choosing λ on the 1,999 validation clips (last layer)", "λ (penalty strength)")
    lams = [r["lam"] for r in results]
    ax.plot(
        lams,
        [r["train"] for r in results],
        color=SERIES[0],
        linewidth=1.5,
        linestyle="--",
        marker="o",
        markersize=4,
        label="fit clips",
    )
    ax.plot(
        lams,
        [r["validation"] for r in results],
        color=SERIES[0],
        linewidth=1.5,
        marker="o",
        markersize=4,
        label="validation clips",
    )
    ax.plot(
        lams,
        [r["sklearn_validation"] for r in results],
        linestyle="none",
        marker="o",
        markersize=9,
        markerfacecolor="none",
        markeredgecolor=SERIES[1],
        markeredgewidth=1.5,
        label="validation, scikit-learn L-BFGS",
    )
    ax.axvline(best, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(
        f"chosen λ = {best:g}",
        (best, ax.get_ylim()[1]),
        color=TEXT,
        fontsize=8,
        ha="left",
        va="top",
        xytext=(4, -4),
        textcoords="offset points",
    )
    ax.set_xscale("log")
    ax.set_ylabel("cross-entropy (lower is better)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    clips = load_manifest(SMART_TURN_DIR / "train_sample.jsonl")
    y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
    x = load_vectors("train_sample")["layers"][:, -1]
    fit, val = split_fit_validation(clips)
    mean, std = standardiser(x[fit])
    z = (x - mean) / std
    head = head_start(noul_direction(), mean, std)
    print(f"{len(fit)} fit clips, {len(val)} validation clips")
    print(f"zero-shot head on validation: {summary(z[val], y[val], *head)}")

    runs = {
        "zero": fit_probe(z[fit], y[fit], LAMBDAS, z[val], y[val]),
        "head": fit_probe(z[fit], y[fit], LAMBDAS, z[val], y[val], start=head),
    }
    results = []
    for i, lam in enumerate(LAMBDAS):
        w, b = sklearn_probe(z[fit], y[fit], lam)
        results.append(
            {
                "lam": lam,
                "train": runs["zero"]["train"][-1, i],
                "validation": runs["zero"]["validation"][-1, i],
                "head_validation": runs["head"]["validation"][-1, i],
                "sklearn_validation": cross_entropy(z[val], y[val], w, b),
            }
        )
        r = results[-1]
        print(
            f"  λ {lam:<8.0e} fit {r['train']:.4f}  validation {r['validation']:.4f}"
            f"  (from head {r['head_validation']:.4f}, scikit-learn {r['sklearn_validation']:.4f})",
            flush=True,
        )
    i = int(np.argmin(runs["zero"]["validation"][-1]))
    w, b = runs["zero"]["w"][i], runs["zero"]["b"][i]
    print(f"chosen λ {LAMBDAS[i]:g}: validation {summary(z[val], y[val], w, b)}")

    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_training(runs, PLOTS / "probe_last_layer_training.png")
    plot_lambdas(results, LAMBDAS[i], PLOTS / "probe_last_layer_lambda.png")


if __name__ == "__main__":
    main()
