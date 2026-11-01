"""Linear readouts at every saved point, to see where "finished" becomes readable (milestone 2).

The same procedure as experiments/turn/probe.py at each of 40 points: the four audio averages
(encoder and projection, whole clip and last 0.5 s) and the last position after each of the 36
language-model layers. At each point the features are standardised on the fit clips, a probe is
fitted for every lambda, and the lambda with the lowest validation cross-entropy is kept.

Run from the repo root with `python -m decision_omni.experiments.turn.probe_points`; results go to
artifacts/probe_points.json and the plot to artifacts/plots/probe_by_point.png.
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ...data.smart_turn.sample import SMART_TURN_DIR
from ...tools.metrics import auc
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.vectors import load_vectors, standardiser
from .baseline import load_manifest
from .extract import VECTORS_DIR
from .probe import LAMBDAS, fit_probe, scores, split_fit_validation

OUT = Path("artifacts/probe_points.json")
AUDIO_POINTS = {
    "encoder_mean": "encoder, clip",
    "encoder_end": "encoder, last 0.5 s",
    "projected_mean": "projection, clip",
    "projected_end": "projection, last 0.5 s",
}


def points(vectors: dict) -> dict[str, np.ndarray]:
    """The four audio averages, then the last position after each layer, in network order."""
    named = {name: vectors[name] for name in AUDIO_POINTS}
    for layer in range(vectors["layers"].shape[1]):
        named[f"layer {layer + 1}"] = vectors["layers"][:, layer]
    return named


def best_probe(x, y, fit, val, clip_weights=None) -> dict:
    """Standardise on the fit clips, fit every lambda, keep the lowest validation loss.

    clip_weights, if given, weight the fit clips' losses (see tools.weights.length_weights).

    Returns the lambda, the validation loss and scores, and the weights and bias on the
    standardised inputs.
    """
    mean, std = standardiser(x[fit])
    z = (x - mean) / std
    weights = None if clip_weights is None else clip_weights[fit]
    run = fit_probe(z[fit], y[fit], LAMBDAS, z[val], y[val], clip_weights=weights)
    i = int(np.argmin(run["validation"][-1]))
    return {
        "lam": float(LAMBDAS[i]),
        "validation_loss": float(run["validation"][-1, i]),
        **scores(z[val], y[val], run["w"][i], run["b"][i]),
        "p": 1 / (1 + np.exp(-(z[val] @ run["w"][i] + run["b"][i]))),
    }


def plot_points(results: list[dict], zero_shot: dict, path: Path) -> None:
    """Validation accuracy and AUC at each point, with the zero-shot head for reference."""
    audio = [r for r in results if r["point"] in AUDIO_POINTS]
    layers = [r for r in results if r["point"] not in AUDIO_POINTS]
    audio_x = list(range(len(audio)))
    layer_x = [len(audio) + 1 + i for i in range(len(layers))]  # a gap after the audio points
    fig = Figure(figsize=(11, 6.5), facecolor=SURFACE)
    axes = fig.subplots(2, 1, sharex=True)
    for ax, key, title in [
        (axes[0], "accuracy", "Validation accuracy at 0.5"),
        (axes[1], "auc", "Validation AUC"),
    ]:
        style(ax, title, "")
        ax.axhline(zero_shot[key], color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(
            "zero-shot head, last layer",
            (layer_x[0], zero_shot[key]),
            color=MUTED,
            fontsize=8,
            va="bottom",
        )
        ax.plot(
            audio_x,
            [r[key] for r in audio],
            linestyle="none",
            marker="o",
            markersize=7,
            color=SERIES[1],
            label="audio averages",
        )
        ax.plot(
            layer_x,
            [r[key] for r in layers],
            color=SERIES[0],
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label="language model, last position",
        )
        ax.set_ylim(0.5, 1.0)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="center right")
    shown_layers = [0, 4, 9, 14, 19, 24, 29, 35]
    axes[1].set_xticks(
        audio_x + [layer_x[i] for i in shown_layers],
        list(AUDIO_POINTS.values()) + [f"layer {i + 1}" for i in shown_layers],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    clips = load_manifest(SMART_TURN_DIR / "train_sample.jsonl")
    y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
    vectors = load_vectors("train_sample", VECTORS_DIR)
    fit, val = split_fit_validation(clips)
    p = vectors["p_finished"][val]
    rows = [{"p": float(pi), "finished": bool(yi)} for pi, yi in zip(p, y[val])]
    zero_shot = {
        "accuracy": float(np.mean((p >= 0.5) == y[val])),
        "auc": auc(rows, "p", "finished"),
    }
    print(f"zero-shot head: accuracy {zero_shot['accuracy']:.1%}, AUC {zero_shot['auc']:.3f}")

    results = []
    for name, x in points(vectors).items():
        best = best_probe(x, y, fit, val)
        best.pop("p")
        results.append({"point": name, **best})
        r = results[-1]
        print(
            f"  {name:<16}λ {r['lam']:<8.0e}validation loss {r['validation_loss']:.3f}"
            f"  accuracy {r['accuracy']:.1%}  AUC {r['auc']:.3f}",
            flush=True,
        )
    OUT.write_text(json.dumps({"zero_shot": zero_shot, "points": results}, indent=1))
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_points(results, zero_shot, PLOTS / "probe_by_point.png")


if __name__ == "__main__":
    main()
