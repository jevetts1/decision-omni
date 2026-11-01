"""Our own recordings as the benchmark for "finished?" (milestone 2).

Probes at three points are trained on each training set, with lambda chosen on that set's own
validation split and the probe then refitted on the whole set:
- cut-off clips (cut_train once extracted, otherwise the pilot), split by recording and weighted
  so both labels have the same length distribution;
- every human_5 train clip;
- the Smart Turn train sample, all sources.
Each is scored on our takes as recorded and trimmed to 0.3 s after the last word, next to the
zero-shot head. Nothing from our recordings is used to fit or choose anything.

Run from the repo root with `python -m decision_omni.experiments.turn.own_eval` after
`decision_omni.data.own.manifest` and extracting both sets (`extract recordings data/own`,
`extract trimmed data/own`). The plot goes to artifacts/plots/own_benchmark.png.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ...data.own.prompts import OWN_DIR
from ...data.smart_turn.sample import SMART_TURN_DIR
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.weights import length_weights
from .baseline import load_manifest
from .cut_probe import fitted, scores, split_pairs
from .extract import VECTORS_DIR
from .probe import split_fit_validation
from .probe_points import best_probe

POINTS = {
    "encoder, last 0.5 s": lambda chunk: chunk["encoder_end"],
    "layer 20": lambda chunk: chunk["layers"][:, 19],
    "layer 36": lambda chunk: chunk["layers"][:, 35],
}


def load_points(name: str, root: Path = VECTORS_DIR) -> dict[str, np.ndarray]:
    """Only the vectors at POINTS, plus the zero-shot answer, read one chunk at a time.

    Loading every layer of cut_train at once would take about 11 GB.
    """
    parts = defaultdict(list)
    for path in sorted((root / name).glob("?????.npz")):
        chunk = np.load(path)
        for point, get in POINTS.items():
            parts[point].append(get(chunk))
        parts["p_finished"].append(chunk["p_finished"])
    return {key: np.concatenate(values) for key, values in parts.items()}


def cut_set() -> str:
    """cut_train if every clip has its vectors, otherwise the pilot."""
    manifest = SMART_TURN_DIR / "cut_train.jsonl"
    chunks = list((VECTORS_DIR / "cut_train").glob("?????.npz"))
    if manifest.exists() and len(chunks) * 1000 >= len(manifest.read_text().splitlines()):
        return "cut_train"
    return "cut_pilot"


def training_sets() -> dict:
    """Name -> (clips, vectors at POINTS, fit indices, validation indices, clip weights)."""
    sets = {}
    cut = cut_set()
    clips = load_manifest(SMART_TURN_DIR / f"{cut}.jsonl")
    y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
    seconds = np.array([clip["seconds"] for clip in clips])
    sets[f"cut-off clips ({cut})"] = (clips, load_points(cut), *split_pairs(clips))
    sets[f"cut-off clips ({cut})"] += (length_weights(seconds, y),)
    for label, name in [("human_5", "train_human_5"), ("Smart Turn sample", "train_sample")]:
        clips = load_manifest(SMART_TURN_DIR / f"{name}.jsonl")
        fit, val = split_fit_validation(clips, n_validation=len(clips) // 5)
        sets[label] = (clips, load_points(name), fit, val, None)
    return sets


def by_way(p: np.ndarray, clips: list[dict]) -> dict[str, float]:
    """Accuracy at 0.5 for each way of saying it (each way has one label)."""
    ways = defaultdict(list)
    for pi, clip in zip(p, clips):
        ways[clip["way"]].append((pi >= 0.5) == clip["finished"])
    return {way: float(np.mean(hits)) for way, hits in ways.items()}


def plot_own(results: dict, zero_shot: float, path: Path) -> None:
    """AUC on the trimmed takes for each training set (rows) and point (dots)."""
    sets = list(results)
    fig = Figure(figsize=(8, 3.6), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Our recordings (trimmed): AUC of probes trained elsewhere", "AUC")
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    ax.axvline(zero_shot, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(
        f"zero-shot {zero_shot:.2f}",
        (zero_shot, 1),
        xycoords=("data", "axes fraction"),
        xytext=(-4, -2),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
        ha="right",
        va="top",
    )
    for colour, point in zip(SERIES, POINTS):
        ax.plot(
            [results[s][point]["trimmed"]["auc"] for s in sets],
            range(len(sets)),
            linestyle="none",
            marker="o",
            markersize=7,
            color=colour,
            label=point,
        )
    ax.set_yticks(range(len(sets)), [f"trained on {s}" for s in sets], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="center left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    own = {name: load_manifest(OWN_DIR / f"{name}.jsonl") for name in ["recordings", "trimmed"]}
    own_points = {name: load_points(name, OWN_DIR / "vectors") for name in own}
    y_own = np.array([clip["finished"] for clip in own["recordings"]])
    for name in own:
        zero = scores(own_points[name]["p_finished"], y_own)
        print(f"zero-shot head, {name}: {zero['accuracy']:.1%} / AUC {zero['auc']:.3f}")
    print("\nprobes (accuracy / AUC): as recorded, trimmed")
    results = {}
    for label, (clips, points, fit, val, weights) in training_sets().items():
        y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
        results[label] = {}
        for point in POINTS:
            lam = best_probe(points[point], y, fit, val, weights)["lam"]
            probe = fitted(points[point], y, lam, weights)
            results[label][point] = {
                name: {**scores(probe(own_points[name][point]), y_own)} for name in own
            }
            ways = by_way(probe(own_points["trimmed"][point]), own["trimmed"])
            r = results[label][point]
            print(
                f"  {label:<30}{point:<22}"
                f"{r['recordings']['accuracy']:6.1%} / {r['recordings']['auc']:.3f}   "
                f"{r['trimmed']['accuracy']:6.1%} / {r['trimmed']['auc']:.3f}   "
                + "  ".join(f"{way} {acc:.0%}" for way, acc in sorted(ways.items())),
                flush=True,
            )
    zero_trimmed = scores(own_points["trimmed"]["p_finished"], y_own)["auc"]
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_own(results, zero_trimmed, PLOTS / "own_benchmark.png")


if __name__ == "__main__":
    main()
