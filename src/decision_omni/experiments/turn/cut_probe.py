"""Probes on the cut-off pilot, and whether they carry over to natural speech (milestone 2).

The pilot (data/smart_turn/cut.py) pairs each finished recording with a cut-off copy. The split
keeps both versions of a recording on the same side, so a probe can't match a cut clip to its
whole version. Both clips of a pair start with the same audio, so a start-only probe sits at
0.5 by construction; the floors to beat are length alone (a cut clip is always shorter) and the
zero-shot head.

Then the transfer test: probes fitted on the pilot only, scored on every human_5 train clip,
whose unfinished clips are natural, next to probes fitted and scored on human_5 itself (with its
own stratified split).

Run from the repo root with `python -m decision_omni.experiments.turn.cut_probe` after
`decision_omni.data.smart_turn.cut`; it extracts the pilot's vectors first if they're missing.
The plot goes to artifacts/plots/probe_cut_pilot.png.
"""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ...data.smart_turn.sample import SEED, SMART_TURN_DIR
from ...model.decision_model import DecisionModel
from ...tools.metrics import auc
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.vectors import load_vectors, standardiser
from .baseline import load_manifest
from .extract import VECTORS_DIR, extract
from .probe import fit_probe, split_fit_validation
from .probe_points import best_probe

PILOT = "cut_pilot"
VALIDATION_PAIRS = 200
POINTS = {  # each takes a set's vectors and clips and gives one row of features per clip
    "length only": lambda v, clips: np.array([[clip["seconds"]] for clip in clips]),
    "encoder, last 0.5 s": lambda v, clips: v["encoder_end"],
    "encoder, whole clip": lambda v, clips: v["encoder_mean"],
    "layer 20": lambda v, clips: v["layers"][:, 19],
    "layer 36": lambda v, clips: v["layers"][:, 35],
}
PLOTTED = ["length only", "zero-shot head", "encoder, last 0.5 s", "layer 20"]


def split_pairs(clips: list[dict], n_validation: int = VALIDATION_PAIRS):
    """Fit and validation indices, with both clips of a recording on the same side."""
    recordings = defaultdict(set)
    for clip in clips:
        recordings[clip["source"]].add(clip["recording"])
    total = sum(len(r) for r in recordings.values())
    rng = random.Random(SEED)
    validation = {
        recording
        for source in sorted(recordings)
        for recording in rng.sample(
            sorted(recordings[source]), round(n_validation * len(recordings[source]) / total)
        )
    }
    in_validation = np.array([clip["recording"] in validation for clip in clips])
    return np.flatnonzero(~in_validation), np.flatnonzero(in_validation)


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    rows = [{"p": float(pi), "finished": bool(yi)} for pi, yi in zip(p, y)]
    return {"accuracy": float(np.mean((p >= 0.5) == y)), "auc": auc(rows, "p", "finished")}


def by_cut(p: np.ndarray, clips: list[dict]) -> dict:
    """Scores for all pairs, pairs cut at a pause, and pairs cut inside speech."""
    y = np.array([clip["finished"] for clip in clips])
    kind = {clip["recording"]: clip["cut"] for clip in clips if clip["cut"] != "none"}
    pair_kind = np.array([kind[clip["recording"]] for clip in clips])
    groups = {"all": np.ones(len(clips), bool)}
    groups |= {"cut at a pause": pair_kind == "pause", "cut inside speech": pair_kind == "speech"}
    return {
        name: {"n": int(m.sum()), **scores(p[m], y[m])} for name, m in groups.items() if m.any()
    }


def fitted(x_fit, y_fit, lam, clip_weights=None):
    """Standardiser and probe fitted on all of x_fit at one lambda: a function giving P(finished)."""
    mean, std = standardiser(x_fit)
    z = (x_fit - mean) / std
    run = fit_probe(z, y_fit, [lam], z, y_fit, clip_weights=clip_weights)
    w, b = run["w"][0], run["b"][0]
    return lambda x: 1 / (1 + np.exp(-(((x - mean) / std) @ w + b)))


def plot_pilot(results: dict, path: Path) -> None:
    probes = list(results)
    groups = list(results[probes[0]])
    fig = Figure(figsize=(8, 3.6), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Cut-off pilot, validation AUC", "AUC")
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    for colour, probe in zip(SERIES + ["#eda100"], probes):
        ax.plot(
            [results[probe][g]["auc"] for g in groups],
            range(len(groups)),
            linestyle="none",
            marker="o",
            markersize=7,
            color=colour,
            label=probe,
        )
    labels = [f"{g} ({results[probes[0]][g]['n'] // 2} pairs)" for g in groups]
    ax.set_yticks(range(len(groups)), labels, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    if not (VECTORS_DIR / PILOT).exists():
        extract(DecisionModel.load("models/Qwen2.5-Omni-3B"), PILOT)
    clips = load_manifest(SMART_TURN_DIR / f"{PILOT}.jsonl")
    vectors = load_vectors(PILOT, VECTORS_DIR)
    y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
    fit, val = split_pairs(clips)
    val_clips = [clips[i] for i in val]
    print(f"pilot: {len(fit) // 2} fit pairs, {len(val) // 2} validation pairs")

    shown = {"zero-shot head": {"p": vectors["p_finished"][val], "lam": None}}
    shown |= {name: best_probe(get(vectors, clips), y, fit, val) for name, get in POINTS.items()}
    results = {}
    for name, probe in shown.items():
        results[name] = by_cut(probe["p"], val_clips)
        cells = "   ".join(
            f"{g} {r['accuracy']:.1%} / {r['auc']:.3f}" for g, r in results[name].items()
        )
        print(f"  {name:<22}{cells}")

    print("\ntransfer to natural speech: every human_5 train clip (accuracy / AUC)")
    natural = load_manifest(SMART_TURN_DIR / "train_human_5.jsonl")
    natural_vectors = load_vectors("train_human_5", VECTORS_DIR)
    y_natural = np.array([clip["finished"] for clip in natural], dtype=np.float32)
    own_fit, own_val = split_fit_validation(natural, n_validation=len(natural) // 5)
    zero = scores(natural_vectors["p_finished"], y_natural)
    print(f"  {'zero-shot head':<22}{zero['accuracy']:.1%} / {zero['auc']:.3f}")
    for name, get in POINTS.items():
        lam = shown[name]["lam"]
        p = fitted(get(vectors, clips), y, lam)(get(natural_vectors, natural))
        own = best_probe(get(natural_vectors, natural), y_natural, own_fit, own_val)
        transfer, reference = scores(p, y_natural), scores(own["p"], y_natural[own_val])
        print(
            f"  {name:<22}trained on the pilot: {transfer['accuracy']:.1%} / {transfer['auc']:.3f}"
            f"   trained on human_5: {reference['accuracy']:.1%} / {reference['auc']:.3f}",
            flush=True,
        )
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_pilot({k: v for k, v in results.items() if k in PLOTTED}, PLOTS / "probe_cut_pilot.png")


if __name__ == "__main__":
    main()
