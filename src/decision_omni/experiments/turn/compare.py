"""The final "finished?" comparison for milestone 2: probes from each training set against Smart Turn.

Training sets (lambda chosen on each set's own validation split, then refitted on the whole set):
- the Smart Turn train sample (all sources);
- every cut-off train pair (cut_train), split by recording and weighted so both labels have the
  same length distribution;
- only the cut-off train pairs cut at a pause (no cuts inside speech, whose loud ending gives
  them away);
- the Smart Turn train sample together with the cut-off pause pairs.
Evaluation sets, none used for fitting or choosing: the cut-off test pairs (cut at a pause, also
scored within five length bins; cut inside speech), every human_5 test clip, and our takes
(trimmed and as recorded, plus the "more coming" takes alone). Smart Turn v3.2's scores come
from artifacts/smart_turn/ (experiments/turn/smart_turn.py).

Run from the repo root with `python -m decision_omni.experiments.turn.compare` once cut_train and
cut_test are extracted; the table goes to artifacts/turn_eval.json and the plot to
artifacts/plots/turn_eval.png.
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ...data.own.prompts import OWN_DIR
from ...data.smart_turn.sample import SMART_TURN_DIR
from ...tools.metrics import auc
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.weights import length_weights
from .baseline import load_manifest
from .cut_probe import fitted, scores, split_pairs
from .own_eval import POINTS, load_points
from .probe import split_fit_validation
from .probe_points import best_probe

OUT = Path("artifacts/turn_eval.json")
PLOTTED_POINT = "encoder, last 0.5 s"


def labels(clips: list[dict]) -> np.ndarray:
    return np.array([clip["finished"] for clip in clips], dtype=np.float32)


def auc_within_length(p: np.ndarray, clips: list[dict], bins: int = 5) -> float:
    """Mean AUC inside equal-count length bins, so length can't help."""
    seconds = np.array([clip["seconds"] for clip in clips])
    y = labels(clips)
    edges = np.quantile(seconds, np.linspace(0, 1, bins + 1))
    band = np.clip(np.searchsorted(edges, seconds, side="right") - 1, 0, bins - 1)
    values = []
    for b in range(bins):
        m = band == b
        if len(set(y[m])) == 2:
            values.append(
                auc([{"p": float(pi), "f": bool(yi)} for pi, yi in zip(p[m], y[m])], "p", "f")
            )
    return float(np.mean(values))


def pause_pairs(clips: list[dict]) -> np.ndarray:
    """Indices of the clips whose pair was cut at a pause."""
    pause = {clip["recording"] for clip in clips if clip["cut"] == "pause"}
    return np.array([i for i, clip in enumerate(clips) if clip["recording"] in pause])


def training_sets() -> dict:
    """Name -> (features at each point, labels, fit indices, validation indices, clip weights)."""
    sample = load_manifest(SMART_TURN_DIR / "train_sample.jsonl")
    sample_points = load_points("train_sample")
    s_fit, s_val = split_fit_validation(sample, n_validation=len(sample) // 5)

    cut = load_manifest(SMART_TURN_DIR / "cut_train.jsonl")
    cut_points = load_points("cut_train")
    c_fit, c_val = split_pairs(cut, n_validation=len(cut) // 10)
    cut_weights = length_weights(np.array([c["seconds"] for c in cut]), labels(cut))
    pause = pause_pairs(cut)
    in_pause = np.isin(np.arange(len(cut)), pause)

    def subset(idx, fit, val):
        """Re-index a subset's fit and validation indices."""
        position = {old: new for new, old in enumerate(idx)}
        return (
            np.array([position[i] for i in fit if i in position]),
            np.array([position[i] for i in val if i in position]),
        )

    sets = {
        "Smart Turn sample": (sample_points, labels(sample), s_fit, s_val, None),
        "cut-off pairs": (cut_points, labels(cut), c_fit, c_val, cut_weights),
    }
    p_fit, p_val = subset(pause, c_fit[in_pause[c_fit]], c_val[in_pause[c_val]])
    pause_points = {k: v[pause] for k, v in cut_points.items()}
    sets["cut-off pause pairs"] = (
        pause_points,
        labels(cut)[pause],
        p_fit,
        p_val,
        length_weights(np.array([cut[i]["seconds"] for i in pause]), labels(cut)[pause]),
    )
    offset = len(sample)
    mixed_points = {k: np.concatenate([sample_points[k], pause_points[k]]) for k in sample_points}
    sets["Smart Turn sample + cut-off pauses"] = (
        mixed_points,
        np.concatenate([labels(sample), labels(cut)[pause]]),
        np.concatenate([s_fit, p_fit + offset]),
        np.concatenate([s_val, p_val + offset]),
        np.concatenate([np.ones(len(sample)), sets["cut-off pause pairs"][4]]),
    )
    return sets


def evaluation_sets() -> dict:
    """Name -> (clips, vectors at each point, Smart Turn's P(complete) per clip)."""

    def smart_turn(name: str) -> np.ndarray:
        with open(f"artifacts/smart_turn/{name}.jsonl") as f:
            return np.array([json.loads(line)["p"] for line in f])

    out = {}
    cut = load_manifest(SMART_TURN_DIR / "cut_test.jsonl")
    cut_points, cut_st = load_points("cut_test"), smart_turn("cut_test")
    for name, idx in [("cut-off test, pause", pause_pairs(cut))]:
        out[name] = ([cut[i] for i in idx], {k: v[idx] for k, v in cut_points.items()}, cut_st[idx])
    speech = np.setdiff1d(np.arange(len(cut)), pause_pairs(cut))
    out["cut-off test, inside speech"] = (
        [cut[i] for i in speech],
        {k: v[speech] for k, v in cut_points.items()},
        cut_st[speech],
    )
    h5 = load_manifest(SMART_TURN_DIR / "test_human_5.jsonl")
    out["human_5 test"] = (h5, load_points("test_human_5"), smart_turn("test_human_5"))
    paused = load_manifest(OWN_DIR / "paused.jsonl")
    out["your takes, cut at your pause"] = (
        paused,
        load_points("paused", OWN_DIR / "vectors"),
        smart_turn("paused"),
    )
    for name in ["trimmed", "recordings"]:
        clips = load_manifest(OWN_DIR / f"{name}.jsonl")
        label = "your takes, trimmed" if name == "trimmed" else "your takes, as recorded"
        out[label] = (clips, load_points(name, OWN_DIR / "vectors"), smart_turn(name))
    return out


def score(p: np.ndarray, clips: list[dict], name: str) -> dict:
    y = labels(clips)
    result = scores(p, y)
    if name in ("cut-off test, pause", "your takes, cut at your pause"):
        result["auc_within_length"] = auc_within_length(p, clips)
    more = np.array([clip.get("way") == "more coming" for clip in clips])
    if more.any():
        result["more_coming"] = float(np.mean((p[more] >= 0.5) == y[more]))
    return result


def line(name: str, r: dict) -> str:
    text = f"{r['accuracy']:6.1%} / {r['auc']:.3f}"
    if "auc_within_length" in r:
        text += f" (within length {r['auc_within_length']:.3f})"
    if "more_coming" in r:
        text += f" (more coming {r['more_coming']:.0%})"
    return text


def plot(results: dict, path: Path) -> None:
    """AUC on each evaluation set (rows) at PLOTTED_POINT, for each training set and Smart Turn."""
    evals = list(results["Smart Turn v3.2"])
    shown = ["Smart Turn v3.2", "Smart Turn sample", "cut-off pause pairs"]
    shown.append("Smart Turn sample + cut-off pauses")
    fig = Figure(figsize=(8.5, 4.2), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, f"AUC: Smart Turn against probes on the {PLOTTED_POINT} average", "AUC")
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    for colour, name in zip(SERIES + ["#eda100"], shown):
        values = [
            results[name][e]["auc"]
            if name == "Smart Turn v3.2"
            else results[name][PLOTTED_POINT][e]["auc"]
            for e in evals
        ]
        label = name if name == "Smart Turn v3.2" else f"probe trained on {name}"
        ax.plot(
            values,
            range(len(evals)),
            linestyle="none",
            marker="o",
            markersize=7,
            color=colour,
            label=label,
        )
    ax.set_yticks(range(len(evals)), evals, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    evals = evaluation_sets()
    results = {"Smart Turn v3.2": {}}
    print("Smart Turn v3.2 (accuracy / AUC)")
    for name, (clips, _, p) in evals.items():
        results["Smart Turn v3.2"][name] = score(p, clips, name)
        print(f"  {name:<30}{line(name, results['Smart Turn v3.2'][name])}")
    for train_name, (points, y, fit, val, weights) in training_sets().items():
        results[train_name] = {}
        print(f"\nprobes trained on {train_name} ({len(y)} clips)", flush=True)
        for point in POINTS:
            lam = best_probe(points[point], y, fit, val, weights)["lam"]
            probe = fitted(points[point], y, lam, weights)
            results[train_name][point] = {
                name: score(probe(vectors[point]), clips, name)
                for name, (clips, vectors, _) in evals.items()
            }
            print(f"  {point} (λ {lam:g})")
            for name, r in results[train_name][point].items():
                print(f"    {name:<28}{line(name, r)}", flush=True)
    OUT.write_text(json.dumps(results, indent=1))
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot(results, PLOTS / "turn_eval.png")


if __name__ == "__main__":
    main()
