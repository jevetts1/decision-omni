"""Blind baseline for the readout: a probe that only hears each clip's first 2 s (milestone 2).

The start of a clip can't tell whether the speaker stops at the end, unless the data has a
shortcut: labels tied to speakers, recordings, loudness or the kind of sentence. So a probe on
the start sets the floor that probes hearing the end have to beat. Only clips of at least 3 s
count, so at least 1 s of audio follows what the start probe hears.

The audio encoder runs alone on the first 2 s, which is one of its attention blocks. Feeding
only those 2 s, rather than the whole clip, also keeps the spectrogram's level floor (set from
the loudest point of the audio it is given) from depending on the rest of the clip. The 50
frames (1280 numbers each) are averaged and saved to data/smart_turn/vectors/<set>_start.npz.

Then the start probe and three probes that hear the end (encoder whole-clip and last-0.5 s
averages, layer 20) are fitted on the same clips, and validation accuracy and AUC are reported
by source.

Run from the repo root with `python -m decision_omni.experiments.turn.start_probe` after
`decision_omni.experiments.turn.extract train`; the plot goes to
artifacts/plots/probe_start_by_source.png.
"""

import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from ...data.smart_turn.sample import SMART_TURN_DIR
from ...model.decision_model import SAMPLING_RATE, DecisionModel, load_audio
from ...tools.metrics import auc
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.vectors import load_vectors
from .baseline import load_manifest
from .extract import VECTORS_DIR, capture_audio, pool
from .probe import split_fit_validation
from .probe_points import best_probe

START_SECONDS = 2
MIN_SECONDS = 3
START_SETS = ["train_sample", "test_sample", "train_human_5", "test_human_5"]


@torch.inference_mode()
def start_vector(model: DecisionModel, captured: dict, waveform: np.ndarray) -> np.ndarray:
    """The audio encoder's frames for the first START_SECONDS alone, averaged: [1280]."""
    features = model.processor.feature_extractor(
        waveform[: START_SECONDS * SAMPLING_RATE],
        sampling_rate=SAMPLING_RATE,
        return_attention_mask=True,
        padding="longest",
        return_tensors="pt",
    )
    model.body.get_audio_features(
        features["input_features"].to(model.device, model.dtype),
        features["attention_mask"].to(model.device),
    )
    return pool(captured["encoder"])[0].cpu().numpy()


def extract_starts(model: DecisionModel, name: str) -> None:
    clips = load_manifest(SMART_TURN_DIR / f"{name}.jsonl")
    captured = capture_audio(model)
    vectors, began = [], time.perf_counter()
    for i, clip in enumerate(clips, 1):
        waveform = load_audio(SMART_TURN_DIR / name / clip["audio"])
        vectors.append(start_vector(model, captured, waveform))
        if i % 1000 == 0:
            ms = (time.perf_counter() - began) / i * 1000
            print(f"  {name} {i}/{len(clips)}  {ms:.0f} ms per clip", flush=True)
    path = VECTORS_DIR / f"{name}_start.npz"
    np.savez(path, ids=np.array([clip["id"] for clip in clips]), start=np.stack(vectors))


def by_source(p: np.ndarray, y: np.ndarray, sources: np.ndarray) -> dict:
    """Accuracy at 0.5 and AUC for all clips, all but midcentury_1, and each source."""
    groups = {"all": np.ones(len(y), bool), "all but midcentury_1": sources != "midcentury_1"}
    groups |= {source: sources == source for source in sorted(set(sources))}
    out = {}
    for name, mask in groups.items():
        rows = [{"p": float(pi), "finished": bool(yi)} for pi, yi in zip(p[mask], y[mask])]
        accuracy = float(np.mean((p[mask] >= 0.5) == y[mask]))
        out[name] = {"n": int(mask.sum()), "accuracy": accuracy, "auc": auc(rows, "p", "finished")}
    return out


def plot_by_source(results: dict, path: Path) -> None:
    """Validation AUC per source (rows) for each probe (dots), with 0.5 marked."""
    probes = list(results)
    groups = list(results[probes[0]])
    fig = Figure(figsize=(8, 4.5), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Validation AUC: hearing only the start against hearing the end", "AUC")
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
    ax.set_yticks(
        range(len(groups)),
        [f"{g} (n={results[probes[0]][g]['n']})" for g in groups],
        fontsize=8,
        color=TEXT,
    )
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    for name in START_SETS:
        if not (VECTORS_DIR / f"{name}_start.npz").exists():
            extract_starts(model, name)
    del model

    clips = load_manifest(SMART_TURN_DIR / "train_sample.jsonl")
    y = np.array([clip["finished"] for clip in clips], dtype=np.float32)
    sources = np.array([clip["source"] for clip in clips])
    long = np.array([clip["seconds"] >= MIN_SECONDS for clip in clips])
    fit, val = split_fit_validation(clips)
    fit, val = fit[long[fit]], val[long[val]]
    print(f"clips of at least {MIN_SECONDS} s: {len(fit)} fit, {len(val)} validation")

    vectors = load_vectors("train_sample", VECTORS_DIR)
    start = np.load(VECTORS_DIR / "train_sample_start.npz")
    assert list(start["ids"]) == [clip["id"] for clip in clips]
    probes = {
        f"first {START_SECONDS} s only": start["start"],
        "encoder, whole clip": vectors["encoder_mean"],
        "encoder, last 0.5 s": vectors["encoder_end"],
        "layer 20": vectors["layers"][:, 19],
    }
    results = {}
    for name, x in probes.items():
        best = best_probe(x, y, fit, val)
        results[name] = by_source(best["p"], y[val], sources[val])
        print(f"{name} (λ {best['lam']:g})")
        for group, r in results[name].items():
            print(f"  {group:<24}n={r['n']:<5}accuracy {r['accuracy']:.1%}  AUC {r['auc']:.3f}")
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_by_source(results, PLOTS / "probe_start_by_source.png")


if __name__ == "__main__":
    main()
