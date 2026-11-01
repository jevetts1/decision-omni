"""Evaluate the LoRA model from `train_lora.py` (milestone 3).

LoRA changes the body, so the frozen body's cached vectors no longer apply. This runs the LoRA
model over the test sets and saves its vectors to data/slurp/vectors_lora/<set>/ (checked against
`decide()`), which `evaluate.py` then scores beside the frozen-body heads.

It also re-checks "finished?". LoRA was trained on choice questions only, but it changes the
hidden state every head reads. So the untrained noul head is asked "Has the speaker finished their
turn?" on the 1,000 Smart Turn test-sample clips and the user's 210 trimmed takes, and its answers
are compared with the frozen body's, saved with the milestone 2 vectors.

Run from the repo root after `train_lora.py`:
`uv run python -m decision_omni.experiments.choice.evaluate_lora`, then
`uv run python -m decision_omni.experiments.choice.evaluate`. About 10 minutes. The "finished?"
comparison goes to artifacts/lora_finished.json. With `--renamed` or `--regrouped` it evaluates
the run from `train_lora.py` with that flag instead: vectors in data/slurp/vectors_lora_renamed/
or vectors_lora_regrouped/, "finished?" in artifacts/lora_renamed_finished.json or
lora_regrouped_finished.json. A rerun skips the sets already cached.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ...data.own.prompts import OWN_DIR
from ...data.smart_turn.sample import SMART_TURN_DIR
from ...model.decision_model import DecisionModel, load_audio
from ...model.schema import parse_question
from ...tools.metrics import auc, paired_bootstrap
from ...tools.vectors import load_vectors
from ..turn.baseline import FINISHED, load_manifest
from .cache import (
    LORA_REGROUPED_VECTORS_DIR,
    LORA_RENAMED_VECTORS_DIR,
    LORA_VECTORS_DIR,
    cache,
    check,
)
from .train_lora import VERSIONS, load_lora

SETS = [
    *("test", "test_rotated", "test_renamed", "test_kind", "devel_check", "iot", "length_test"),
    *("own", "own_26"),
]
TURN_SETS = [
    ("Smart Turn test sample", SMART_TURN_DIR, "test_sample"),
    ("your takes, trimmed", OWN_DIR, "trimmed"),
]
VECTORS = {
    "": LORA_VECTORS_DIR,
    "_renamed": LORA_RENAMED_VECTORS_DIR,
    "_regrouped": LORA_REGROUPED_VECTORS_DIR,
}  # train_lora.py's file suffix: the run's vectors


@torch.inference_mode()
def p_finished(model: DecisionModel, clips: list[dict], audio_dir: Path) -> np.ndarray:
    """The noul head's P(finished) for each clip, asked as in milestone 2."""
    question = parse_question(FINISHED)
    p = []
    for clip in clips:
        inputs = model.inputs(question, audio=load_audio(audio_dir / clip["audio"]))
        hidden = model.body(**inputs).last_hidden_state[:, -1]
        p.append(model.heads["noul"](hidden).softmax(-1)[0, 0].item())
    return np.array(p)


def auc_difference(labels: np.ndarray, a: np.ndarray, b: np.ndarray):
    """For paired_bootstrap: b's AUC minus a's on the drawn clips."""
    return lambda i: roc_auc_score(labels[i], b[i]) - roc_auc_score(labels[i], a[i])


def finished_scores(p: np.ndarray, clips: list[dict]) -> dict:
    rows = [{"p": float(pi), "finished": clip["finished"]} for pi, clip in zip(p, clips)]
    return {
        "auc": auc(rows, "p", "finished"),
        "accuracy": statistics.fmean((r["p"] >= 0.5) == r["finished"] for r in rows),
        "mean_p_finished": float(p.mean()),
    }


def main(suffix: str) -> None:
    vectors = VECTORS[suffix]
    results_path = Path(f"artifacts/lora{suffix}_finished.json")
    model = load_lora(VERSIONS[suffix] / "best.pt")
    for name in SETS:
        cache(model, name, vectors)
        if name == "test":
            difference = check(model, root=vectors)
            print(f"check against decide(): largest difference {difference:.1e}", flush=True)

    results = {}
    for label, root, name in TURN_SETS:
        clips = load_manifest(root / f"{name}.jsonl")
        frozen = load_vectors(name, root / "vectors")["p_finished"]
        lora = p_finished(model, clips, root / name)
        finished = np.array([clip["finished"] for clip in clips])
        diff, low, high = paired_bootstrap(auc_difference(finished, frozen, lora), len(clips))
        results[label] = {
            "frozen": finished_scores(frozen, clips),
            "lora": finished_scores(lora, clips),
            "median_change": float(np.median(np.abs(lora - frozen))),
            "auc_difference": {"difference": diff, "low": low, "high": high},
        }
        for body in ("frozen", "lora"):
            s = results[label][body]
            print(
                f"{label:24} {body:7} AUC {s['auc']:.3f}  accuracy {s['accuracy']:.1%}  "
                f"mean P(finished) {s['mean_p_finished']:.2f}",
                flush=True,
            )
        print(
            f"{'':24} median change in P(finished) {results[label]['median_change']:.3f}; "
            f"AUC difference {diff:+.3f} [{low:+.3f}, {high:+.3f}]"
        )
    results_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    flags = sys.argv[1:]
    main("_renamed" if "--renamed" in flags else "_regrouped" if "--regrouped" in flags else "")
