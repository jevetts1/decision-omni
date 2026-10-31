"""Smart Turn v3.2 run on our clips, for a like-for-like comparison (milestone 2).

Exactly as its reference inference (github.com/pipecat-ai/smart-turn, inference.py): the last
8 s of the 16 kHz audio, front-padded with zeros when shorter so the audio ends at the right edge,
Whisper features (chunk_length 8, normalised), one ONNX pass giving P(complete).

Sets: the 1,000-clip test sample (by source), every human_5 test clip, the cut-off test set (by
kind of cut) and our takes as recorded and trimmed (by way of saying it).

Run from the repo root with `python -m decision_omni.experiments.turn.smart_turn` after downloading
models/smart-turn-v3/smart-turn-v3.2-cpu.onnx from huggingface.co/pipecat-ai/smart-turn-v3;
per-clip results go to artifacts/smart_turn/<set>.jsonl.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

from ...data.own.prompts import OWN_DIR
from ...data.smart_turn.sample import SMART_TURN_DIR
from ...model.decision_model import SAMPLING_RATE, load_audio
from .baseline import load_manifest
from .cut_probe import by_cut, scores

MODEL = Path("models/smart-turn-v3/smart-turn-v3.2-cpu.onnx")
OUT = Path("artifacts/smart_turn")
SECONDS = 8
SETS = {  # name -> (folder, what to break the results down by)
    "test_sample": (SMART_TURN_DIR, "source"),
    "test_human_5": (SMART_TURN_DIR, "source"),
    "cut_test": (SMART_TURN_DIR, "cut"),
    "recordings": (OWN_DIR, "way"),
    "trimmed": (OWN_DIR, "way"),
    "paused": (OWN_DIR, "cut"),
}


def last_seconds(waveform: np.ndarray, seconds: int = SECONDS) -> np.ndarray:
    """The last `seconds` of audio, front-padded with zeros when shorter."""
    n = seconds * SAMPLING_RATE
    return waveform[-n:] if len(waveform) >= n else np.pad(waveform, (n - len(waveform), 0))


def build_session(path: Path = MODEL) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options)


def p_complete(session, extractor, waveform: np.ndarray) -> float:
    features = extractor(
        last_seconds(waveform),
        sampling_rate=SAMPLING_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=SECONDS * SAMPLING_RATE,
        truncation=True,
        do_normalize=True,
    ).input_features.astype(np.float32)
    return float(session.run(None, {"input_features": features})[0][0].item())


def report(clips: list[dict], p: np.ndarray, by: str) -> None:
    y = np.array([clip["finished"] for clip in clips])
    overall = scores(p, y)
    print(f"  all ({len(clips)}): {overall['accuracy']:.1%} / AUC {overall['auc']:.3f}")
    if by == "cut":
        for group, r in by_cut(p, clips).items():
            print(f"    {group:<26}{r['accuracy']:.1%} / AUC {r['auc']:.3f}")
        return
    groups = defaultdict(list)
    for i, clip in enumerate(clips):
        groups[clip[by]].append(i)
    for group, idx in sorted(groups.items()):
        idx = np.array(idx)
        accuracy = np.mean((p[idx] >= 0.5) == y[idx])
        both = len(set(y[idx])) == 2
        tail = f" / AUC {scores(p[idx], y[idx])['auc']:.3f}" if both else ""
        print(f"    {group:<26}{accuracy:.1%}{tail}  (n={len(idx)})")


def main() -> None:
    session = build_session()
    extractor = WhisperFeatureExtractor(chunk_length=SECONDS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (folder, by) in SETS.items():
        clips = load_manifest(folder / f"{name}.jsonl")
        began = time.perf_counter()
        p = np.array(
            [p_complete(session, extractor, load_audio(folder / name / c["audio"])) for c in clips]
        )
        ms = (time.perf_counter() - began) / len(clips) * 1000
        with open(OUT / f"{name}.jsonl", "w") as f:
            f.writelines(
                json.dumps({"id": c["id"], "p": float(pi)}) + "\n" for c, pi in zip(clips, p)
            )
        print(f"{name} ({ms:.0f} ms per clip, audio loading included)", flush=True)
        report(clips, p, by)


if __name__ == "__main__":
    main()
