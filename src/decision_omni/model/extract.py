"""Vectors from the frozen model for Smart Turn clips, for the linear readout (milestone 2).

Each clip is run once with the baseline's "Has the speaker finished their turn?" question, and
these are saved per clip:
- encoder_mean, encoder_end: the audio encoder's frames (1280 numbers, 25 per second), averaged
  over the whole clip and over its last 0.5 s;
- projected_mean, projected_end: the same two averages after the projection into the language
  model (2048 numbers);
- layers: the last position after each of the 36 language-model layers (36 x 2048). The last one
  is what the answer-code heads read;
- p_finished: the zero-shot answer, to check the saved vectors against the head.

Run from the repo root with `python -m decision_omni.model.extract <set>` after
`decision_omni.data.smart_turn.sample`, where the set is a manifest's name such as train_sample,
test_sample or train_human_5. Vectors go to data/smart_turn/vectors/<set>/, one file per 1,000
clips; a rerun skips files already written. For a set outside data/smart_turn, give its folder
too: `python -m decision_omni.model.extract recordings data/own`.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..data.smart_turn.sample import SMART_TURN_DIR
from .decision_model import DecisionModel, load_audio
from .evaluate_smart_turn import FINISHED, load_manifest
from .schema import parse_question

VECTORS_DIR = SMART_TURN_DIR / "vectors"
CHUNK = 1000
END_FRAMES = 12  # the last 0.5 s at 25 frames per second


def capture_audio(model: DecisionModel) -> dict:
    """The frames going into and coming out of the audio encoder's projection, on every pass."""
    captured = {}

    def hook(module, args, output):
        captured["encoder"], captured["projected"] = args[0], output

    model.body.audio_tower.proj.register_forward_hook(hook)
    return captured


def pool(frames: torch.Tensor, end: int = END_FRAMES) -> tuple[torch.Tensor, torch.Tensor]:
    """[frames, width] -> the average of all frames and of the last `end` (all, if fewer)."""
    frames = frames.float()
    return frames.mean(0), frames[-end:].mean(0)


@torch.inference_mode()
def clip_vectors(model: DecisionModel, captured: dict, audio: Path) -> dict[str, np.ndarray]:
    inputs = model.inputs(parse_question(FINISHED), audio=load_audio(audio))
    out = model.body(**inputs, output_hidden_states=True)
    last = out.last_hidden_state[:, -1]
    vectors = {
        "layers": torch.stack(out.hidden_states[1:])[:, 0, -1],  # skip the input embeddings
        "p_finished": model.heads["noul"](last).softmax(-1)[0, 0],
    }
    vectors["encoder_mean"], vectors["encoder_end"] = pool(captured["encoder"])
    vectors["projected_mean"], vectors["projected_end"] = pool(captured["projected"])
    return {name: value.float().cpu().numpy() for name, value in vectors.items()}


def save_chunk(path: Path, ids: list[str], rows: list[dict]) -> None:
    """One file per chunk, written under a temporary name first so a cut-off write isn't kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, ids=np.array(ids), **arrays)
    partial.rename(path)


def load_vectors(name: str, root: Path = VECTORS_DIR) -> dict[str, np.ndarray]:
    """Every chunk of a set stacked back together, in manifest order."""
    chunks = [np.load(path) for path in sorted((root / name).glob("?????.npz"))]
    return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0].files}


def extract(model: DecisionModel, name: str, root: Path = SMART_TURN_DIR) -> None:
    """Vectors for the set <root>/<name>.jsonl, saved to <root>/vectors/<name>/."""
    clips = load_manifest(root / f"{name}.jsonl")
    audio_dir = root / name
    captured = capture_audio(model)
    for start in range(0, len(clips), CHUNK):
        path = root / "vectors" / name / f"{start:05d}.npz"
        if path.exists():
            continue
        began = time.perf_counter()
        chunk = clips[start : start + CHUNK]
        rows = [clip_vectors(model, captured, audio_dir / clip["audio"]) for clip in chunk]
        save_chunk(path, [clip["id"] for clip in chunk], rows)
        seconds = time.perf_counter() - began
        print(
            f"  {start + len(chunk)}/{len(clips)}  {seconds / len(chunk) * 1000:.0f} ms per clip",
            flush=True,
        )


if __name__ == "__main__":
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else SMART_TURN_DIR
    extract(DecisionModel.load("models/Qwen2.5-Omni-3B"), sys.argv[1], root)
