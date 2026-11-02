"""Encode the mix's clips into the cache ahead of training (milestone 4).

Training caches a clip the first time it uses one, so this is only a head start: it runs while the
GPU would otherwise sit idle, devel clips first (the first devel check needs them), then the
training clips in the order training will reach them. Stop it whenever; what it saved stays.

Run from the repo root with `python -m decision_omni.experiments.mix.fill_cache [mix.json]`.
"""

import sys
import time
from pathlib import Path

from ...model.decision_model import DecisionModel
from .inputs import audio_file, cache_path, cached_audio
from .mix import devel_mix, load_mix, training_mix

PRINT_EVERY = 1000


def clips_in_order(recorded: Path | None = None) -> list:
    """Each clip once, in the order training first needs it: of a recorded run's mix.json, or of
    the mix the code draws now."""
    train, devel = load_mix(recorded) if recorded else (training_mix(), devel_mix())
    seen, order = set(), []
    for row in devel + train:
        audio = audio_file(row)
        if audio is not None and audio not in seen:
            seen.add(audio)
            order.append(audio)
    return order


def main(recorded: Path | None = None) -> None:
    clips = clips_in_order(recorded)
    todo = [audio for audio in clips if not cache_path(audio).exists()]
    print(f"{len(clips):,} clips in the mix, {len(clips) - len(todo):,} already cached", flush=True)
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    began = time.perf_counter()
    for done, audio in enumerate(todo, 1):
        cached_audio(model, audio)
        if done % PRINT_EVERY == 0 or done == len(todo):
            rate = (time.perf_counter() - began) / done
            print(
                f"  {done:,}/{len(todo):,}  {rate * 1000:.0f} ms per clip, "
                f"{rate * (len(todo) - done) / 3600:.1f} h to go",
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
