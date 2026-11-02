"""Choose a mixed run's checkpoint by calibrated devel loss (milestone 4).

The rule (decisions table, Mix checkpoint choice): for each saved checkpoint, fit a temperature per
head on devel, as `train.py` does for its kept state, then keep the checkpoint whose mean devel
loss after those temperatures is lowest, each dataset counted once. `train.py`'s own pick, by raw
devel loss, punishes overconfidence that the temperature removes anyway, so a later state that
answers better but more confidently can lose to an earlier one.

Each checkpoint's devel logits are saved to <run>/devel_logits/<step>.pt, so a rerun only scores
the checkpoints it hasn't. Results go to <run>/checkpoint_choice.json, and the chosen state with
its temperatures to <run>/chosen.pt.

Run from the repo root, capping GPU memory as for training:

    env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \\
        python -m decision_omni.experiments.mix.choose_checkpoint artifacts/lora_mix_stop
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

from ..choice.train_lora import load_trainable
from . import mix
from .train import best_temperature, forward, mix_model, row_result, summarised


@torch.no_grad()
def devel_logits(model, checkpoint: Path, rows: list[dict]) -> list[tuple]:
    """The checkpoint's (logits, target) for every devel question, on the CPU."""
    load_trainable(model, torch.load(checkpoint)["trainable"])
    pairs = []
    for row in rows:
        logits, target = forward(model, row)
        pairs.append((logits.float().cpu(), target.float().cpu()))
    return pairs


def temperatures(rows: list[dict], pairs: list[tuple]) -> dict[str, float]:
    """A temperature per head, fitted on that head's devel questions."""
    by_head = defaultdict(list)
    for row, pair in zip(rows, pairs):
        by_head[row["question"]["type"]].append(pair)
    return {head: best_temperature(head_pairs) for head, head_pairs in by_head.items()}


def scores(rows: list[dict], pairs: list[tuple], temps: dict | None = None) -> dict:
    """Per-dataset devel results as `train.py` logs them, with each head's logits divided by its
    temperature (1 without `temps`)."""
    by_dataset = defaultdict(list)
    for row, (logits, target) in zip(rows, pairs):
        t = temps[row["question"]["type"]] if temps else 1.0
        by_dataset[row["dataset"]].append(row_result(row, logits / t, target))
    return summarised(by_dataset)


def main(run: Path) -> None:
    _, rows = mix.load_mix(run / "mix.json")
    checkpoints = sorted((run / "checkpoints").glob("*.pt"))
    folder = run / "devel_logits"
    folder.mkdir(exist_ok=True)
    missing = [c for c in checkpoints if not (folder / f"{c.stem}.pt").exists()]
    print(f"{len(checkpoints)} checkpoints, {len(missing)} to score; {len(rows):,} devel questions")
    model = mix_model()[0] if missing else None
    results = {}
    for checkpoint in checkpoints:
        path = folder / f"{checkpoint.stem}.pt"
        if not path.exists():
            torch.save(devel_logits(model, checkpoint, rows), path)
        pairs = torch.load(path)
        temps = temperatures(rows, pairs)
        raw, calibrated = scores(rows, pairs), scores(rows, pairs, temps)
        results[int(checkpoint.stem)] = {
            "temperatures": temps,
            "raw_mean_loss": raw["all"]["mean_loss"],
            "calibrated": calibrated,
        }
        print(
            f"  {int(checkpoint.stem):>7,}  raw {raw['all']['mean_loss']:.3f}  calibrated "
            f"{calibrated['all']['mean_loss']:.3f}  "
            + "  ".join(f"{head} {t:.2f}" for head, t in sorted(temps.items())),
            flush=True,
        )
    chosen = min(results, key=lambda step: results[step]["calibrated"]["all"]["mean_loss"])
    by_raw = min(results, key=lambda step: results[step]["raw_mean_loss"])
    (run / "checkpoint_choice.json").write_text(
        json.dumps({"chosen": chosen, "by_raw_loss": by_raw, "checkpoints": results}, indent=2)
    )
    state = torch.load(run / "checkpoints" / f"{chosen:06d}.pt")
    torch.save({**state, "temperatures": results[chosen]["temperatures"]}, run / "chosen.pt")
    print(f"chosen {chosen:,} (raw loss would pick {by_raw:,}); saved {run / 'chosen.pt'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
