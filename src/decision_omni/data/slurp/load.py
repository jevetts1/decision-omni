"""SLURP's text files: one record per sentence in each split, plus metadata.json with details of
who wrote each sentence and who spoke each recording."""

import json
from pathlib import Path

SLURP_DIR = Path("data/slurp")
SPLITS = ["train", "devel", "test", "train_synthetic"]


def load_records(split: str, root: Path = SLURP_DIR) -> list[dict]:
    with open(root / "text" / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def load_metadata(root: Path = SLURP_DIR) -> dict[int, dict]:
    """metadata.json, keyed by `slurp_id`."""
    with open(root / "text" / "metadata.json") as f:
        return {int(key): value for key, value in json.load(f).items()}
