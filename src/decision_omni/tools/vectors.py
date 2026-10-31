"""Saved model vectors: written in chunks of CHUNK rows, one .npz file each, and stacked back in
order; and standardising them for a readout."""

from pathlib import Path

import numpy as np

CHUNK = 1000


def save_chunk(path: Path, ids: list[str], rows: list[dict]) -> None:
    """One file per chunk, written under a temporary name first so a cut-off write isn't kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, ids=np.array(ids), **arrays)
    partial.rename(path)


def load_vectors(name: str, root: Path) -> dict[str, np.ndarray]:
    """Every chunk of a set stacked back together, in manifest order."""
    chunks = [np.load(path) for path in sorted((root / name).glob("?????.npz"))]
    return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0].files}


def standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each feature's mean and spread on these clips; a constant feature keeps a spread of 1."""
    mean, std = x.mean(0), x.std(0)
    return mean, np.where(std > 0, std, 1)
