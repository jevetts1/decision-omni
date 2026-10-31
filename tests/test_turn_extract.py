import numpy as np
import torch

from decision_omni.experiments.turn.extract import pool
from decision_omni.tools.vectors import load_vectors, save_chunk


def test_pool_averages_all_frames_and_the_end():
    frames = torch.arange(20.0).reshape(20, 1)
    mean, end = pool(frames, end=4)
    assert (mean.item(), end.item()) == (9.5, 17.5)


def test_pool_uses_every_frame_of_a_short_clip_for_the_end():
    mean, end = pool(torch.arange(3.0).reshape(3, 1), end=4)
    assert mean.item() == end.item() == 1.0


def test_chunks_load_back_in_order(tmp_path):
    for start, ids in [(0, ["a", "b"]), (2, ["c"])]:
        rows = [{"layers": np.full((2, 3), i, dtype=np.float32)} for i in range(len(ids))]
        save_chunk(tmp_path / "train" / f"{start:05d}.npz", ids, rows)
    vectors = load_vectors("train", root=tmp_path)
    assert list(vectors["ids"]) == ["a", "b", "c"]
    assert vectors["layers"].shape == (3, 2, 3)
    assert not list((tmp_path / "train").glob("*.partial.npz"))
