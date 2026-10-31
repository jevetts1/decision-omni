import numpy as np
import pytest

from decision_omni.data.smart_turn.sample import stratified_sample, trailing_silence


def test_stratified_sample_keeps_each_groups_share():
    rows = [{"id": f"a{i}", "dataset": "a", "endpoint_bool": True} for i in range(60)]
    rows += [{"id": f"b{i}", "dataset": "b", "endpoint_bool": False} for i in range(40)]
    sample = stratified_sample(rows, n=10)
    assert sum(row["dataset"] == "a" for row in sample) == 6
    assert sum(row["dataset"] == "b" for row in sample) == 4
    assert sample == stratified_sample(rows, n=10)


def test_trailing_silence_after_a_tone():
    sampling_rate = 16_000
    tone = np.sin(2 * np.pi * 220 * np.arange(sampling_rate) / sampling_rate)
    waveform = np.concatenate([tone, np.zeros(sampling_rate // 2)]).astype(np.float32)
    assert trailing_silence(waveform, sampling_rate) == pytest.approx(0.5, abs=0.05)
