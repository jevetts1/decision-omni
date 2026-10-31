import numpy as np
import pytest

from decision_omni.experiments.choice.evaluate_lora import finished_scores

CLIPS = [{"finished": True}, {"finished": True}, {"finished": False}, {"finished": False}]


def test_finished_scores():
    s = finished_scores(np.array([0.9, 0.4, 0.3, 0.6]), CLIPS)
    assert s["auc"] == pytest.approx(0.75)  # 3 of the 4 finished/unfinished pairs ordered right
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["mean_p_finished"] == pytest.approx(0.55)
