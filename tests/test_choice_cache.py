from collections import Counter

from decision_omni.experiments.choice.cache import stratified_by_intent

ROWS = [{"audio": f"{n}.flac", "intent": "common" if n % 4 else "rare"} for n in range(400)]


def test_stratified_sample_keeps_each_intents_share_and_file_order():
    sample = stratified_by_intent(ROWS, 100)
    assert Counter(row["intent"] for row in sample) == {"common": 75, "rare": 25}
    positions = [ROWS.index(row) for row in sample]
    assert positions == sorted(positions)
    assert stratified_by_intent(ROWS, 100) == sample
