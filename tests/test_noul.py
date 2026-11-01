from decision_omni.data.noul import balanced_overall, familiar_and_unseen, unseen_rule


def row(n: int, asked: str, answer: bool) -> dict:
    return {"id": f"q{n}", "asked": asked, "answer": answer}


def test_balanced_overall_keeps_familiar_options_that_are_only_ever_no():
    rows = [row(n, "dim", True) for n in range(10)]
    rows += [row(10 + n, "set_alarm", False) for n in range(6)]  # familiar: only ever No
    rows += [row(20 + n, "lights_on", False) for n in range(8)]
    kept = balanced_overall(rows)
    assert sum(r["answer"] for r in kept) == sum(not r["answer"] for r in kept) == 10
    assert any(r["asked"] == "set_alarm" for r in kept)
    assert kept == balanced_overall(rows)


def test_familiar_and_unseen_gives_both_the_same_total_weight():
    weights = familiar_and_unseen({"a": 30, "b": 10}, {"x": 3, "y": 1})
    assert weights["a"] == 30 and weights["x"] + weights["y"] == 40


def test_unseen_rule_says_yes_exactly_for_unseen_options():
    rows = [row(0, "dim", True), row(1, "set_alarm", False), row(2, "lights_on", False)]
    assert unseen_rule(rows, {"dim", "lights_on"}) == 2 / 3
