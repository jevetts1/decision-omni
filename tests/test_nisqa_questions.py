import json
import statistics

import pytest

from decision_omni.data.nisqa.questions import (
    KINDS,
    SPLITS,
    end_criteria,
    level_counts,
    livetalk_raters,
    load_ratings,
    main,
    project,
    questions,
)
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import parse_question

HEADER = (
    "db,con,file,filepath_deg,lang,votes,mos,noi,col,dis,loud,"
    "noi_std,col_std,dis_std,loud_std,mos_std\n"
)
LIVETALK = "NISQA_TEST_LIVETALK/NISQA_TEST_LIVETALK_listening_test_ratings.csv"


def write_corpus(root, rows: list[str]) -> None:
    (root / "NISQA_corpus_file.csv").write_text(HEADER + "".join(rows))


def clip_line(db: str, name: str, mos: float = 3.0, votes: int = 5) -> str:
    """A CSV row whose ratings differ per column, so a wrong column shows up."""
    return (
        f"{db},2.0,1.0,{db}/deg/{name}.wav,en,{votes}.0,{mos},1.5,2.5,3.5,4.5,0.1,0.2,0.3,0.4,0.5\n"
    )


def test_project_puts_the_scale_ends_on_0_and_9_without_rounding():
    assert project(1.0, (1.0, 5.0)) == 0.0
    assert project(5.0, (1.0, 5.0)) == 9.0
    assert project(3.0, (1.0, 5.0)) == 4.5
    assert project(1.4, (1.0, 5.0)) == pytest.approx(0.9)


def test_end_criteria_describes_only_levels_0_and_9():
    criteria = end_criteria("Bad", "Excellent")
    assert len(criteria) == 10
    assert criteria[0] == "Bad" and criteria[9] == "Excellent"
    assert criteria[1:9] == [""] * 8


def test_splits_use_every_set_once_with_one_file_per_test_set():
    sets = [name for group in SPLITS.values() for name in group]
    assert len(sets) == len(set(sets)) == 7
    assert SPLITS["train"] == ["NISQA_TRAIN_SIM", "NISQA_TRAIN_LIVE"]
    assert SPLITS["devel"] == ["NISQA_VAL_SIM", "NISQA_VAL_LIVE"]
    assert all(SPLITS[name] == [name] for name in SPLITS if name.startswith("NISQA_TEST"))


def test_each_clip_gives_five_questions_reading_their_own_column(tmp_path):
    write_corpus(tmp_path, [clip_line("NISQA_TRAIN_SIM", "a", mos=2.0)])
    rows = questions(load_ratings(["NISQA_TRAIN_SIM"], tmp_path), {}, tmp_path)
    raw = {row["kind"]: (row["raw"], row["std"]) for row in rows}
    assert raw == {
        "mos": (2.0, 0.5),
        "noisiness": (1.5, 0.1),
        "colouration": (2.5, 0.2),
        "discontinuity": (3.5, 0.3),
        "loudness": (4.5, 0.4),
    }
    for row in rows:
        assert row["score"] == pytest.approx((row["raw"] - 1) / 4 * 9)
        assert row["scale"] == [1.0, 5.0]
        assert row["raters"] is None
        assert row["votes"] == 5 and row["weight"] == 1.0
        assert row["audio"] == "NISQA_TRAIN_SIM/deg/a.wav"
        assert row["audio_dir"] == str(tmp_path)
    assert len({row["id"] for row in rows}) == 5


def test_rows_render_as_score_questions_with_worded_ends(tmp_path):
    write_corpus(tmp_path, [clip_line("NISQA_TRAIN_SIM", "a")])
    for row in questions(load_ratings(["NISQA_TRAIN_SIM"], tmp_path), {}, tmp_path):
        text = question_text(parse_question(row["question"]))
        rating = KINDS[row["kind"]]
        assert row["question"]["instructions"] in rating.wordings
        assert f"from 0 ({rating.worst}) to 9 ({rating.best})." in text


def test_wordings_are_fixed_per_clip_and_all_get_used(tmp_path):
    write_corpus(tmp_path, [clip_line("NISQA_TRAIN_SIM", f"c{n}") for n in range(60)])
    clips = load_ratings(["NISQA_TRAIN_SIM"], tmp_path)
    first, again = questions(clips, {}, tmp_path), questions(clips, {}, tmp_path)
    assert first == again
    for kind, rating in KINDS.items():
        used = {row["question"]["instructions"] for row in first if row["kind"] == kind}
        assert used == set(rating.wordings)


def test_livetalk_listener_ratings_become_raters_in_listener_order(tmp_path):
    (tmp_path / "NISQA_TEST_LIVETALK").mkdir()
    (tmp_path / LIVETALK).write_text(
        "PID;Age;Gender;QOE;NOI;DIS;COL;LOU;Condition\n"
        "2;30;Male;4;3.0;4.0;2.0;5.0;c01_f1\n"
        "1;21;Female;2;1.0;2.0;3.0;4.0;c01_f1\n"
    )
    raters = livetalk_raters(tmp_path)
    audio = "NISQA_TEST_LIVETALK/deg/c01_f1.wav"
    assert raters[audio]["mos"] == [2.0, 4.0]
    assert raters[audio]["dis"] == [2.0, 4.0]
    assert raters[audio]["loud"] == [4.0, 5.0]
    write_corpus(tmp_path, [clip_line("NISQA_TEST_LIVETALK", "c01_f1", mos=3.0, votes=2)])
    rows = questions(load_ratings(["NISQA_TEST_LIVETALK"], tmp_path), raters, tmp_path)
    mos = next(row for row in rows if row["kind"] == "mos")
    assert statistics.fmean(mos["raters"]) == mos["raw"]
    assert len(mos["raters"]) == mos["votes"]


def test_level_counts_round_halves_up():
    assert level_counts([0.0, 0.49, 0.5, 8.6, 9.0]) == [2, 1, 0, 0, 0, 0, 0, 0, 0, 2]


def test_main_writes_one_file_per_split(tmp_path):
    lines = [clip_line(name, f"{name}-x") for group in SPLITS.values() for name in group]
    write_corpus(tmp_path, lines)
    main(tmp_path, tmp_path / "out")

    def read(name):
        path = tmp_path / "out" / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    for name in SPLITS:
        # devel's clips are split between devel and the range test
        rows = read(name) + (read("range") if name == "devel" else [])
        assert len(rows) == len(SPLITS[name]) * 5
        assert {row["set"] for row in rows} == set(SPLITS[name])
