import pytest

from decision_omni.data.nisqa.load import load_clips, rating_noise

HEADER = "db,con,file,filepath_deg,lang,votes,mos,mos_std\n"


def test_load_clips_keeps_only_the_given_sets(tmp_path):
    (tmp_path / "NISQA_corpus_file.csv").write_text(
        HEADER
        + "NISQA_TEST_FOR,3.0,1.0,NISQA_TEST_FOR/deg/a.wav,en,25.0,2.5,0.5\n"
        + "NISQA_TRAIN_SIM,1.0,1.0,NISQA_TRAIN_SIM/deg/b.wav,en,5.0,4.0,0.4\n"
    )
    clips = load_clips(["NISQA_TEST_FOR"], tmp_path)
    assert clips == [
        {
            "audio": "NISQA_TEST_FOR/deg/a.wav",
            "set": "NISQA_TEST_FOR",
            "condition": 3,
            "language": "en",
            "mos": 2.5,
            "mos_std": 0.5,
            "votes": 25,
        }
    ]


def test_rating_noise_shrinks_with_more_votes():
    assert rating_noise({"mos_std": 0.5, "votes": 25}) == pytest.approx(0.1)
    assert rating_noise({"mos_std": 0.5, "votes": 100}) == pytest.approx(0.05)
