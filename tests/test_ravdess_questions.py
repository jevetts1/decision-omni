import json
import zipfile
from pathlib import Path

import pytest

from decision_omni.data.ravdess.questions import (
    OUT_DIR,
    agrees_with_name,
    parse_name,
    questions,
    read_speech_sheet,
)

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def rating(filename: str, emotion: str, level: str, mean: str, modality: str = "AO") -> dict:
    return {
        "Filename": filename,
        "Modality": modality,
        "Channel": "Speech",
        "Emotion": emotion,
        "Intensity": level,
        "Intensity(M)": mean,
        "Intensity(SD)": "1.0",
    }


def test_parse_name_follows_the_zenodo_convention():
    assert parse_name("03-01-06-02-01-01-12.wav") == {
        "actor": 12,
        "emotion": "fearful",
        "intended_level": "strong",
        "sentence": "Kids are talking by the door.",
    }


def test_agrees_with_name_compares_the_tables_own_columns():
    assert agrees_with_name(rating("03-01-07-01-02-01-05.wav", "Disgust", "Normal", "3"))
    assert not agrees_with_name(rating("03-01-07-01-02-01-05.wav", "Disgust", "Strong", "3"))


def test_questions_use_audio_only_rows_leave_out_neutral_and_project_1_to_5():
    rows = questions(
        [
            rating("03-01-05-02-01-01-12.wav", "Angry", "Strong", "5"),
            rating("03-01-02-01-01-01-12.wav", "Calm", "Normal", "1"),
            rating("03-01-01-01-01-01-12.wav", "Neutral", "Normal", "3.2"),
            rating("01-01-05-02-01-01-12.mp4", "Angry", "Strong", "4", modality="AV"),
        ]
    )
    assert [row["emotion"] for row in rows] == ["calm", "angry"]
    assert [row["score"] for row in rows] == [0, 9]
    assert rows[1]["audio"] == "Actor_12/03-01-05-02-01-01-12.wav"
    assert {row["set"] for row in rows} == {"test"}
    assert all(row["raters"] is None and row["scale"] == [1.0, 5.0] for row in rows)


def test_read_speech_sheet_keys_rows_by_the_second_header_row(tmp_path):
    strings = ["Variables", "Filename", "Intensity(M)", "03-01-02-01-01-01-01.wav"]
    shared = "".join(f"<si><t>{s}</t></si>" for s in strings)
    sheet = (
        f"<worksheet {NS}><sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="s"><v>2</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>3.2</v></c></row>'
        "</sheetData></worksheet>"
    )
    path = tmp_path / "s1.xlsx"
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("xl/sharedStrings.xml", f"<sst {NS}>{shared}</sst>")
        book.writestr("xl/worksheets/sheet1.xml", sheet)
    assert read_speech_sheet(path) == [
        {"Filename": "03-01-02-01-01-01-01.wav", "Intensity(M)": "3.2"}
    ]


@pytest.mark.skipif(not (OUT_DIR / "test.jsonl").exists(), reason="RAVDESS questions not built")
def test_written_file_is_test_only_without_neutral_and_points_at_audio():
    with open(OUT_DIR / "test.jsonl") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 1344
    assert {row["set"] for row in rows} == {"test"}
    assert "neutral" not in {row["emotion"] for row in rows}
    for row in rows[::25]:
        assert (Path(row["audio_dir"]) / row["audio"]).exists()
        assert 0 <= row["score"] <= 9
