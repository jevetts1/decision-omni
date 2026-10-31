"""NISQA speech-quality ratings for the clips in the three public test sets.

Each clip was rated by about 30 listeners on a five-point scale (1 Bad, 2 Poor, 3 Fair, 4 Good,
5 Excellent), and its MOS (mean opinion score) is the average. Clips come in conditions, one
distortion each (a codec, packet loss, background noise, a real call), four clips per condition.

Run from the repo root with `python -m decision_omni.data.nisqa.load` to print each test set
and the blind baseline: always predicting the set's average MOS.
"""

import csv
import math
import statistics
from pathlib import Path

import soundfile as sf

NISQA_DIR = Path("data/nisqa/NISQA_Corpus")
TEST_SETS = ["NISQA_TEST_FOR", "NISQA_TEST_P501", "NISQA_TEST_LIVETALK"]


def load_clips(sets: list[str] = TEST_SETS, root: Path = NISQA_DIR) -> list[dict]:
    """One row per rated clip in `sets`; `audio` is relative to `root`."""
    with open(root / "NISQA_corpus_file.csv") as f:
        return [
            {
                "audio": row["filepath_deg"],
                "set": row["db"],
                "condition": int(float(row["con"])),
                "language": row["lang"],
                "mos": float(row["mos"]),
                "mos_std": float(row["mos_std"]),
                "votes": int(float(row["votes"])),
            }
            for row in csv.DictReader(f)
            if row["db"] in sets
        ]


def rating_noise(clip: dict) -> float:
    """How precisely the clip's MOS is known: the listeners' spread over √(number of votes)."""
    return clip["mos_std"] / math.sqrt(clip["votes"])


def summarise(clips: list[dict], root: Path = NISQA_DIR) -> None:
    """Per set: clips, conditions, MOS spread, rating noise and length. Always predicting the
    set's average MOS is off by the MOS spread (RMSE = standard deviation), so that spread is
    the blind baseline to beat."""
    print(
        f"  {'set':<22}{'clips':>6}{'conds':>6}{'lang':>7}{'mean MOS':>10}"
        f"{'spread (blind RMSE)':>21}{'rating noise':>14}{'median s':>10}"
    )
    for name in [*TEST_SETS, "all"]:
        rows = [clip for clip in clips if name in ("all", clip["set"])]
        mos = [clip["mos"] for clip in rows]
        conditions = len({(clip["set"], clip["condition"]) for clip in rows})
        language = "/".join(sorted({clip["language"] for clip in rows}))
        noise = statistics.median(rating_noise(clip) for clip in rows)
        seconds = statistics.median(sf.info(root / clip["audio"]).duration for clip in rows)
        print(
            f"  {name:<22}{len(rows):>6}{conditions:>6}{language:>7}{statistics.fmean(mos):>10.2f}"
            f"{statistics.pstdev(mos):>21.2f}{noise:>14.2f}{seconds:>10.1f}"
        )


def main(root: Path = NISQA_DIR) -> None:
    clips = load_clips(root=root)
    missing = [clip["audio"] for clip in clips if not (root / clip["audio"]).exists()]
    print(f"{len(clips)} test clips, {len(missing)} audio files missing; the first:")
    print(f"  {clips[0]}")
    summarise(clips, root)


if __name__ == "__main__":
    main()
