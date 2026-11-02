"""Mixed run 1 against Smart Turn on our turn devel clips (milestone 4).

A diagnostic on devel, not a test: the test sets wait for the rules agreed before reading results.
Every turn devel clip (cut-off pairs held out by recording, and human_5) is asked both questions;
our P(finished) for a clip is the mean of P(Yes) to "Has the speaker finished?" and P(No) to "Is
the speaker still going?", from the run's kept state with its fitted temperatures. Smart Turn v3.2
runs on the same clips exactly as in `experiments/turn/smart_turn.py`.

Both are scored as in milestone 2, accuracy at 0.5 and AUC, unweighted: all clips, pairs cut at a
pause, pairs cut inside speech, and human_5. Clip length alone is scored too (AUC of "longer means
finished"), since a cut clip is always shorter than its whole recording and our model hears the
whole clip while Smart Turn hears the last 8 s. So each AUC is also taken within BANDS length
bands of the group and averaged by the finished-unfinished pairs in each band (`banded_auc`):
length can then carry little, which length's own banded AUC checks. Our per-question accuracy is
also split by wording, to show whether the model reads which way the question is put. Our
per-clip P(finished) is saved beside the checkpoint and reused on a rerun.

Run from the repo root with `python -m decision_omni.experiments.mix.turn_devel [checkpoint]`
(default artifacts/lora_mix/best.pt). Results go to artifacts/lora_mix/turn_devel.json; Smart
Turn's per-clip scores are kept in artifacts/smart_turn/devel.jsonl.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from ...model.decision_model import load_audio
from ...tools.metrics import auc
from ..choice.train_lora import load_trainable
from ..turn.cut_probe import scores
from ..turn.smart_turn import SECONDS, build_session, p_complete
from .inputs import audio_file
from .train import OUT, forward, mix_model

DEVEL = Path("data/smart_turn/questions/devel.jsonl")
BANDS = 5
SMART_TURN_SCORES = Path("artifacts/smart_turn/devel.jsonl")


def load_run(path: Path):
    """The model with a run's LoRA and heads, and its fitted temperatures if the file has them
    (a devel check's checkpoint doesn't)."""
    model, _ = mix_model()
    saved = torch.load(path)
    load_trainable(model, saved["trainable"])
    for kind, temperature in saved.get("temperatures", {}).items():
        model.heads[kind].temperature.fill_(temperature)
    model.requires_grad_(False)
    return model


def devel_rows(limit: int | None = None) -> list[dict]:
    """Turn devel questions, both wordings of each clip; `limit` keeps the first clips only."""
    with open(DEVEL) as f:
        rows = [json.loads(line) for line in f]
    if limit is not None:
        keep = list(dict.fromkeys(row["audio"] for row in rows))[:limit]
        rows = [row for row in rows if row["audio"] in set(keep)]
    return rows


def clips_of(rows: list[dict]) -> list[dict]:
    """One entry per clip, with its recording: a clip's name without -full or -cut."""
    clips = {}
    for row in rows:
        recording = row["audio"].removesuffix(".flac").removesuffix("-full").removesuffix("-cut")
        clips[row["audio"]] = {**row, "recording": recording}
    return list(clips.values())


@torch.no_grad()
def p_yes(model, rows: list[dict]) -> list[float]:
    out = []
    for i, row in enumerate(rows, 1):
        logits, _ = forward(model, row | {"dataset": "turn"})
        out.append(logits.softmax(-1)[0, 0].item())
        if i % 1000 == 0:
            print(f"  {i:,}/{len(rows):,} questions", flush=True)
    return out


def our_p_finished(rows: list[dict], yes: list[float]) -> dict[str, float]:
    """Per clip, the mean of P(finished) read from each wording."""
    readings = defaultdict(list)
    for row, p in zip(rows, yes):
        readings[row["audio"]].append(p if row["polarity"] == "finished" else 1 - p)
    return {audio: float(np.mean(ps)) for audio, ps in readings.items()}


def smart_turn_p_finished(clips: list[dict]) -> dict[str, float]:
    """Smart Turn's P(complete) per clip, computing only the clips not already saved."""
    saved = {}
    if SMART_TURN_SCORES.exists():
        saved = {r["audio"]: r["p"] for r in map(json.loads, SMART_TURN_SCORES.open())}
    missing = [clip for clip in clips if clip["audio"] not in saved]
    if missing:
        session, extractor = build_session(), WhisperFeatureExtractor(chunk_length=SECONDS)
        for clip in missing:
            saved[clip["audio"]] = p_complete(session, extractor, load_audio(audio_file(clip)))
        SMART_TURN_SCORES.parent.mkdir(parents=True, exist_ok=True)
        with open(SMART_TURN_SCORES, "w") as f:
            f.writelines(json.dumps({"audio": a, "p": p}) + "\n" for a, p in saved.items())
    return {clip["audio"]: saved[clip["audio"]] for clip in clips}


def groups(clips: list[dict]) -> dict[str, np.ndarray]:
    """Masks over clips: all, the two kinds of cut-off pair, and human_5."""
    kind = {clip["recording"]: clip["cut"] for clip in clips if clip["cut"] not in ("none", None)}
    pair = np.array([kind.get(clip["recording"]) for clip in clips])
    return {
        "all": np.ones(len(clips), bool),
        "cut at a pause": pair == "pause",
        "cut inside speech": pair == "speech",
        "human_5": np.array([clip["cut"] is None for clip in clips]),
    }


def length_auc(clips: list[dict]) -> float:
    return auc(clips, "seconds", "finished")


def banded_auc(clips: list[dict], p: dict[str, float]) -> float:
    """AUC within each of BANDS equal-count length bands, averaged by how many finished-unfinished
    pairs each band holds, so a score that only tracks length gets little credit."""
    seconds = np.array([clip["seconds"] for clip in clips])
    edges = np.quantile(seconds, np.linspace(0, 1, BANDS + 1))
    band = np.clip(np.searchsorted(edges, seconds, side="right") - 1, 0, BANDS - 1)
    total, weighted = 0, 0.0
    for b in range(BANDS):
        rows = [
            {"p": p[clip["audio"]], "finished": clip["finished"]}
            for clip, in_band in zip(clips, band == b)
            if in_band
        ]
        pairs = sum(r["finished"] for r in rows) * sum(not r["finished"] for r in rows)
        if pairs:
            weighted += auc(rows, "p", "finished") * pairs
            total += pairs
    return weighted / total


def saved_ours(checkpoint: Path, rows: list[dict], model_loader) -> tuple[dict, list[float]]:
    """Our per-clip P(finished) and per-question P(Yes), from the saved file if this checkpoint
    was scored before, otherwise computed and saved."""
    path = checkpoint.parent / f"turn_devel_{checkpoint.stem}.jsonl"
    if path.exists():
        yes = [json.loads(line)["p_yes"] for line in path.open()]
        if len(yes) == len(rows):
            return our_p_finished(rows, yes), yes
    yes = p_yes(model_loader(), rows)
    with open(path, "w") as f:
        f.writelines(json.dumps({"id": r["id"], "p_yes": p}) + "\n" for r, p in zip(rows, yes))
    return our_p_finished(rows, yes), yes


def wording_accuracy(rows: list[dict], yes: list[float]) -> dict[str, float]:
    right = defaultdict(list)
    for row, p in zip(rows, yes):
        right[row["polarity"]].append((p >= 0.5) == row["answer"])
    return {polarity: float(np.mean(r)) for polarity, r in right.items()}


def main(checkpoint: Path = OUT / "best.pt", limit: int | None = None) -> dict:
    rows = devel_rows(limit)
    clips = clips_of(rows)
    print(f"{len(clips):,} clips, {len(rows):,} questions; Smart Turn first (CPU)", flush=True)
    theirs = smart_turn_p_finished(clips)
    checkpoint = Path(checkpoint)
    if limit is None:
        ours, yes = saved_ours(checkpoint, rows, lambda: load_run(checkpoint))
    else:
        yes = p_yes(load_run(checkpoint), rows)
        ours = our_p_finished(rows, yes)
    y = np.array([clip["finished"] for clip in clips])
    results = {"checkpoint": str(checkpoint), "wording_accuracy": wording_accuracy(rows, yes)}
    print(
        f"\n{'':<20}{'n':>6}  {'ours':>16}  {'Smart Turn':>16}  {'length AUC':>10}"
        f"  {'banded AUC: ours':>17}{'Smart Turn':>11}{'length':>8}"
    )
    for name, mask in groups(clips).items():
        if mask.sum() == 0 or len(set(y[mask])) < 2:
            continue
        idx = np.flatnonzero(mask)
        mine = scores(np.array([ours[clips[i]["audio"]] for i in idx]), y[idx])
        other = scores(np.array([theirs[clips[i]["audio"]] for i in idx]), y[idx])
        group = [clips[i] for i in idx]
        blind = length_auc(group)
        seconds = {clip["audio"]: clip["seconds"] for clip in group}
        banded = {
            "ours": banded_auc(group, ours),
            "smart_turn": banded_auc(group, theirs),
            "length": banded_auc(group, seconds),
        }
        results[name] = {
            "n": len(idx),
            "ours": mine,
            "smart_turn": other,
            "length_auc": blind,
            "banded_auc": banded,
        }
        print(
            f"{name:<20}{len(idx):>6}  {mine['accuracy']:>6.1%} / {mine['auc']:.3f}  "
            f"{other['accuracy']:>6.1%} / {other['auc']:.3f}  {blind:>10.3f}  "
            f"{banded['ours']:>17.3f}{banded['smart_turn']:>11.3f}{banded['length']:>8.3f}"
        )
    print(f"our accuracy by wording: {results['wording_accuracy']}")
    if limit is None:
        out = Path(checkpoint).parent / "turn_devel.json"
        out.write_text(json.dumps(results, indent=2))
        print(f"saved {out}")
    return results


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:2]))
