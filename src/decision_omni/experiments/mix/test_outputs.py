"""Run a mixed run's chosen checkpoint over every test set once and save its outputs (milestone 4).

This is the one read of the tests the Mix evaluation rules allow per finished run (decisions
table). It only records answers: each question's logits over its own codes (letters for choice,
Yes and No for noul, levels for score), with the run's fitted temperatures already applied, one
line per question in <run>/test/<set>.jsonl. The rules' numbers are computed from these files
afterwards, and mix 1 is paired with mix 2 on them without asking either model again.

The sets:
- SLURP choice as milestone 3 built them (`cache.question_set`): the 500-question test sample,
  its renamed version, the kind-of-request test, `iot`, and `devel_check`, the 2,000 devel
  questions whose 1% wrong-action threshold is applied to the SLURP tests;
- each mixed dataset's own test files, Audio2Tool's and SLURP's held-out sets, and Audio2Tool's
  devel file for its own threshold;
- STOP's test as a sample of STOP_SAMPLE questions, drawn once with a fixed seed so both runs get
  the same ones (decisions table, Mix evaluation rules).
The user's desktop takes and RAVDESS are held back until the final model, so they aren't here.
Questions with more options than the letters A-Z can't be asked and are left out (`askable`):
two When2Call tool questions, listing 26 and 37 tools; neither counts in the paper's numbers,
which come from the action questions.

A set's file is written as it goes, so a stopped run continues where it left off.

Run from the repo root, capping GPU memory as for training:

    caffeinate -i env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \\
        python -m decision_omni.experiments.mix.test_outputs artifacts/lora_mix_stop [--smoke]

or with `--frozen` or `--lora-run-2` in place of the run folder.

`--smoke` asks SMOKE_QUESTIONS questions from each set into <run>/test_smoke/, to check every
set's format runs before the real pass. `--frozen` (no run) asks the frozen body, without LoRA and
with the zero-shot yes/no readout, the FROZEN_SETS questions into artifacts/frozen_body/test/: the
rules compare the mixed runs' "finished?" on `test_human_5` with it, to see whether mixed
training undid the forgetting the choice-only runs showed. `--lora-run-2` (no run) asks LoRA run 2,
milestone 3's SLURP-only renamed run, the LORA_RUN_2_SETS questions into artifacts/lora_renamed/test/
for rule A's pairing with mix 1: milestone 3 kept only its totals, and never asked it Audio2Tool.
"""

import json
import sys
import time
from pathlib import Path

import torch

from ...model.decision_model import DecisionModel
from ...model.run import load_run
from ...model.schema import MAX_CHOICE_OPTIONS
from ..choice.cache import MODEL_DIR, question_set
from ..choice.train_lora import load_lora
from . import mix
from .train import forward

SLURP_SETS = ["test", "test_renamed", "test_kind", "iot", "devel_check"]
FILES = {  # set: question file under data/
    "audio2tool_test": "audio2tool/questions/test",
    "audio2tool_heldout": "audio2tool/questions/heldout",
    "audio2tool_devel": "audio2tool/questions/devel",
    "when2call_test": "when2call/questions/test",
    "stop_test": "stop/questions/test",
    "slurp_test_noul_intent": "slurp/questions/test_noul_intent",
    "slurp_test_noul_argument": "slurp/questions/test_noul_argument",
    "slurp_iot_noul_intent": "slurp/questions/iot_noul_intent",
    "slurp_iot_mixed_noul_intent": "slurp/questions/iot_mixed_noul_intent",
    "audio2tool_test_noul": "audio2tool/questions/test_noul",
    "audio2tool_heldout_noul": "audio2tool/questions/heldout_noul",
    "audio2tool_heldout_mixed_noul": "audio2tool/questions/heldout_mixed_noul",
    "turn_cut_test": "smart_turn/questions/cut_test",
    "turn_test_human_5": "smart_turn/questions/test_human_5",
    "nisqa_for": "nisqa/questions/NISQA_TEST_FOR",
    "nisqa_livetalk": "nisqa/questions/NISQA_TEST_LIVETALK",
    "nisqa_p501": "nisqa/questions/NISQA_TEST_P501",
    "nisqa_range": "nisqa/questions/range",
    "speechocean762_test": "speechocean762/questions/test",
    "crema_d_test": "crema_d/questions/test",
}
STOP_SAMPLE = 10_000
SMOKE_QUESTIONS = 2
FROZEN = Path("artifacts/frozen_body")
FROZEN_SETS = ["turn_test_human_5"]
LORA_RUN_2 = Path("artifacts/lora_renamed")
LORA_RUN_2_SETS = [  # rule A's sets, and the devel sets their thresholds come from
    "slurp_test",
    "slurp_test_renamed",
    "slurp_test_kind",
    "slurp_iot",
    "slurp_devel_check",
    "audio2tool_heldout",
    "audio2tool_devel",
]


def stop_sample(rows: list[dict]) -> list[dict]:
    """STOP_SAMPLE of STOP's test questions, in file order, the same draw for every run."""
    rng = mix.generator(mix.SEED, "stop_choice", "test")
    return [rows[i] for i in sorted(rng.sample(range(len(rows)), STOP_SAMPLE))]


def askable(row: dict) -> bool:
    """Not a choice with more options than there are letters."""
    question = row["question"]
    return question["type"] != "choice" or len(question["criteria"]) <= MAX_CHOICE_OPTIONS


def test_sets() -> dict[str, list[dict]]:
    """Every set's askable questions, each tagged with its `line` in the set."""
    sets = {
        f"slurp_{name}": [row | {"line": i} for i, row in enumerate(question_set(name))]
        for name in SLURP_SETS
    }
    for name, file in FILES.items():
        rows = [row for row in mix.load_rows(file) if askable(row)]
        sets[name] = stop_sample(rows) if name == "stop_test" else rows
    return sets


@torch.no_grad()
def save_outputs(model, rows: list[dict], path: Path) -> None:
    """Each question's logits, appended to `path`, skipping the questions already there."""
    done = sum(1 for _ in path.open()) if path.exists() else 0
    began = time.perf_counter()
    with path.open("a") as f:
        for n, row in enumerate(rows[done:], done + 1):
            logits, _ = forward(model, row)
            line = {"line": row["line"], "id": row.get("id", row.get("audio"))}
            f.write(json.dumps(line | {"logits": logits[0].float().tolist()}) + "\n")
            if n % 1000 == 0:
                f.flush()
                rate = (time.perf_counter() - began) / (n - done)
                print(f"    {n:,}/{len(rows):,}  {rate * 1000:.0f} ms per question", flush=True)


def main(run: Path | None, smoke=False, frozen=False, lora_run_2=False) -> None:
    sets = test_sets()
    if frozen:
        sets = {name: sets[name] for name in FROZEN_SETS}
        out, model = FROZEN / "test", DecisionModel.load(MODEL_DIR)
    elif lora_run_2:
        sets = {name: sets[name] for name in LORA_RUN_2_SETS}
        out, model = LORA_RUN_2 / "test", load_lora(LORA_RUN_2 / "best.pt")
    else:
        out, model = run / ("test_smoke" if smoke else "test"), load_run(run / "chosen.pt")
    out.mkdir(parents=True, exist_ok=True)
    total = sum(len(rows) for rows in sets.values())
    print(f"{len(sets)} sets, {total:,} questions; outputs to {out}", flush=True)
    for name, rows in sets.items():
        rows = rows[:SMOKE_QUESTIONS] if smoke else rows
        print(f"  {name}: {len(rows):,} questions", flush=True)
        save_outputs(model, rows, out / f"{name}.jsonl")
    print("done", flush=True)


if __name__ == "__main__":
    paths = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    flags = sys.argv[1:]
    main(
        Path(paths[0]) if paths else None,
        "--smoke" in flags,
        "--frozen" in flags,
        "--lora-run-2" in flags,
    )
