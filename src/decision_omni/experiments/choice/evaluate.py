"""Choice-head results on the cached SLURP question vectors (milestone 3).

A choice head is 26 rows, one per letter A-Z, a bias per letter and a temperature. For each
question it takes the logits of the question's own letters, divides them by the temperature and
takes a softmax, in option order. The zero-shot head is the output layer's rows with no bias and a
temperature of 1, answering exactly as `decide()` does (caching checked this to a difference of 0);
the trained head from `train_head.py` goes through the same code.

Reported for each head: the 500 test questions (accuracy, also when the answer is none_of_these,
Brier score, calibration error, answers changed by rotating the options, seen and unseen speakers),
the same questions with options renamed using names held out of training (`slurp.names`), the
held-out scenario's test questions, and the length test, each next to chance and the blind floor
(the best rule that never hears the audio, from `questions.blind_baselines`).

Run from the repo root with `python -m decision_omni.experiments.choice.evaluate`. It needs no GPU.
Results go to artifacts/choice_results.json and the length curve to
artifacts/plots/choice_length.png.
"""

import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from ...data.own.choice import ACTIONS
from ...data.slurp.questions import (
    NONE,
    answer_rates,
    answer_weights,
    blind_baselines,
    option_intents,
)
from ...data.slurp.regroup import counts, kind_of
from ...data.slurp.split import load_split
from ...model.decision_model import output_rows
from ...model.prompts import CHOICE_CODES
from ...tools.metrics import brier, calibration_error, paired_bootstrap
from ...tools.plots import MUTED, PLOTS, SERIES, SURFACE, TEXT, style
from ...tools.vectors import load_vectors
from .cache import (
    LORA_REGROUPED_VECTORS_DIR,
    LORA_RENAMED_VECTORS_DIR,
    LORA_VECTORS_DIR,
    VECTORS_DIR,
    load_questions,
    question_set,
)
from .train_head import HEAD

RESULTS = Path("artifacts/choice_results.json")
RANDOM_LETTERS_HEAD = Path("artifacts/choice_head_random_letters.pt")  # trained on random letters
LORA = Path("artifacts/lora/best.pt")  # from train_lora.py; its vectors from evaluate_lora.py
# each LoRA run: its checkpoint, the folder of its vectors and its label
LORA_RUNS = [
    (LORA, LORA_VECTORS_DIR, "LoRA + head"),
    (Path("artifacts/lora_renamed/best.pt"), LORA_RENAMED_VECTORS_DIR, "LoRA renamed + head"),
    (Path("artifacts/lora_regrouped/best.pt"), LORA_REGROUPED_VECTORS_DIR, "LoRA regrouped + head"),
]
SETS = ["test", "test_rotated", "test_renamed", "test_kind", "iot", "length_test"]
# the user's takes (data/own/choice.py), 4-8 options and 26; scored when a model's vectors include them
OWN = {"own": "your takes, 4-8 options", "own_26": "your takes, 26 options"}
PAIRED = [  # B against A
    ("LoRA regrouped + head", "LoRA renamed + head"),
    ("LoRA renamed + head", "LoRA + head"),
    ("LoRA + head", "trained on A, B, C"),
    ("trained on A, B, C", "zero-shot"),
]
PAIRED_SETS = ["test", "test_renamed", "test_kind", "iot", *OWN]
LENGTHS = (4, 8, 16, 26)


def zero_shot_head() -> dict:
    weight = output_rows(CHOICE_CODES)
    return {
        "name": "zero-shot",
        "weight": weight,
        "bias": np.zeros(len(weight)),
        "temperature": 1.0,
    }


def trained_head(path: Path = HEAD, label: str = "trained") -> dict:
    saved = torch.load(path)
    return {
        "name": label,
        "lambda": saved["lambda"],
        "weight": saved["weight"].numpy(),
        "bias": saved["bias"].numpy(),
        "temperature": saved["temperature"],
    }


def lora_head(
    path: Path = LORA, vectors: Path = LORA_VECTORS_DIR, label: str = "LoRA + head"
) -> dict:
    """The head trained with LoRA, read with the vectors the LoRA body gave (evaluate_lora.py)."""
    saved = torch.load(path)
    return {
        "name": label,
        "weight": saved["trainable"]["heads.choice.weight"].numpy(),
        "bias": saved["trainable"]["heads.choice.bias"].numpy(),
        "temperature": saved["temperature"],
        "vectors": vectors,
    }


def lora_ready(path: Path = LORA, vectors: Path = LORA_VECTORS_DIR) -> bool:
    """A finished LoRA run (with its temperature) whose test vectors are cached."""
    return path.exists() and "temperature" in torch.load(path) and (vectors / "test").exists()


def answer(head: dict, hidden: np.ndarray, rows: list[dict]) -> list[dict]:
    """Each question's probabilities over its options, in order."""
    weight, bias = (torch.as_tensor(head[k], dtype=torch.float32) for k in ("weight", "bias"))
    logits = (torch.from_numpy(hidden) @ weight.T + bias) / head["temperature"]
    results = []
    for row, question_logits in zip(rows, logits):
        codes = [CHOICE_CODES.index(letter) for letter in row["letters"]]
        p = question_logits[codes].softmax(-1).tolist()
        probabilities = dict(zip(option_intents(row), p))
        top = max(probabilities, key=probabilities.get)
        results.append(
            {
                "audio": row["audio"],
                "answer": row["answer"],
                "unseen_speaker": row["unseen_speaker"],
                "n_options": len(codes),
                "letters_in_order": row["letters"] == CHOICE_CODES[: len(codes)],
                "probabilities": probabilities,
                "top": top,
                "top_probability": probabilities[top],
                "correct": top == row["answer"],
                "brier": brier(probabilities, row["answer"]),
            }
        )
    return results


def accuracy(results: list[dict]) -> float:
    return statistics.fmean(r["correct"] for r in results)


def margin(results: list[dict]) -> float:
    """Half the width of a 95% interval on the accuracy."""
    a = accuracy(results)
    return 1.96 * math.sqrt(a * (1 - a) / len(results))


def summary(results: list[dict], rows: list[dict], floors: tuple[dict, dict]) -> dict:
    weights, rates = floors
    blind = blind_baselines(rows, weights, rates)
    chance = blind.pop("chance")
    none = [r for r in results if r["answer"] == NONE]
    return {
        "n": len(results),
        "accuracy": accuracy(results),
        "margin": margin(results),
        "accuracy_intent": accuracy([r for r in results if r["answer"] != NONE]),
        "accuracy_none": accuracy(none) if none else None,
        "brier": statistics.fmean(r["brier"] for r in results),
        "calibration_error": calibration_error(results),
        "chance": chance,
        "blind_floor": max(blind.values()),
    }


def evaluate(head: dict, sets: dict, floors: tuple[dict, dict], kind_floors: tuple) -> tuple:
    """Every summary for one head, and its per-question results; `sets` maps a set's name to
    (vectors, question rows). The kind-of-request test's floors use kind weights."""
    results = {name: answer(head, *sets[name]) for name in sets}
    test, length = results["test"], results["length_test"]
    out = {
        "test": summary(test, sets["test"][1], floors),
        "test_renamed": summary(results["test_renamed"], sets["test_renamed"][1], floors),
        "test_kind": summary(results["test_kind"], sets["test_kind"][1], kind_floors),
        "iot": summary(results["iot"], sets["iot"][1], floors),
    }
    out["test"]["changed_by_rotating"] = statistics.fmean(
        a["top"] != b["top"] for a, b in zip(test, results["test_rotated"])
    )
    for unseen in (False, True):
        group = [r for r in test if r["unseen_speaker"] == unseen]
        out["test"]["unseen" if unseen else "seen"] = {"n": len(group), "accuracy": accuracy(group)}

    def version(n: int, in_order: bool) -> dict:
        keep = [
            i
            for i, r in enumerate(length)
            if r["n_options"] == n and r["letters_in_order"] == in_order
        ]
        return summary([length[i] for i in keep], [sets["length_test"][1][i] for i in keep], floors)

    out["length"] = {n: version(n, True) for n in LENGTHS}
    out["length_8_random_letters"] = version(8, False)
    own_floors = ({action: 1 for action in ACTIONS}, {})  # every action equally likely
    for name in OWN:
        if name in results:
            out[name] = summary(results[name], sets[name][1], own_floors)
    return out, results


def line(name: str, s: dict) -> str:
    return (
        f"{name:28} n {s['n']:5,}  accuracy {s['accuracy']:6.1%} (±{s['margin']:.1%})  "
        f"intent {s['accuracy_intent']:6.1%}  none {s['accuracy_none']:6.1%}  "
        f"Brier {s['brier']:.3f}  calibration error {s['calibration_error']:.3f}  "
        f"chance {s['chance']:5.1%}  blind floor {s['blind_floor']:5.1%}"
    )


def report(name: str, out: dict) -> None:
    print(name)
    test = out["test"]
    print(line("test, 4-8 options", test))
    print(
        f"{'':28} changed by rotating {test['changed_by_rotating']:.1%}; "
        f"seen speakers {test['seen']['accuracy']:.1%} (n {test['seen']['n']}), "
        f"unseen {test['unseen']['accuracy']:.1%} (n {test['unseen']['n']})"
    )
    print(line("test, renamed (held out)", out["test_renamed"]))
    print(line("test, kind of request", out["test_kind"]))
    print(line("iot (held out), 4-8", out["iot"]))
    for n, s in out["length"].items():
        print(line(f"length test, {n} options", s))
    print(line("length test, 8, random letters", out["length_8_random_letters"]))
    for set_name, label in OWN.items():
        if set_name in out:
            print(line(label, out[set_name]))


def plot_lengths(outs: dict[str, dict], path: Path) -> None:
    fig = Figure(figsize=(7, 4.2), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax, "Accuracy by number of options, letters A, B, C (500 test recordings)", "options")
    for i, (name, out) in enumerate(outs.items()):
        lengths, colour = out["length"], SERIES[i]
        accuracies = [lengths[n]["accuracy"] for n in LENGTHS]
        margins = [lengths[n]["margin"] for n in LENGTHS]
        ax.plot(LENGTHS, accuracies, color=colour, marker="o", label=name)
        ax.fill_between(
            LENGTHS,
            np.subtract(accuracies, margins),
            np.add(accuracies, margins),
            color=colour,
            alpha=0.15,
            linewidth=0,
        )
        random_letters = out["length_8_random_letters"]
        ax.errorbar(
            [8 + 0.4 * i],
            [random_letters["accuracy"]],
            yerr=[random_letters["margin"]],
            color=colour,
            marker="s",
            markerfacecolor=SURFACE,
            linestyle="none",
            label=f"{name}: 8 options, random letters",
        )
    lengths = next(iter(outs.values()))["length"]
    ax.plot(
        LENGTHS,
        [lengths[n]["blind_floor"] for n in LENGTHS],
        color=MUTED,
        linestyle="--",
        label="blind floor",
    )
    ax.plot(
        LENGTHS, [lengths[n]["chance"] for n in LENGTHS], color=MUTED, linestyle=":", label="chance"
    )
    ax.set_xticks(LENGTHS)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(
        frameon=False, fontsize=7, labelcolor=TEXT, loc="lower right", bbox_to_anchor=(1, 0.1)
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def mean_difference(a: np.ndarray, b: np.ndarray):
    """For paired_bootstrap: b's mean minus a's on the drawn items."""
    return lambda i: b[i].mean() - a[i].mean()


def paired(results: dict[str, dict]) -> dict:
    """Accuracy of head B minus head A on the same questions, with a 95% bootstrap interval."""
    out = {}
    for b, a in PAIRED:
        if a not in results or b not in results:
            continue
        print(f"{b} against {a}: accuracy difference, 95% interval")
        for name in PAIRED_SETS:
            if name not in results[a] or name not in results[b]:
                continue
            right_a, right_b = (
                np.array([r["correct"] for r in results[head][name]], float) for head in (a, b)
            )
            diff, low, high = paired_bootstrap(mean_difference(right_a, right_b), len(right_a))
            out[f"{b} vs {a}: {name}"] = {"difference": diff, "low": low, "high": high}
            print(f"  {name:12} {diff:+.1%}  [{low:+.1%}, {high:+.1%}]")
    return out


def renaming(results: dict[str, dict]) -> dict:
    """Each head's accuracy on the renamed test minus on the test: the same recordings and
    intents, only the option names differ."""
    out = {}
    print("renamed test against test: accuracy difference, 95% interval")
    for head, sets in results.items():
        right, right_renamed = (
            np.array([r["correct"] for r in sets[name]], float) for name in ("test", "test_renamed")
        )
        diff, low, high = paired_bootstrap(mean_difference(right, right_renamed), len(right))
        out[f"{head}: test_renamed vs test"] = {"difference": diff, "low": low, "high": high}
        print(f"  {head:28} {diff:+.1%}  [{low:+.1%}, {high:+.1%}]")
    return out


def main() -> None:
    floors = (answer_weights(load_split("train")), answer_rates(load_questions("train")))
    kind_floors = (counts(load_questions("train"), kind_of), {})
    rows = {name: question_set(name) for name in SETS + list(OWN)}
    trained = [(RANDOM_LETTERS_HEAD, "trained on random letters"), (HEAD, "trained on A, B, C")]
    heads = [zero_shot_head()] + [
        trained_head(path, label) for path, label in trained if path.exists()
    ]
    heads += [lora_head(*run) for run in LORA_RUNS if lora_ready(*run[:2])]
    outs, results = {}, {}
    for head in heads:
        root = head.get("vectors", VECTORS_DIR)
        names = SETS + [name for name in OWN if (root / name).exists()]
        sets = {name: (load_vectors(name, root)["hidden"], rows[name]) for name in names}
        outs[head["name"]], results[head["name"]] = evaluate(head, sets, floors, kind_floors)
    for head in heads:
        outs[head["name"]]["head"] = {
            "lambda": head.get("lambda"),
            "temperature": head["temperature"],
        }
    for name, out in outs.items():
        report(name, out)
    plot_lengths(outs, PLOTS / "choice_length.png")
    outs["paired"] = {**paired(results), **renaming(results)}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(outs, indent=2))


if __name__ == "__main__":
    main()
