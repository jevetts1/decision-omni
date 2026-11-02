"""Where a LoRA training step spends its time, before building the mixed training (milestone 4).

The mixed set is several times larger than SLURP's, so before sizing it this measures one
training question stage by stage, on the GPU, synchronising between stages:
- load: reading the audio file and resampling it to 16 kHz;
- features: the processor's mel features (padded to 30 s), part of "processor";
- processor: chat template, tokenising and features, moved to the GPU;
- encoder: the audio encoder alone (frozen: LoRA is only in the language model);
- forward / backward: the body with LoRA and the head, then backpropagation;
- step: the optimiser, once per 8 questions.

Two possible speed-ups are measured, not assumed:
- cached audio: the same forward and backward with the encoder's output passed in as embeddings
  (`cached_inputs`), as if it had been saved once per clip;
- batches: 2, 4 and 8 questions of similar audio length in one forward and backward, left-padded,
  checking that each question's hidden state matches its unbatched one.

Two kinds of question: SLURP commands (2-5 s) and Smart Turn clips (up to 30 s), since the
encoder's share should grow with the audio's length.

Memory: the first run swapped, because the Apple GPU allocator may grow to 1.7 times its
recommended 40 GB before raising an error. So a batch size stops early once the driver holds more
than MEMORY_LIMIT_GB, an out-of-memory error ends a batch size instead of the run (larger sizes
are then skipped), and results are saved after each phase. Run from the repo root with a hard cap of 0.7 x 40 GB:

    PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \
        python -m decision_omni.experiments.mix.profile

Results go to artifacts/profile_step.json.
"""

import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...data.choice import option_intents
from ...model.decision_model import load_audio
from ...model.prompts import CHOICE_CODES, NOUL_CODES, SYSTEM_PROMPT, question_text
from ...model.schema import parse_question
from ..choice.baseline import audio_path
from ..choice.cache import load_questions
from ..choice.train_lora import LEARNING_RATE, lora_model

OUT = Path("artifacts/profile_step.json")
SINGLE = 24  # questions timed one at a time, per kind
BATCHES = (2, 4, 8)
BATCHED = 32  # questions timed per batch size, per kind
SEED = 0
MEMORY_LIMIT_GB = 24  # a batch size stops once the GPU driver holds more than this


def timed(fn):
    """fn's result and the seconds it took, with the GPU's queued work finished on both sides."""
    torch.mps.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.mps.synchronize()
    return out, time.perf_counter() - start


def gpu_memory() -> dict[str, float]:
    """GB held by live tensors, and by the driver (live tensors plus the allocator's cache)."""
    return {
        "tensors_gb": torch.mps.current_allocated_memory() / 1e9,
        "driver_gb": torch.mps.driver_allocated_memory() / 1e9,
    }


def slurp_rows(n: int) -> list[dict]:
    rows = load_questions("train_regrouped")
    return random.Random(SEED).sample(rows, n)


def turn_rows(n: int) -> list[dict]:
    with open("data/smart_turn/questions/train.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return random.Random(SEED).sample(rows, n)


def row_audio(row: dict) -> np.ndarray:
    return load_audio(audio_path(row))


def prompt(model, row: dict) -> str:
    """The chat text `DecisionModel.inputs` builds for an audio question."""
    question = parse_question(row["question"])
    content = [
        {"type": "audio"},
        {"type": "text", "text": question_text(question, row.get("letters"))},
    ]
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    return model.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def batch_inputs(model, rows: list[dict], audios: list[np.ndarray]) -> dict:
    """The processor's tensors for several questions, left-padded so every last position is the
    question's own last token."""
    model.processor.tokenizer.padding_side = "left"
    inputs = model.processor(
        text=[prompt(model, row) for row in rows], audio=audios, return_tensors="pt", padding=True
    )
    return {
        name: value.to(model.device, model.dtype if value.is_floating_point() else value.dtype)
        for name, value in inputs.items()
    }


def encoder_output(model, inputs: dict) -> torch.Tensor:
    features = model.body.get_audio_features(
        inputs["input_features"], inputs["feature_attention_mask"]
    )
    return features.last_hidden_state


def cached_inputs(model, inputs: dict, audio: torch.Tensor) -> dict:
    """The same inputs with the encoder's output already in the embeddings, so the body skips the
    encoder. The token IDs and the audio mask still give the positions."""
    embeddings = model.body.get_input_embeddings()(inputs["input_ids"])
    _, _, audio_mask = model.body.get_placeholder_mask(
        inputs["input_ids"], inputs_embeds=embeddings
    )
    embeddings = embeddings.masked_scatter(audio_mask, audio.to(embeddings.dtype))
    kept = {k: v for k, v in inputs.items() if k != "input_features"}
    return {**kept, "inputs_embeds": embeddings}


def loss(model, rows: list[dict], hidden: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over the questions' own codes, from each row's last hidden state."""
    losses = []
    for row, h in zip(rows, hidden[:, -1]):
        if row["question"]["type"] == "choice":
            codes = [CHOICE_CODES.index(letter) for letter in row["letters"]]
            target = option_intents(row).index(row["answer"])
            logits = model.heads["choice"](h[None], codes)
        else:
            target = 0 if row["answer"] else 1  # Yes, No
            logits = model.heads["noul"](h[None], list(range(len(NOUL_CODES))))
        losses.append(F.cross_entropy(logits, torch.tensor([target], device=h.device)))
    return torch.stack(losses).mean()


def one_question(model, row: dict) -> dict[str, float]:
    """Seconds per stage for one question, then the same step with the encoder's output cached."""
    audio, load = timed(lambda: row_audio(row))
    _, features = timed(
        lambda: model.processor.feature_extractor(
            audio, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
        )
    )
    inputs, processor = timed(lambda: batch_inputs(model, [row], [audio]))
    with torch.no_grad():
        encoded, encoder = timed(lambda: encoder_output(model, inputs))
    value, forward = timed(lambda: loss(model, [row], model.body(**inputs).last_hidden_state))
    _, backward = timed(value.backward)
    cached = cached_inputs(model, inputs, encoded)
    value, forward_cached = timed(
        lambda: loss(model, [row], model.body(**cached).last_hidden_state)
    )
    _, backward_cached = timed(value.backward)
    return {
        "seconds_of_audio": len(audio) / 16000,
        "load": load,
        "features": features,
        "processor": processor,
        "encoder": encoder,
        "forward": forward,
        "backward": backward,
        "forward_cached": forward_cached,
        "backward_cached": backward_cached,
    }


def batch_step(model, rows: list[dict], audios: list[np.ndarray]) -> tuple[float, torch.Tensor]:
    """Seconds for the processor, forward and backward of one batch, and its last hidden states."""
    start = time.perf_counter()
    inputs = batch_inputs(model, rows, audios)
    hidden = model.body(**inputs).last_hidden_state
    loss(model, rows, hidden).backward()
    torch.mps.synchronize()
    return time.perf_counter() - start, hidden[:, -1].detach().float()


def single_hidden(model, row: dict, audio: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return model.body(**batch_inputs(model, [row], [audio])).last_hidden_state[0, -1].float()


def batch_size_run(model, rows, audios, order, size) -> dict:
    """Seconds per question at one batch size, stopping early once memory passes the limit."""
    seconds, gap, done, peak, stopped = 0.0, 0.0, 0, gpu_memory(), None
    try:
        for start in range(0, len(order), size):
            group = order[start : start + size]
            took, hidden = batch_step(model, [rows[i] for i in group], [audios[i] for i in group])
            seconds += took
            done += len(group)
            if size > 1 and start == 0:
                alone = torch.stack([single_hidden(model, rows[i], audios[i]) for i in group])
                gap = float((hidden - alone).abs().max() / alone.abs().max())
            model.zero_grad(set_to_none=True)
            peak = max(peak, gpu_memory(), key=lambda m: m["driver_gb"])
            if peak["driver_gb"] > MEMORY_LIMIT_GB:
                stopped = f"driver passed {MEMORY_LIMIT_GB} GB"
                break
    except RuntimeError as error:  # the Apple GPU raises a plain RuntimeError when out of memory
        if "out of memory" not in str(error):
            raise
        stopped = f"out of memory: {str(error).splitlines()[0]}"
    model.zero_grad(set_to_none=True)
    torch.mps.empty_cache()
    return {
        "seconds_per_question": seconds / done if done else None,
        "questions": done,
        "stopped": stopped,
        "relative_gap_to_unbatched": gap,
        "peak_memory": peak,
        "memory_after_empty_cache": gpu_memory(),
    }


def batches(model, rows: list[dict]) -> dict:
    """Seconds per question at each batch size, with rows grouped by audio length, and the
    largest gap between a batched hidden state and the same question asked alone."""
    audios = [row_audio(row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(audios[i]))
    out = {}
    for size in (1, *BATCHES):
        out[size] = result = batch_size_run(model, rows, audios, order, size)
        ms = result["seconds_per_question"]
        print(
            f"    batch {size}: "
            + (f"{ms * 1000:.0f} ms per question" if ms else "no batch finished")
            + f" over {result['questions']}, peak {result['peak_memory']['driver_gb']:.1f} GB"
            f" driver / {result['peak_memory']['tensors_gb']:.1f} GB tensors"
            + (f", stopped: {result['stopped']}" if result["stopped"] else ""),
            flush=True,
        )
        if result["stopped"]:
            break  # a larger batch would need more memory still
    return out


def optimiser_step(parameters) -> float:
    optimiser = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0)
    for parameter in parameters:
        parameter.grad = torch.zeros_like(parameter)
    _, seconds = timed(optimiser.step)
    _, seconds = timed(optimiser.step)  # the second step, once AdamW's state exists
    return seconds


def save(results: dict) -> None:
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))


def main() -> None:
    model, parameters = lora_model()
    results = {"model_memory": gpu_memory(), "optimiser_step": optimiser_step(parameters)}
    print(f"model loaded: {results['model_memory']}", flush=True)
    print(f"optimiser step {results['optimiser_step'] * 1000:.0f} ms (once per 8 questions)")
    for kind, rows in (
        ("slurp", slurp_rows(SINGLE + BATCHED)),
        ("turn", turn_rows(SINGLE + BATCHED)),
    ):
        one_question(model, rows[0])  # warm-up
        model.zero_grad(set_to_none=True)
        steps = []
        for row in rows[:SINGLE]:
            steps.append(one_question(model, row))
            model.zero_grad(set_to_none=True)
        means = {key: statistics.fmean(step[key] for step in steps) for key in steps[0]}
        results[kind] = {"stages": means, "memory": gpu_memory(), "batches": None}
        print(f"{kind}: " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()), flush=True)
        print(f"    memory after single questions: {results[kind]['memory']}", flush=True)
        save(results)
        results[kind]["batches"] = batches(model, rows[SINGLE:])
        save(results)


if __name__ == "__main__":
    main()
