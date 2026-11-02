"""A training question's inputs to the body, with the audio encoder's output read from a cache.

The audio encoder is frozen, so its output for a clip never changes. It is computed the first time
a clip is used, saved under data/encoder_cache/ at the audio's own path under data/, and read back
after that, by this run and later ones. The body then gets the prompt's token embeddings with the
cached audio already in place, plus the clip's mel-frame count, which it uses only for position
ids. Questions without audio (When2Call) skip all of this.

Check, from the repo root: `python -m decision_omni.experiments.mix.inputs` compares the cached
path with the full one `DecisionModel.inputs` takes, on real questions from every source.
"""

import json
from pathlib import Path

import torch

from ...model.decision_model import DecisionModel, load_audio
from ...model.schema import parse_question

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "encoder_cache"


def audio_file(row: dict) -> Path | None:
    """A question's audio file, or None for a text-only question. SLURP rows have no
    `audio_dir`."""
    if row.get("audio") is None:
        return None
    return Path(row.get("audio_dir", DATA_DIR / "slurp" / "audio")) / row["audio"]


def cache_path(audio: Path) -> Path:
    return CACHE_DIR / audio.relative_to(DATA_DIR).with_suffix(".pt")


@torch.no_grad()
def encode(model: DecisionModel, audio: Path) -> dict:
    """The encoder's output for one clip, [audio tokens, hidden] in bfloat16 on the CPU, and its
    mel-frame count. The processor makes the features, so they match inference exactly."""
    inputs = model.processor(
        text=model.processor.audio_token, audio=[load_audio(audio)], return_tensors="pt"
    )
    mask = inputs["feature_attention_mask"]
    features = inputs["input_features"].to(model.device, model.dtype)
    encoded = model.body.get_audio_features(features, mask.to(model.device)).last_hidden_state
    return {"features": encoded.cpu(), "frames": int(mask.sum())}


def cached_audio(model: DecisionModel, audio: Path) -> dict:
    """`encode`'s result, from the cache if it's there, otherwise computed and saved. Written to
    a temporary file first, so a run stopped mid-write can't leave a broken entry."""
    path = cache_path(audio)
    if path.exists():
        return torch.load(path)
    clip = encode(model, audio)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(clip, partial)
    partial.rename(path)
    return clip


def question_inputs(model: DecisionModel, row: dict, clip: dict | None) -> dict:
    """The body's inputs for one question: token ids, and their embeddings with the clip's
    encoder output in the audio positions."""
    question = parse_question(row["question"])
    text = model.prompt(
        question, row.get("state"), audio=clip is not None, letters=row.get("letters")
    )
    token = model.processor.audio_token
    if clip is not None:
        text = text.replace(token, token * len(clip["features"]), 1)  # as the processor does
    tokens = model.processor.tokenizer(text, return_tensors="pt")
    input_ids = tokens["input_ids"].to(model.device)
    embeddings = model.body.get_input_embeddings()(input_ids)
    inputs = {"input_ids": input_ids, "attention_mask": tokens["attention_mask"].to(model.device)}
    if clip is not None:
        audio_id = model.processor.tokenizer.convert_tokens_to_ids(token)
        positions = (input_ids == audio_id)[..., None].expand_as(embeddings)
        audio = clip["features"].to(model.device, embeddings.dtype)
        embeddings = embeddings.masked_scatter(positions, audio)
        inputs["audio_feature_lengths"] = torch.tensor([clip["frames"]], device=model.device)
    return inputs | {"inputs_embeds": embeddings}


CHECK_FILES = [
    "slurp/questions/train_regrouped",
    "audio2tool/questions/train",
    "when2call/questions/train",
    "smart_turn/questions/train",
    "slurp/questions/train_noul_argument",
    "nisqa/questions/train",
    "speechocean762/questions/train",
    "crema_d/questions/train",
]


@torch.no_grad()
def check(model: DecisionModel, per_file: int = 3) -> None:
    """Cached against full inputs on the first questions of each training file: the same token
    ids, and the largest gap between last hidden states relative to the largest value."""
    for name in CHECK_FILES:
        with open(DATA_DIR / f"{name}.jsonl") as f:
            rows = [json.loads(next(f)) for _ in range(per_file)]
        for row in rows:
            audio = audio_file(row)
            full = model.inputs(
                parse_question(row["question"]),
                row.get("state"),
                load_audio(audio) if audio else None,
                letters=row.get("letters"),
            )
            cached = question_inputs(model, row, cached_audio(model, audio) if audio else None)
            same_ids = torch.equal(full["input_ids"], cached["input_ids"])
            a = model.body(**full).last_hidden_state[0, -1].float()
            b = model.body(**cached).last_hidden_state[0, -1].float()
            gap = ((a - b).abs().max() / a.abs().max()).item()
            print(
                f"{name:<38} {full['input_ids'].shape[1]:>5} tokens  ids same {same_ids}  gap {gap:.2e}"
            )


if __name__ == "__main__":
    check(DecisionModel.load("models/Qwen2.5-Omni-3B"))
