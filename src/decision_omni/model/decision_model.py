"""A frozen Qwen2.5-Omni Thinker that answers typed questions through answer-code heads."""

import json
from pathlib import Path

import librosa
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import (
    AutoTokenizer,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

from .confidence import choice_confidence, score_confidence
from .heads import AnswerCodeHead
from .prompts import (
    CHOICE_CODES,
    NOUL_CODES,
    SCORE_CODES,
    SYSTEM_PROMPT,
    format_state,
    question_text,
)
from .schema import Choice, Noul, Question, Score, parse_question

DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-3B"
WEIGHTS_DIR = Path("models/Qwen2.5-Omni-3B")  # the local Thinker-only copy
SAMPLING_RATE = 16_000


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def single_token_ids(tokenizer, codes: list[str]) -> list[int]:
    ids = [tokenizer.encode(code, add_special_tokens=False) for code in codes]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"answer codes must be single tokens: {dict(zip(codes, ids))}")
    return [i[0] for i in ids]


def output_rows(codes: list[str], model_dir: Path = WEIGHTS_DIR) -> np.ndarray:
    """The output layer's rows for these single-token codes, read from the weights file without
    loading the model: [len(codes), hidden]. They are the untrained head's weights."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ids = single_token_ids(tokenizer, codes)
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(name for name in weight_map if name.endswith("lm_head.weight"))
    with safe_open(model_dir / weight_map[key], framework="pt") as f:
        return f.get_slice(key)[ids].float().numpy()


def load_audio(audio: str | Path | np.ndarray) -> np.ndarray:
    """A file path, or a mono waveform already at 16 kHz."""
    if isinstance(audio, np.ndarray):
        return audio.astype(np.float32)
    waveform, _ = librosa.load(audio, sr=SAMPLING_RATE, mono=True)
    return waveform


class DecisionModel(nn.Module):
    def __init__(
        self,
        thinker: Qwen2_5OmniThinkerForConditionalGeneration,
        processor: Qwen2_5OmniProcessor,
        model_id: str,
    ):
        super().__init__()
        self.body = thinker.model  # encoders + language model, without the output layer
        self.processor = processor
        self.model_id = model_id
        tokenizer = processor.tokenizer
        self.heads = nn.ModuleDict(
            {
                kind: AnswerCodeHead.from_lm_head(
                    thinker.lm_head, single_token_ids(tokenizer, codes)
                )
                for kind, codes in [
                    ("choice", CHOICE_CODES),
                    ("noul", NOUL_CODES),
                    ("score", SCORE_CODES),
                ]
            }
        )

    @classmethod
    def load(
        cls,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        choice_head: str | Path | None = None,
    ) -> "DecisionModel":
        """The frozen model with zero-shot heads, or with the choice head saved at
        `choice_head` (from `experiments/choice/train_head.py`)."""
        processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
        model = cls(thinker, processor, model_id)
        if choice_head is not None:
            model.heads["choice"] = AnswerCodeHead.load(choice_head)
        model = model.to(device or default_device()).eval()
        model.requires_grad_(False)
        return model

    @property
    def device(self) -> torch.device:
        return self.heads["choice"].weight.device

    @property
    def dtype(self) -> torch.dtype:
        """The body's precision, which inputs are cast to; the heads stay in float32."""
        return self.body.dtype

    @torch.inference_mode()
    def decide(self, request: dict) -> dict:
        """Answer a Jev-format request.

        Besides `state` and `questions`, a request may carry `audio` (a path, or a 16 kHz mono
        waveform) and `images` (a list of paths).
        """
        state = request.get("state")
        audio = load_audio(request["audio"]) if request.get("audio") is not None else None
        images = [Image.open(path).convert("RGB") for path in request.get("images", [])]
        answers = {
            question_id: self._answer(parse_question(raw), state, audio, images)
            for question_id, raw in request["questions"].items()
        }
        return {"answers": answers, "model": self.model_id}

    def _answer(self, question: Question, state, audio, images) -> dict:
        hidden = self._last_hidden_state(question, state, audio, images)
        match question:
            case Choice(_, criteria):
                p = self._probabilities("choice", hidden, len(criteria))
                names = list(criteria)
                return {
                    "type": "choice",
                    "choice": names[max(range(len(p)), key=p.__getitem__)],
                    "probabilities": dict(zip(names, p)),
                    "confidence": choice_confidence(p),
                }
            case Noul():
                p_yes, _ = self._probabilities("noul", hidden)
                return {"type": "noul", "noul": p_yes}
            case Score(_, criteria):
                p = self._probabilities("score", hidden, len(criteria))
                return {
                    "type": "score",
                    "score": sum(level * p_level for level, p_level in enumerate(p)),
                    "legend": criteria,
                    "probabilities": p,
                    "confidence": score_confidence(p),
                }

    def _probabilities(self, kind: str, hidden: torch.Tensor, n: int | None = None) -> list[float]:
        """Probabilities of the first n codes (all codes if None), in order."""
        codes = None if n is None else range(n)
        return self.heads[kind](hidden, codes).softmax(-1)[0].tolist()

    def _last_hidden_state(self, question: Question, state, audio, images) -> torch.Tensor:
        """Hidden state at the position where the answer code would be generated: [1, hidden]."""
        return self.body(**self.inputs(question, state, audio, images)).last_hidden_state[:, -1]

    def prompt(
        self, question: Question, state=None, n_images: int = 0, audio: bool = False, letters=None
    ) -> str:
        """The chat text for one question, with one placeholder per image and for the audio.

        The prompt runs state, then images, then audio, then the question, so later the state and
        media can be cached and only the question rerun. `letters` label a choice question's
        options (A, B, C... if not given), as in training with random letters.
        """
        content = []
        if state is not None:
            content.append({"type": "text", "text": f"State:\n{format_state(state)}\n"})
        content += [{"type": "image"} for _ in range(n_images)]
        if audio:
            content.append({"type": "audio"})
        content.append({"type": "text", "text": question_text(question, letters)})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

    def inputs(self, question: Question, state=None, audio=None, images=(), letters=None) -> dict:
        """The processor's tensors for one question, on the model's device and in its dtype."""
        text = self.prompt(question, state, len(images), audio is not None, letters)
        inputs = self.processor(
            text=text,
            audio=[audio] if audio is not None else None,
            images=images or None,
            return_tensors="pt",
        )
        return {
            name: value.to(self.device, self.dtype if value.is_floating_point() else value.dtype)
            for name, value in inputs.items()
        }
