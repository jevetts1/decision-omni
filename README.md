# decision-omni

A model that answers typed questions about audio, text and images. You ask "has the speaker finished?" or "which of these actions do they want?" and get back an answer with a probability.

The goal is desktop voice control that decides what you want while you're still speaking. It currently works on whole recordings. Streaming isn't built yet.

## How it works

The base is [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) with its weights frozen. A LoRA adapter and three small heads are trained on top, one head for each question type:

| Type | Answer |
|---|---|
| `choice` | One of up to 26 options |
| `noul` | Yes or no |
| `score` | A level on a scale of 2 to 10 |

## Results

"Has the speaker finished?", compared with [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) on the same clips (AUC, higher is better):

| Clips | This model | Smart Turn |
|---|---|---|
| Cut at a pause | **0.907** | 0.683 |
| Cut mid-speech | **0.990** | 0.877 |
| Speaker trails off | 0.997 | 0.989 |

The test clips come from the same sources as the training clips, which favours this model.

Picking the right command from 4 to 8 options on [SLURP](https://github.com/pswietojanski/slurp):

| Commands | Before training | After |
|---|---|---|
| Kinds seen in training | 78.6% | **92.6%** |
| Smart home, never trained on | 80.0% | **86.5%** |

## Example

```python
from decision_omni.model.decision_model import DecisionModel

model = DecisionModel.load()
response = model.decide({
    "state": {"focused_app": "Finder"},
    "audio": "command.wav",
    "questions": {
        "finished": {"type": "noul", "instructions": "Has the speaker finished their command?"},
    },
})
print(response["answers"])
```

This runs the untrained heads. The trained weights aren't published.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). It has been run on an Apple silicon Mac, where the model takes about 9 GB of memory.

```sh
uv sync --extra dev
uv run pytest
```

`src/decision_omni/data/download_data.sh` downloads most of the training data, about 121 GB.

## Code

| Path | Contents |
|---|---|
| `model/` | The model, heads, prompts and LoRA |
| `data/` | One folder per dataset, from download to questions |
| `experiments/` | Training and evaluation, by task |
| `harness/` | Desktop recording, hotkey and actions |

All of these are in `src/decision_omni/`.

## Notes

- [Plan](docs/plan.md): decisions, experiments and full results
- [Research](docs/research.md): related work and datasets
- [Concepts](docs/concepts.md): the machine learning ideas used

Qwen2.5-Omni-3B has a non-commercial licence.
