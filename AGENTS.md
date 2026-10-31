# decision-omni

An open, Jev-style decision model: typed questions (choice, noul, score) about text, images and audio, answered by a frozen Qwen2.5-Omni-3B Thinker with small heads. The long-term aim is deciding from live microphone audio while someone is still speaking.

## How we work: lessons

The user is building this to understand every part of it, so each step is a lesson and the code is its by-product.

- Take one step at a time: one function, one data processing step, or one experiment. Before writing it, say what it will do and why. After writing it, walk through it with the user and wait for their go-ahead before starting the next.
- Build only the step the user agreed to. When you can see the next step, propose it.
- Explain each machine learning practice the first time it appears: what it is, why it fits here, what goes wrong without it, and how we will check it worked. Losses, metrics, calibration, normalisation, data splits, sampling, augmentation and precision choices all count.
- Explain each data processing step the same way, and run it on a real example so the user sees the actual shapes and values.
- A step is complete when the user confirms they understand it.
- Keep functions small and plainly named, so each can be read and explained in one sitting.

## Docs

- `docs/plan.md`: goal, decisions with reasons, milestones and current status. Read it at the start of every session; update it whenever a step finishes or a decision changes.
- `docs/research.md`: the field (Jev, open decision models, voice harnesses, turn detection, backbones, datasets) with sources. Read it when choosing a model, dataset or method, or when the user asks why we chose one.
- `docs/concepts.md`: the ML concepts already explained to the user. Read it before explaining something, so new explanations build on the same terms; add a concept once the user has understood it.

## Code layout

- `src/decision_omni/model/`: the decision model a harness imports (model, heads, prompts, schema, LoRA). Experiment code lives in `experiments/`.
- `src/decision_omni/experiments/<task>/`: the scripts for one question task across milestones (`choice/` SLURP intents, `turn/` Smart Turn "finished?", `quality/` NISQA).
- `src/decision_omni/tools/`: what every experiment shares: metrics, plot style, saved vectors, tracking.
- `src/decision_omni/data/<source>/`: everything for one data source, from gathering to examples (`desktop/`, `slurp/`). Code that spans sources sits directly in `data/`, like `download_data.sh`.
- Runnable scripts sit beside the modules they use. Run them from the repo root (`python -m decision_omni.experiments.choice.train_head`), because paths such as `data/` and `models/` are relative to it.
- The root `data/` folder holds data files only, in the same per-source folders.
- Training scripts log to TensorBoard through `tools/tracking.py`, one run per folder in `runs/`; the user views them with `uv run tensorboard --logdir runs` at http://localhost:6006.

## Setup gotchas

- Weights live in `models/Qwen2.5-Omni-3B/` (git-ignored) and load with `DecisionModel.load("models/Qwen2.5-Omni-3B")`. Only the two Thinker shards are there: the third shard (Talker and speech decoder) is skipped on purpose, and `model.safetensors.index.json` is trimmed to the Thinker's tensors.
- The user's Wi-Fi is slow and drops. Download large files with `curl -C -` in a retry loop so they resume; `hf download` lost 2.3 GB of progress on a dropped connection.
- Qwen2.5-Omni-3B is under the Qwen Research License (non-commercial).
