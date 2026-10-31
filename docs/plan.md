# Plan

Last updated 2026-10-31, session 3.

## Goal

An open, Jev-style decision model that answers typed questions (choice, noul, score) about text, images and especially audio, built from a frozen pretrained multimodal model with small trained heads. Train it generally, with the domain supplied by each request, then use it for desktop voice control by prompt alone: from live microphone audio, decide while the user is still speaking whether they have finished and what they want.

Why this is worth doing (details in `research.md`): open audio decision models exist, but none handle streaming audio, few are calibrated, and there is no audio decision benchmark. Every existing "acts while you talk" harness transcribes first, so none of them hear tone of voice.

## Decisions so far

| Decision | Choice | Why |
|---|---|---|
| Backbone | Qwen2.5-Omni-3B Thinker, frozen | Same base as AudioJev and Toddler-Jev, so results compare directly. Its audio encoder attends in 2-second blocks, which suits streaming. Downside: non-commercial licence. For a release, consider Gemma 4 E4B (Apache 2.0) or Phi-4-multimodal (MIT), after checking whether their audio encoders can stream. |
| Readout | Answer codes through `AnswerCodeHead`, initialised from the output layer's rows for the code tokens | Works zero-shot from day one, and the same module is what gets trained later. |
| Codes | choice `A`–`Z` (≤26 options), noul `Yes`/`No`, score `0`–`9` (2–10 levels) | All verified to be single tokens in Qwen's tokenizer. |
| Request format | Jev's (`state`, `questions: {id: {type, instructions, criteria}}`), plus `audio` and `images` | Drop-in replacement for Jev in existing harnesses. |
| Confidence | TypeSafe's published formulas, taken from `../decision-bert/docs/research.md` | Matches Jev's output fields. The user chose to start fresh from decision-bert apart from these. |
| Prompt order | state, images, audio, question | Later, state and media can be cached so only the question reruns. |
| Passes | One forward pass per question | Simplest correct version; prefix caching comes with streaming. |
| Precision | bfloat16 on the Apple GPU (MPS) | The user's choice after the smoke comparison: twice as fast as float32 (81 vs 172 ms per question) at under half the memory (9.1 vs 22 GB); probabilities moved by at most 0.019 and no answer changed. Confirmed on the Smart Turn baseline: a full float32 run gives the same AUC and Brier score, P(finished) moves by a median of 0.005 per clip and 24 of 1,000 answers change, at 2.4 times the time per question. |
| Head precision | The answer-code heads run in float32, whatever the body runs in; the hidden state is cast up before the multiply | With bfloat16 heads the logits themselves are rounded, to steps of 0.125 at their size (16 to 32), so 119 of 1,000 Smart Turn answers tied at exactly 0.5 and the ≥ 0.5 rule counted every tie as Yes. float32 heads cost nothing measurable. Heads that get trained are kept in float32 anyway. |
| Weights | Thinker shards 1–2 only, in a local folder with a trimmed index | Shard 3 is only the Talker and speech decoder. |
| Desktop states | Built, not found: commands and states are joined through the command's target. Snapshots of the user's Mac come from JXA via `osascript` (`data/desktop/capture.py`) | No dataset pairs spoken commands with screen states. JXA is built in; it needs Accessibility permission for window titles and Automation permission for Safari. |
| State contents | Real app names as reported (`Code`), Safari's tabs under Safari's windows, domains instead of URLs, a visible flag per window; recency later. Only general, deterministic processing: no mappings for particular apps or titles | Real desktops are messy and the model has to cope with that. A harness sends the reported names, so spoken names ("VS Code") belong in the command generator. Domains are what people say and cost fewer tokens. Accessibility only sees windows on the current Space, while Safari reports all of its own. |
| Code layout | `src/decision_omni/model/` for the model; `src/decision_omni/data/<source>/` (`desktop/`, `slurp/`) for everything about one data source, with runnable scripts beside their modules (run with `python -m` from the repo root); the root `data/` for data files only | The user wants data code kept apart from model code, and grouped by source rather than by collection versus processing. |
| SLURP split | SLURP's official sentence split is the main test. Drop `train_synthetic` records whose ID or sentence is in devel or test. Hold out about 10% of speakers from training and report them separately as unseen voices. Rebuild intents as `scenario_action` (60 intents) | The official split keeps our numbers comparable with published ones. `train_synthetic` contains 1,889 of the 2,974 test sentence IDs. 136 of the 142 test speakers also appear in train, and unseen voices are closest to how the model will do on the user's voice. The `intent` field holds only the action in 229 records. |
| SLURP questions | One `choice` per recording, "What does the speaker want?": 4–8 options, raw intent names without descriptions, intents shuffled with `none_of_these` last, distractors drawn in proportion to how often each intent is the answer in train, the right intent left out in 15% of questions, seeded by audio path (`data/slurp/questions.py`) | No intent-to-description mapping exists (the user's rule: raw names unless one does). Drawing distractors from the answer distribution keeps blind guessing at chance on test (17.2% against 17.7%); half same-scenario distractors would let a blind guess reach 52.6%. Without "none" answers the model would learn to ignore that option. |
| Smart Turn sample | 1,000 of the 5,367 real (not synthetic) English test clips, the same fraction from each source and label, seed 0 (`data/smart_turn/sample.py`). The model hears each full clip | The user's choice: the label is about the whole clip, and our model takes long audio. Smart Turn only ever reads the last 8 s (it front-pads shorter clips with zeros, in training and test), and 640 of the 1,000 clips are longer than that, so a comparison with Smart Turn's own numbers has to allow for our model hearing more context. |
| Cutoffs | Report accuracy at 0.5. Fix the zero-shot model's shift towards No by training (cross-entropy on the codes, then temperature scaling on held-out data), not by moving the cutoff | The user's choice. A cutoff moved to suit the model only trades early cut-offs for late ones and leaves the ranking (AUC) as it is; training can fix the offset, the spread and the ranking. A harness may still pick its own cutoff from calibrated probabilities, for example to cut people off less often. |
| NISQA questions | All 712 clips of the three public test sets, German included. One `score` question, "How would you rate the overall quality of this speech?", with the listeners' five levels (0 Bad … 4 Excellent), so score + 1 is on the MOS scale; asked again with the levels reversed. Main metrics: Pearson correlation and raw RMSE, per clip and per condition | The question is about how the speech sounds, not the words, and LIVETALK is the only set of real calls. The listeners' own levels ask the model the question they answered. NISQA papers fit a line from predictions to MOS before RMSE; we don't, for the same reason as the cutoffs, and the correlation already ignores offset and scale. The model resamples to 16 kHz, so it can't hear anything above 8 kHz: a ceiling for conditions that differ only in high frequencies. |

## Milestone 1: zero-shot, Jev-compatible model with a baseline (done)

Done when:
- A Jev-format request with audio returns valid answers for all three types.
- A baseline table exists with accuracy, Brier score, position bias (rotate the options and count changed answers) and time per request on the M5 Max, for:
  - choice: SLURP test clips, picking the intent from 4–8 shuffled options with distractors;
  - noul: about 1,000 Smart Turn test clips, "has the speaker finished?";
  - score: NISQA speech-quality ratings.

Status:
- [x] Repo, Python 3.12 environment (uv), unit tests for schema, confidence, heads and prompts.
- [x] Code in `src/decision_omni/model/`, including `smoke.py`. Written before the lesson rule in AGENTS.md; the user reviewed it and confirmed they understand it in session 2.
- [x] Tokenizer checks: every code is a single token, and the chat template puts state, image, audio and question in the intended order.
- [x] Weights download: both Thinker shards finished 2026-10-29; sizes and SHA-256 match Hugging Face.
- [x] Load check: `Qwen2_5OmniThinkerForConditionalGeneration` loads straight from the two-shard folder with 0 missing and 0 unexpected keys, so no fallback is needed. 4.70B parameters (audio encoder 638M, vision encoder 669M, language model 3,086M including input embeddings, `lm_head` 311M, not tied to the input embeddings). 9.46 GB on MPS in bfloat16; `DecisionModel.load` takes about 4 s. The Talker-config warnings about token IDs outside an 8,448-token vocabulary are harmless.
- [x] Smoke test: direction right, absolute values off. "Open the" vs "Open Spotify.": P(finished) 0.20 vs 0.32, progress score 1.00 vs 1.62 (a full command should be near 3), intent A at 0.56 vs 0.97. The answer codes hold 95–100% of the full-vocabulary probability, so the prompt format works. About 240 ms per question after the first request (the first, 2.3 s for 3 questions, includes GPU warm-up). Two `say` clips are not evidence of accuracy; the baseline is.
- [x] Compare bfloat16 against float32 on the 6 smoke passes: largest probability difference 0.019 (on the score question), no top answer changed, score values within 0.015. bfloat16 81 ms per question and 9.1 GB; float32 172 ms and 22 GB (converted on the GPU after loading in bfloat16, to avoid a 38 GB peak; the Mac has 48 GB). The user chose bfloat16.
- [x] Download the datasets with `src/decision_omni/data/download_data.sh` (log in `data/download.log`): SLURP text, real and synthetic audio; Smart Turn v3.2 test and train; NISQA, all extracted. Finished 2026-10-30 02:16, under 3 hours. Five files resumed after dropped connections, and all five match Hugging Face's SHA-256.
- [x] SLURP choice baseline: `model/evaluate.py` on 500 test questions (seed 0), each asked as generated and with its intents rotated; per-question results in `artifacts/baseline_slurp.jsonl`.
- [x] Smart Turn "finished?" baseline (noul).
  - [x] Sample: `data/smart_turn/sample.py` writes 1,000 clips to `data/smart_turn/test_sample/` plus a manifest, `test_sample.jsonl`; two runs give identical files. Blind baselines (AUC): clip length 0.54, trailing silence 0.50. 69% of clips have no trailing silence for either label, and finished and unfinished clips end at the same loudness (median −33 and −32 dB below the loudest frame), so the clips are cut at the speech and silence is no shortcut. Only in `human_5` (75 clips) does length give the label away: unfinished clips are longer (median 5.0 s against 3.5 s), AUC 0.20.
  - [x] Evaluation: `model/evaluate_smart_turn.py` asks every clip "Has the speaker finished their turn?" and the opposite, "Is the speaker going to say more?", with what Yes and No mean spelled out; per-clip results in `artifacts/baseline_smart_turn.jsonl`. `brier`, `calibration_error` and `auc` now live in `model/metrics.py`.
- [x] NISQA speech-quality baseline (score).
  - [x] Loader: `data/nisqa/load.py` reads the 712 clips of the three public test sets (FOR 240 and P501 240 in English, LIVETALK 232 in German, from real calls), 178 conditions of about 4 clips each; no audio missing. MOS (1–5) is the average of 24–31 listener ratings per clip and is known to about ±0.13 (listener spread over √votes). Blind baseline, always the set's own average MOS: RMSE 0.87–1.02, 0.95 overall.
  - [x] Evaluation: `model/evaluate_nisqa.py` asks every clip with the levels in order and reversed; per-clip results in `artifacts/baseline_nisqa.jsonl`. `pearson` and `rmse` added to `model/metrics.py`.
- [x] Float32 check on Smart Turn (`evaluate_smart_turn.py --float32`, results in `artifacts/baseline_smart_turn_float32.jsonl`). AUC 0.627 against 0.628 and Brier 0.482 against 0.481, but accuracy at 0.5 fell from 58.1% to 56.3%, with 76 answers flipped. 69 of the flips had been exactly 0.5 in bfloat16: P(finished) took only 25 distinct values there, because the heads rounded the logits to steps of 0.125.
  - [x] Fix: the heads now run in float32 (`model/heads.py`). Against full float32, 24 answers differ and P moves by a median of 0.005 (at most 0.029), at no cost in speed.
  - [x] Reran all three baselines with float32 heads; the table below is from those runs. Smart Turn changed most (accuracy 58.1% → 55.9%). SLURP's top answers are unchanged. NISQA's answers in order are unchanged, but 34 reversed answers had been ties between Fair and Poor, so the reversed check changes 12.6% instead of 17.4%.

Baseline (zero-shot, bfloat16 body with float32 heads, M5 Max):

| Task | n | Accuracy | Chance | Brier | Calibration error | Changed by rotating or rewording | Time per question |
|---|---|---|---|---|---|---|---|
| SLURP intent, 4–8 options | 500 | 75.6% (±3.8) | 17.6% | 0.311 | 0.072 | 10.4% | 90 ms median |
| Smart Turn "finished?", full clips | 1,000 | 55.9% (±3.1) | 50.7% | 0.481 | 0.035 | 45.7% | 135 ms median |
| NISQA speech quality, 5 levels | 712 | 31.5% (±3.4) | 20.0%; always "Fair" 31.2% | 0.846 | 0.229 | 12.6% | 119 ms median |

Chance is 1/K for choice and score and the commoner label for noul. For score, accuracy is the top level against MOS rounded to the nearest level, and Brier is against that level. Brier sums over all answers, so for noul it is 2(p − y)² and always answering 0.5 scores 0.5. For noul, "rewording" means asking the opposite question; a change is both answers Yes or both No.

SLURP details:
- **Accuracy by case:** 84.6% when the answer is an intent, but only 21.1% when it is `none_of_these`. With the right intent missing, the model usually picks a near option or `general_affirm`; it gives "none" 0.21 on average.
- **Seen and unseen speakers:** 75.9% against 72.5%, but unseen is only 51 questions (±12), so the sample can't tell them apart.
- **Calibration:** the 276 answers at 0.95 or more are 98% right. Lower down it is overconfident: 0.5–0.8 states 65% and gets 53%; below 0.5 states 38% and gets 16%.
- **Position bias:** the answers that change when the options are rotated are low-confidence (0.44 on average) and mostly wrong (17% right).
- **Where it fails:** `general_quirky` (chit-chat) causes many errors, because the raw name says little about what belongs in it.

Smart Turn details:
- **It hedges.** 69.8% of P(finished) values are between 0.4 and 0.6 (median 0.45), so the Yes and No logits differ by less than 0.41. Mean P(finished) is 0.47 on finished clips and 0.43 on unfinished: the order is mostly right (AUC 0.628) but the values are bunched up and shifted towards No.
- **Accuracy by label:** 28.2% on finished clips and 82.8% on unfinished, so 17.2% of unfinished clips would be cut off too early.
- **Calibrated but not sharp:** calibration error 0.035, because it says about 0.45 and is right about that often, while the Brier score of 0.481 is barely better than always answering 0.5.
- **Opposite question:** no lean towards Yes on average (P(finished) + P(more) = 0.99). Contradictions are about as common far from 0.5 as near it: 46% of clips within 0.05 of 0.5 contradict, 44% beyond 0.1 (with bfloat16 heads it looked like 55% against 35%, because ties at 0.5 counted as Yes on both questions). Asked the opposite way the model ranks better (AUC 0.698), and averaging P(finished) with 1 − P(more) gives 0.784 (59.9% at 0.5).
- **Longer clips do better:** AUC 0.702 over 8 s against 0.537 up to 8 s. Within `liva_1` alone it is 0.702 against 0.543, so it isn't only the source, but only 75 `liva_1` clips are 8 s or shorter. Within `liva_1`, P(finished) correlates only −0.12 with clip length, so the model isn't reading length.
- **By source (AUC):** `liva_1` 0.679 (713 clips), `human_5` 0.590 (75), `human_convcollector_1` 0.557 (17), `midcentury_1` 0.515 (195), the short clips, at chance.
- **Time** grows with clip length: 91 ms median under 4 s, 148 ms for 12–17 s clips.
- **Not yet compared with Smart Turn on the same clips.** An outside benchmark puts it at 94% accuracy. To compare properly, run Smart Turn on these 1,000 clips (its last 8 s); this fits milestone 2.

NISQA details:
- **No usable signal.** Correlation with MOS 0.131 per clip and 0.204 per condition; RMSE 1.077 per clip against 0.954 for always predicting the average MOS. By set, per condition: FOR 0.363 (the only faint signal), LIVETALK 0.162, P501 −0.047.
- **It always says "Fair":** top level on 707 of 712 clips, so accuracy (31.5%) and within one level (82.0%) match always answering "Fair" (31.2%, 81.9%). Predicted MOS is 3.05–3.12 in every MOS band from 1 to 5; its spread is 0.15 against 0.95 for MOS.
- **Offset:** predictions are 0.52 too high on average (3.10 against 2.59). With that offset removed RMSE is 0.946, the same as the fixed guess.
- **Overconfident:** 0.54 on "Fair" on average but right 31% of the time (calibration error 0.229), unlike Smart Turn, where it hedged honestly.
- **Pulled towards code numbers:** with the levels reversed it still picks code 2 (625 clips) or code 3, now "Poor" (87), and its prediction drops on every clip, by 0.40 on average. Averaging both orders gives a correlation of 0.181.
- **Why (untested):** the audio encoder comes from Whisper, trained to transcribe through noise and codecs, so its features may drop what NISQA measures; or the information is there and the language model never learned to say it. A probe tells which (see Later).

## Milestone 2: linear readout for "finished?"

Run Smart Turn's training clips through the frozen model once and save vectors at three points: the audio encoder output (1280 numbers), after the projection into the LLM (2048), and the LLM's last layer (2048). Fit logistic regression at each and compare against Smart Turn and milestone 1's zero-shot answer. This shows whether the model hears that someone has finished, and where in the network, which decides whether LoRA is needed and how much data training will take.

## Milestone 3: train the answer-code head on SLURP

Convert SLURP into typed questions: shuffle and reword options, add distractors, put candidates in the state, always include "none of these". Train with cross-entropy, then fit a temperature on held-out data. Hold out one SLURP scenario entirely and test it by prompt only, as the first check that prompt specialisation works. Add LoRA only if milestone 2 shows the LLM isn't passing the signal through. A rented GPU is probably worth it here.

## Later (order not fixed)

- Cut-off clip data: forced alignment (for example WhisperX) on SLURP, STOP and Audio2Tool, cut at word boundaries, soft labels that include "can't tell yet" (see In-CLINC in `research.md`).
- Correction data ("open Slack, no, Spotify"): scripted, recorded or synthesised.
- Our own benchmark: a few hundred real desktop commands with word timings, measuring time to the correct action against how often it acts too early.
- Streaming: cache state and media, append audio chunks, run only the question tokens per update; trim the processor's 30,000-column audio padding.
- Calibration per question type, and consistency checks across related questions.
- State formats (indented JSON, compact JSON, the indented list in `data/desktop/state.py`): compare with the frozen body first, then with LoRA, then with full fine-tuning if LoRA still suffers. Train on a mix so the model doesn't depend on one format.
- A desktop harness that uses the model by prompt.
- Speech-quality probe: save vectors for NISQA's training clips (11,020, about 5 votes each, so labels known to about ±0.28) at the same three points as milestone 2, fit a linear readout to MOS, and test on the 712 test clips. If quality is readable at the last layer, train the score head on NISQA; if only at the encoder, that needs LoRA, as for "finished?"; if nowhere, this encoder can't hear quality, and the score type needs a test on something the model does encode (for example how much of a command has been said). It reuses milestone 2's code, so it could join that milestone.
- Speed and size (the user wants to try quantization), after the baseline table exists so accuracy loss can be measured: first profile one request to see where the 81 ms goes (processor, audio encoder, language model, audio padding); then try 8-bit and 4-bit weights and compare against the bfloat16 baseline. Within PyTorch: torchao or optimum-quanto; check their Apple GPU support first. MLX and llama.cpp have faster 4- and 8-bit Apple GPU kernels but would mean porting.

## Next session

1. Milestone 1 is done (see the table; the float32 check led to float32 heads and a rerun of all three baselines). Next: milestone 2, the linear readout for "finished?".
2. Desktop states, done in session 2: `snapshot_desktop()` (2.9 s), `desktop_state()` and `format_desktop_state()` (250 tokens as a list against 559 as indented JSON on the user's Mac), and `data/desktop/collect.py`, which saves raw snapshots plus one PNG per display (about 2 MB) every 5 minutes, skipping locked or unchanged screens. The user is running it for a few days.
3. SLURP, done in session 2: `data/slurp/load.py` loads the splits and `metadata.json`; the counts and traps are in `research.md`, and the split is in the decisions table. `data/slurp/split.py` builds the split, refuses to run if anything leaks, and writes it to `data/slurp/split/` (seed 0; two runs give identical files). Held-out speakers are sampled per group (FE, FO, ME, MO, UNK), because a plain random draw picked 3 women out of 14. Train has 103,902 recordings (46,078 real, 57,824 synthetic) from 19,735 sentences and 154 speakers; devel 8,690; test 13,078, of which 1,109 are by the 13 held-out speakers. The rules removed 11 train sentences that repeat devel or test text, 4,002 of 19,711 synthetic sentences, and 9% of real train recordings (by held-out speakers). Open: synthetic recordings are 56% of train, so training needs a decision on how much weight they get compared with real ones. `data/slurp/questions.py` turns every split row into a `choice` question and writes them to `data/slurp/questions/` (see the decisions table); it prints blind baselines each run.

## Open questions

- Does the Thinker drop the audio padding (via `feature_attention_mask`) before the encoder runs?
