# Research notes

Researched 2026-10-29. Most figures are self-reported by vendors or authors, and most papers are preprints from September–October 2026. Treat numbers as leads to check, not facts.

## Jev (TypeSafe AI)

- Launched 2026-09-15 as a "System One" model: a text state plus typed questions in, probabilities out, no generated text. Types: `choice` (up to 255 options), `score` (2–10 levels), `noul` (yes/no probability). Version 1.14 (2026-10-14) added experimental image input and `box` questions; one report says `box` always returns a box, even when the object is missing. [Launch post](https://typesafe.ai/blog/introducing-system-one-models-and-jev), [1.14](https://alternativeto.net/news/2026/10/typesafe-ai-ships-jev-1-14-with-new-box-type-composable-images-and-longer-context-length/)
- 70–500 ms per call, $0.042 per million input tokens, output free. Closed weights; available through TypeSafe's API and OpenRouter.
- Trained with "RLCD" (reinforcement learning for calibrated decisions); the method is unpublished.
- API: `POST /v1/systemone` with `{model, state, questions: {id: {type, instructions, criteria}}}`. TypeSafe's tips: write full questions, because the ID isn't sent; noul 0.5 means "can't tell", not "medium"; describe score levels as situations, not degrees; add an "other" option; extract numbers and compute in code; gate on confidence; pin the model version. [API guide](https://flaviocopes.com/jev/)
- TypeSafe lists nine weak spots ("jagged edges"), including arithmetic, dates, distraction by irrelevant context and contradictory answers across separately asked questions. [BenchLM](https://benchlm.ai/blog/posts/what-is-jev)

Independent evaluations:
- Zero-shot on 37 datasets: beats Qwen3.8-27B on 27 and Gemma-4-E4B on all 37. Choice probabilities are well calibrated; yes/no probabilities need a threshold tuned per task. [2609.37647](https://arxiv.org/abs/2609.37647)
- Decision gates: a fine-tuned DeBERTa-v3-large wins wherever labeled data exists. With a threshold set for 5% risk, 31% of out-of-scope requests still get through. A small intent model that escalates to Gemma-4-31B matches Gemma's accuracy at Jev's price. [2610.00346](https://arxiv.org/abs/2610.00346)
- Political science replications: accuracy close to LLMs, no cost advantage over GPT-6 Luna batch pricing; the main benefit is easy-to-parse probabilities. [2610.06625](https://arxiv.org/abs/2610.06625)
- Coherence: P(X) + P(not X) misses 1 by 0.064 on average, and three mutually exclusive labels sum to 1.14. The paper only measures this; nobody has repaired it. [2609.33209](https://arxiv.org/abs/2609.33209)

## Open decision models

Text:
- OpenJev (27B, CC BY-NC weights), Laya (0.4B), SemIf (reads answer probabilities from open models), Open-Jev LoRA adapters, a DeBERTa reproduction. [Comparison](https://huggingface.co/blog/sora-2/jev-ai-vs-djev-vs-laya-vs-openjev-vs-semif-which-d)
- Narrow Decision Models: blocks attention between options, so option order can't change the answer, and trains with proper scoring rules. [2610.25553](https://arxiv.org/abs/2610.25553)

Images (crowded):
- d3-ultra: vLLM Semantic Router with AMD; about 26B; text, images and video; box and track outputs; Apache-2.0. [i10X](https://i10x.ai/news/vllm-d3-ultra-27b-multimodal-decision-model)
- RBDash-Decision-v0.1: 27B; up to 4 images; a 255-code readout initialised from the LM head rows; temperature fitted on only 100 rows; Apache-2.0. [Card](https://huggingface.co/RBDash-Team/RBDash-Decision-v0.1)
- imajev: 2B/4B/9B Qwen3.5; about $676 of rented GPU time; one temperature per size; Apache-2.0; deliberately not trained on Jev outputs. [Repo](https://github.com/mohit67890/imajev)
- Also Liquid AI d1-3B, djev (DiffusionGemma), QEV-2B. Leaderboards: Jev Decision Index (vision board), Image JevBench.
- UniJev (text, images, video): RL-style calibration barely changes accuracy and has inconsistent effects on images; a supervised objective (Cora) lowers image and video calibration error. [2610.25784](https://arxiv.org/abs/2610.25784)

Audio (thin):

| Model | Base | Notes | License |
|---|---|---|---|
| [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) (Liquid AI) | 587M; 112M FastConformer audio encoder | ≤30 s of 16 kHz audio plus a text state in one request; trained on English requests spoken to an assistant; audio answers uncalibrated; no audio scores or speed published | LFM 1.0 |
| [AudioJev](https://arxiv.org/html/2610.01293v1) | Qwen2.5-Omni 3B, fully fine-tuned | Trained so answers stay the same when options are reordered; 62 ms per request; MMAU 68.9% | unclear |
| [AudioDecisionModel](https://www.mocomoco.ai/en/news/audiojev-audio-decision-model/) (mocomoco, also called AudioJev) | not stated | Japanese first; scores uncalibrated | open weights |
| [Toddler-Jev](https://huggingface.co/TeenageWorks/Toddler-Jev) | Qwen2.5-Omni-3B, frozen encoders + rank-16 LoRA + decision head (8.4M trained) | MMAU-mini 68.7%; 20k synthesized clips from 13 text datasets | Qwen Research |
| [Qwen-Audio-Jev](https://arxiv.org/html/2610.21614v1) | Qwen-Audio-3.1 | Streaming listed as future work | weights not mentioned |

None handle streaming audio. Liquid AI says "dedicated audio decision benchmarks are currently an open problem." Tazo Labs runs a closed early-access API for live call audio. Jev itself has no audio input.

## Acting while the user talks

The existing harnesses all work the same way: streaming speech recognition produces partial transcripts; each update, after a 200 ms pause, triggers one Jev call with 9–11 typed questions (`intent`, `target`, `complete`, `is_command`, `destructive`, `is_correction`...); hand-set thresholds then decide whether to act, wait, ask or ignore. Safe actions fire early, while destructive actions and free text wait for the final transcript. Jev takes about 300 ms per call at the median.

- [jev-voice-browser](https://github.com/moritzkremb/jev-voice-browser) (Chrome), [jev-voice-use](https://github.com/andrea-cappelluti/jev-voice-use) (whole Mac; 170/170 own cases), [Geltrax69/jev-voice](https://github.com/Geltrax69/jev-voice) (never compiled), [jev-voice-turn](https://github.com/dabit3/jev-experiments/tree/main/jev-voice-turn) (decides when you've finished: reply delay 1000 → 351 ms, simulated mic only), plus several Windows versions.
- [EarlyCommit](https://arxiv.org/abs/2610.20531) (robots): scores the command after every word with an open text encoder and acts once a calibrated probability passes a threshold; at 0.9 it is right at least 92% of the time it acts.

Gaps: nobody measures acting too early; thresholds are hand-set for one Jev version; undo is ad hoc; everything goes through a transcript (jev-voice-turn notes short commands like "open Slack" score too low on `complete` from text alone); everything goes through the cloud.

## Turn detection

- [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) (Pipecat): Whisper Tiny's encoder plus a classification layer, about 8M parameters; up to 8 s of 16 kHz audio in, P(finished) out; as little as 10 ms on some CPUs; 23 languages; BSD-2; training data on Hugging Face. One outside benchmark: 94% accuracy with 1% of turns cut off too early. [Speko](https://benchmarks.speko.ai/blog/voice-agent-turn-taking-benchmark)
- [LiveKit Turn Detector v1.0](https://livekit.com/blog/solving-end-of-turn-detection) combines the words with the sound of the voice; v1-mini is open-weight.
- Tone carries the signal: pitch falls at the end of a finished turn and holds or rises mid-thought (Speko).
- Speech models know more than they say: a linear classifier on the hidden state beats the generated answer by 27.8 points on emotion. [2608.06409](https://arxiv.org/abs/2608.06409)

## Backbones with text, audio and image input

| Model | Size | License | Notes |
|---|---|---|---|
| Qwen2.5-Omni-3B | 3B LLM | Qwen Research (non-commercial) | Our choice; audio encoder attends in 2 s blocks |
| Gemma 4 E4B | ~4.5B | Apache 2.0 (per one listing) | Audio only in the small Gemma 4 sizes |
| Phi-4-multimodal | 5.6B | MIT | |
| LFM3-Omni-2B (Liquid AI, 2026-10-27) | 2B | LFM Open License v1.0 | Same family as d1; also takes video |

Qwen2.5-Omni-3B facts ([report](https://arxiv.org/html/2503.20215), [config](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/raw/main/config.json)): the audio encoder starts from Whisper-large-v3 (32 layers, 1280 wide); the vision encoder comes from Qwen2.5-VL (675M parameters, 1280 wide); both project to the LLM's 2048; the LLM has 36 layers and a 151,936-token vocabulary. Pretraining stage 1 froze the LLM while training the encoders; stage 2 trained everything.

## Datasets

| Dataset | What | Size | License | Use |
|---|---|---|---|---|
| [Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) | Speech labelled finished / not finished in 23 languages; a `synthetic` column marks TTS clips | train 270,946 clips (41 GB), test 31,527 (4.8 GB) | CC BY 4.0 | Timing |
| [SLURP](https://github.com/pswietojanski/slurp) | Commands to a home assistant: one record per sentence with scenario, action, targets as word spans, and each take on two microphones; `metadata.json` gives the speaker per recording | ~72k recordings; real audio 3.9 GB, synthetic 2.8 GB | text CC BY 4.0, audio CC BY-NC 4.0 | Grounding, cut-off clips |
| [STOP](https://ar5iv.labs.arxiv.org/html/2207.10643) (Meta) | Spoken commands with nested intents; also a synthetic-voice version | 51 GB archive | check | Grounding |
| [Audio2Tool](https://arxiv.org/abs/2604.22821) | Spoken queries mapped to tool calls (car, home, wearables) | ~30k | check | Grounding |
| [Speech-MASSIVE](https://arxiv.org/pdf/2408.03900) | SLURP-style commands in 12 languages | | CC BY-NC-SA | Multilingual grounding |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) (text) | 1M+ commands in 52 languages, to speak with TTS | 1M+ | CC BY 4.0 | Grounding coverage |
| [AudioMCQ](https://github.com/inclusionAI/AudioMCQ) | Multiple-choice audio questions | 571k | check | Breadth |
| [AudioDER](https://arxiv.org/html/2606.14591v1) | Reasoning over sound, speech and music | ~191k | says open | Breadth |
| Clotho-AQA, NSynth, MELD, VoxCeleb, ESC-50 | Sound, music, emotion, speaker (ESC-50 non-commercial) | | mixed | Breadth |
| [NISQA corpus](https://github.com/gabrielmittag/NISQA/wiki/NISQA-Corpus) / VoiceMOS | Speech quality ratings (overall plus noisiness, colouration, discontinuity, loudness) for 14,000+ clips | 16 GB zip | per source dataset; all usable for non-commercial research | Score |
| [Open-Jev](https://huggingface.co/datasets/ZefanCai/Open-Jev) | Typed decisions over text states, including browser and game states | ~114k redistributable rows | CC0 rows | Text |

- No dataset has spoken commands with a screen state, word timings and labels for unfinished speech. We build that part ourselves.
- SLURP, counted on 2026-10-30:
  - **Size.** train 11,514 sentences / 50,628 recordings / 166 speakers; devel 2,033 / 8,690 / 137; test 2,974 / 13,078 / 142. Every file is on disk, and every real recording has a speaker in `metadata.json`. 18 scenarios, 46 actions, 55 target types; a third of sentences have no target. Median 2 takes per sentence; "tell me a joke" has 116 recordings, 11 of them by one speaker.
  - **Overlaps.** The official split is by sentence, with no shared IDs. But 136 of 142 test speakers are also in train, and so are 563 of 571 test sentence writers. `train_synthetic` (3 TTS voices per sentence, no speaker) contains 1,889 of the 2,974 test sentence IDs.
  - **Labels.** `intent` holds only the action in 229 records (for example `sendemail`), which creates 33 extra intents, including all 11 single-example ones. Rebuilt as `scenario_action` there are 60 intents, the smallest with 6 examples. `wer` and `ent_wer` come from a speech recogniser, not a human check: 30% of recordings have `wer > 0`, yet they sound like normal speech.
  - **Desktop fit.** Apps are rare (`app_name` in 64 sentences). The targets that fit a desktop state are people (1,219), events (1,421), lists (288), email folders (43) and addresses (44), and songs, artists and playlists (190 / 339 / 85). Email addresses are written as spoken ("dale@gmail dot com").
  - **Metadata.** `metadata.json` adds `sentence_original` (before lowercasing and removing punctuation; 10,559 differ), `userid_amt` (the crowd worker who wrote the sentence), and per recording `usrid` (speaker: gender, native English or not, number) and `recid` (shared by a take's two microphones). The README doesn't document the sentence `status` values ("correct,split", "correct,check").
  - **No intent descriptions.** `ansid` is the `answerid` in the NLU benchmark's [original crowdsourcing file](https://github.com/xliuhw/NLU-Evaluation-Data/blob/master/Collected-Original-Data/paraphrases_and_intents_26k_normalised_all.csv). Every recording joins, and 64,916 of 72,396 match the text exactly. Its `question` column is the prompt each sentence was written for, but prompts describe sub-tasks ("set a repeating event") and some are shared across intents; an intent's most common prompt covers a median of 50% of its sentences. The annotation guidelines give example sentences per intent, not definitions. The prompts could still supply wording for rephrased questions.
- [In-CLINC](https://aclanthology.org/2021.nlp4convai-1.6.pdf) (2021): people labeling partial commands often could not tell the final intent yet, and classifiers that name it very early are usually exploiting dataset quirks. So every cut-off clip needs a "can't tell yet" option.
- Licences: several sets are non-commercial, and Audio Flamingo Next had to release research-only because of its training data. Keep a per-source licence manifest from the start.

## Ideas considered

- **Consistency layer for Jev**: declare how questions relate (exclusive, implies, negation), ask the redundant versions and adjust the answers to the nearest set of probabilities that agree. This is guaranteed to lower the Brier score when the declared relations are correct (de Finetti; Predd et al. 2009). Parked, but the same idea applies across modalities.
- **Streaming audio decision model plus benchmark**: the current direction. See `plan.md`.
