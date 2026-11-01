# Research notes

Researched 2026-10-29. Related work rechecked and score data searched on 2026-10-31. Most figures are self-reported by vendors or authors, and most papers are preprints from September–October 2026. Treat numbers as leads to check, not facts. "(lead)" marks something seen only in a search snippet or quoted from memory.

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
- RBDash-Decision-v0.1: 27B; up to 4 images; a 255-code readout initialised from the LM head rows; temperature fitted on only 100 rows; Apache-2.0. The same design as our `AnswerCodeHead`. [Card](https://huggingface.co/RBDash-Team/RBDash-Decision-v0.1)
- imajev: 2B/4B/9B Qwen3.5; about $676 of rented GPU time; one temperature per size; Apache-2.0; deliberately not trained on Jev outputs. [Repo](https://github.com/mohit67890/imajev)
- Also Liquid AI d1-3B, djev (DiffusionGemma), QEV-2B. Leaderboards: Jev Decision Index (vision board), Image JevBench.
- UniJev (text, images, video): RL-style calibration barely changes accuracy and has inconsistent effects on images; a supervised objective (Cora) lowers image and video calibration error. [2610.25784](https://arxiv.org/abs/2610.25784)

Audio:

| Model | Base | Notes | License |
|---|---|---|---|
| [AudioJev](https://arxiv.org/html/2610.01293v1) (Lv et al., 2026-10-01) | Qwen2.5-Omni-3B, fully fine-tuned | **The closest work.** One model trained on SLURP intents, SpokenWOZ turn transitions ("partner speaks next" against "same user resumes", judged from past-only audio at pauses, no speech recogniser), plus VAD, ESC-50, TUT2018, Clotho-AQA and NSynth. SLURP with 8 options: 95.1% on a speaker-disjoint split of the train audio, 91.9% on 512 official test recordings, no "none" option (frozen Omni-3B 85.4%, Whisper → Laya 76.6%). Transitions AUROC 0.90 against Smart Turn's 0.80–0.86. Trained so reordering options doesn't change the answer; reads logits over single tokens 0–9 and A–Z. No ECE or Brier. MMAU 68.9%; 62 ms per request. | Open weights ([shlv/AudioJev](https://huggingface.co/shlv/AudioJev)), Qwen Research |
| [Toddler-Jev](https://huggingface.co/TeenageWorks/Toddler-Jev) | Qwen2.5-Omni-3B, frozen encoders + rank-16 LoRA + decision head (8.4M trained) | MMAU-mini 68.7%; 20k synthesized clips from 13 text datasets. `predict_stream` reruns an 8 s window every 1 s (no cache; 112 ms per update on an A100), but the model was trained on whole clips and not tested on windows. The card says its probabilities "are not calibrated confidence estimates". | Qwen Research |
| [Qwen-Audio-Jev](https://arxiv.org/html/2610.21614v2) (Alibaba) | Qwen-Audio-3.1 (mixture of experts); separate heads, not LM head rows | Brier for noul only. Streaming decisions "updating predictions as audio arrives", with partial-audio supervision, announced as next work. | Not released; a lighter version planned |
| [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) (Liquid AI, repo created 2026-10-24) | LFM3-Omni-2B, post-trained, 2.17B; training method and data not stated | **The same design as ours, further along** (rechecked 2026-11-01 from the card and the repo's `prompt.py`, `slots.py`, `calibration.json`). Text or JSON state, images, video frames, 16 kHz audio and spoken questions; 16 text and 12 speech languages. Types: noul, choice, multi-select, score 2–10, text, number and date spans, number ranges, boxes. Answers are LM-head logits at an answer slot over single-token codes (A–Z, then AA–ZZ past 26); up to 16 questions share one pass after the state. "Calibrated" is claimed but no ECE or Brier is published; the code has one global temperature (3.38) for option scores and monotone tables for a few answer kinds. Held out: spoken questions on tasks absent from training 44.7, abstention 75.8. SLURP 81.7 from audio, 87.4 from text, in chance-corrected "effective accuracy" with split and option count not stated, so not comparable with ours. No streaming (`use_cache=False`, whole clip), no turn-taking. 33 ms for 10 s of audio on an M5 Pro (card). Tells users to calibrate thresholds on their own data. | LFM Open v1.0: commercial use only for organisations under US$10M annual revenue |
| [Clef-Omni](https://huggingface.co/Cloudflare/clef-omni) (Cloudflare) | Qwen3-Omni-30B-A3B | On the Decision Index board; no streaming mentioned | see card |
| [Saina Helm 2 Omni 0.8B](https://huggingface.co/run-saina/saina-helm-2-omni-0.8b) | not checked | On the Decision Index board; refuses audio over 10 s; no streaming mentioned | see card |
| [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) (Liquid AI) | 587M; 112M FastConformer audio encoder | ≤30 s of 16 kHz audio plus a text state in one request; trained on English requests spoken to an assistant; audio answers uncalibrated; no audio scores or speed published | LFM 1.0 |
| [Aplomb 1](https://empiriolabs.ai/blog/introducing-aplomb-1) (EmpirioLabs, 2026-10-05) | Qwen3.5-4B + Qwen3-Omni audio encoder, 5.3B | Claims "every answer is calibrated" (calibration error 3.6 on text suites, metric unnamed); has an abstain option. No streaming. | Open, custom (free under US$1M revenue) |
| [AudioDecisionModel](https://www.mocomoco.ai/en/news/audiojev-audio-decision-model/) (mocomoco) | Qwen3-ASR-0.6B + CLAP + Japanese ModernBERT | Not the same as AudioJev: it transcribes first, so it reads a transcript. Japanese first; uncalibrated; its edge build scores at chance on AudioJevBench. | open weights |

- **Streaming.** Toddler-Jev windows its input and AudioJev judges turn transitions from past-only audio at pauses, but no audio decision model is trained or tested on partial speech with calibrated answers.
- **Benchmarks.** [AudioJevBench v0.1](https://benchmarkheaven.com/audio-jev-bench) (2026-09-29): 988 TTS items (intent, escalation, safety, sentiment, urgency, speaker verification, sound events), 17 systems, with a calibration axis; complete clips only, no turn-taking. Zero-shot Qwen2.5-Omni-3B ranks 3rd of the 9 systems that answer every item (48.2, behind Qwen3-Omni-30B-A3B 70.4 and Qwen2.5-Omni-7B 52.1). Liquid AI still wrote on 2026-10-07 that "dedicated audio decision benchmarks are currently an open problem".
- [Decision Index](https://github.com/apolinario/decision-index) (checked 2026-11-01): a community benchmark of typed decision engines on Hugging Face (multimodalart and apolinario, not affiliated with TypeSafe; kit MIT). Live version 0.4.1 (0.2.1 superseded): Full = 0.6 × private same-skill sets + 0.4 × private new-domain sets, plus a complete public run. Text only, with a separate vision board; no audio, no calibration metric. 42 public benchmarks across arts, knowledge, language, retrieval and tools, including When2Call, CLINC150+OOS and BANKING77. An engine is called with a Jev-format request (`Engine.__call__(state, questions)` or `POST /v1/systemone`); no truncation, option filtering or prompt tuning; unanswered counts as wrong; median, mean or 80th-percentile latency over 1,000 ms is left off the board. Submissions by PR; the suite is built locally from upstream sources, not to be trained on or republished. Board: d1-3B Full 31.12 (public 48.99), d1-omni-600M 11.75; d1-Omni-2B self-reports 49.0 on the v0.3 public split. For us: the A–Z cap scores BANKING77 and CLINC150 as wrong, and milestone 4 trains on When2Call, so its split must be checked.
- [Tazo Labs](https://tazolabs.com/blog/tazo-vs-jev-audio-decision-model) runs a closed API by request for live call audio (respond, wait, yield, backchannel, tool timing); no numbers published. Jev itself has no audio input.

Readouts: reading class scores from the output layer's rows for label tokens goes back to LM-BFF ([Gao et al. 2021](https://arxiv.org/abs/2012.15723)) and PET. RBDash-Decision uses the same design as `AnswerCodeHead`, and AudioJev reads the same codes from the same backbone. So our frozen body, rows started at the zero-shot values, L2-SP penalty and temperature are a sensible engineering choice, not a contribution.

## Acting while the user talks

The existing harnesses all work the same way: streaming speech recognition produces partial transcripts; each update, after a 200 ms pause, triggers one Jev call with 9–11 typed questions (`intent`, `target`, `complete`, `is_command`, `destructive`, `is_correction`...); hand-set thresholds then decide whether to act, wait, ask or ignore. Safe actions fire early, while destructive actions and free text wait for the final transcript. Jev takes about 300 ms per call at the median.

- [jev-voice-browser](https://github.com/moritzkremb/jev-voice-browser) (Chrome), [jev-voice-use](https://github.com/andrea-cappelluti/jev-voice-use) (whole Mac; 170/170 own cases), [Geltrax69/jev-voice](https://github.com/Geltrax69/jev-voice) (never compiled), [jev-voice-turn](https://github.com/dabit3/jev-experiments/tree/main/jev-voice-turn) (decides when you've finished: reply delay 1000 → 351 ms, simulated mic only), plus several Windows versions.
- [EarlyCommit](https://arxiv.org/abs/2610.20531) (robots): scores the command after every word with an open text encoder and acts once a calibrated probability passes a threshold; at 0.9 it is right at least 92% of the time it acts. Synthetic scenes; no audio path.
- [Heard Enough to Act](https://arxiv.org/html/2610.34653) (Peng et al., NTU, 2026-10-26): **the closest work to deciding while the user talks.** Frozen Qwen3-Omni-30B-A3B with rank-16 LoRA (844M trainable). Every 0.6 s of audio it outputs wait, unsure, ready or hold, and "ready" commits a tool call. All data is synthetic: 26,694 LLM-written dialogues in TTS voices, with forced-aligned "earliest actionable point" labels. Event F1 0.41–0.48; **59% of early fires are wrong**; saves 1.8–2.0 s in its own domain, 1.1 s on a TTS version of τ²-bench. No calibration, no prosody, no human speech.
- Also deciding on partial audio: [Learning When to Think While Listening](https://arxiv.org/abs/2605.27190) (Qwen2.5-Omni-7B chooses wait, update or answer for spoken reasoning questions; a 186-item human-recorded set) and [Audio Interaction Model](https://arxiv.org/abs/2606.05121) (an always-on model deciding chunk by chunk whether to step in).
- Older streaming spoken-language understanding (2019–2022, none on speech LLMs or calibrated): [streaming end-to-end SLU](https://arxiv.org/pdf/2105.10042) on Fluent Speech Commands, [an audio-to-intent front end](https://arxiv.org/pdf/2105.07071) that finds intent predictable from about the first 70% of an utterance, and a [deliberation model on STOP](https://arxiv.org/abs/2204.01893) (all leads). [All That Glitters Is Not Audio](https://arxiv.org/pdf/2604.24401) (lead) defines a "retention rate" for accuracy on partial clips, useful when designing a prefix benchmark.

Gaps:
- No paper reports intent accuracy or calibration against how much of the audio has been heard, for a speech LLM on SLURP or STOP (two searches on 2026-10-31).
- Heard Enough to Act counts wrong early fires, but on synthetic speech; the harnesses above don't measure acting too early at all.
- Thresholds are hand-set for one Jev version; undo is ad hoc; everything else goes through a transcript (jev-voice-turn notes short commands like "open Slack" score too low on `complete` from text alone); everything goes through the cloud.

## Turn detection

- [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) (Pipecat): Whisper Tiny's encoder plus a classification layer, about 8M parameters; up to 8 s of 16 kHz audio in, P(finished) out; as little as 10 ms on some CPUs; 23 languages; BSD-2; training data on Hugging Face. One outside benchmark: 94% accuracy with 1% of turns cut off too early. [Speko](https://benchmarks.speko.ai/blog/voice-agent-turn-taking-benchmark). The README gives no accuracy and doesn't say how unfinished examples were made. Nobody has reported the test-set shortcuts milestone 2 found (loudness in `midcentury_1`, the start in `liva_1`): nothing in its GitHub issues or a web search.
- [TurnBench](https://www.sesame.com/blog/turnbench) (Sesame, [2608.25218](https://arxiv.org/abs/2608.25218), Aug 2026): **the standard benchmark for turn-end claims.** 30 h of two-channel conversation, labelled by three annotators (κ 0.78), plus a 104 h training set. A firing at a pause inside a turn counts as a false positive; systems are ranked by recall under a false-positive cap. Test labels are withheld; the dev set can be scored online. Non-commercial, no voice cloning. Test: VAP 0.845 recall at a false-positive rate of 0.055, Smart Turn v3 0.752 at 0.047, Gemini 3.1 Live 0.657, Moshi 0.233.
- [FD-VAD](https://arxiv.org/html/2609.35791) (2026-09-16): frozen WavLM-base-plus → adapter → Qwen2.5-0.5B with rank-16 LoRA (10.3M trained), no speech recogniser; past-only audio windows → continue or stop. TurnBench dev recall 0.853 at ≤0.10 false positives (VAP 0.841, Smart Turn 0.754). Its unfinished examples are deliberately "not artificially truncated complete utterances". No intent, calibration or probing.
- [LiveKit Turn Detector v1.0](https://livekit.com/blog/solving-end-of-turn-detection) (2026-06-17): audio only; a word branch (audio encoder → adapter → fine-tuned LLM) and a tone branch (encoder → RNN) fused into one answer, built to wait through pauses inside a turn. v1-mini has open weights under the LiveKit Model License. On [eot-bench](https://www.voiceaispace.com/knowledge/repo/eot-bench) (Apache-2.0) v1 cuts off 9.9% of turns at a 300 ms budget; one third-party table gives Smart Turn v3.2 35.2% and v1-mini 27.8% (lead).
- [The Importance of Speech Genre for End-of-Turn Detector Training](https://arxiv.org/html/2610.39742) (Uniphore, 2026-10-29): **the same diagnosis as milestone 2.** Training on Smart Turn v3's single-turn data gives false alarms at pauses and hesitations inside a turn (44.7% on CASPER, against 6.6% when trained on conversation). Its test matches silence: finished clips end 150 ms after the turn, unfinished ones at a real pause inside the turn followed by the same 150 ms. The fix is natural conversational data, not cut-offs. SLURP is one of its test sets.
- [Less can be More](https://arxiv.org/html/2609.11066) (Uniphore, Sep 2026): sound and tone features alone do best (F1 0.930); text alone 0.292 with 74.8% false alarms. **Adding text causes more early detections, because complete clauses inside a turn trigger them**: the failure our LLM layers show, in a different model.
- Tone carries the signal: pitch falls at the end of a finished turn and holds or rises mid-thought (Speko).
- Also: [Endpoint Anticipation](https://arxiv.org/abs/2606.13450) (forecasts the end of turn up to 2.56 s ahead), [Next-Turn](https://arxiv.org/abs/2606.18094) (time to the next speech onset, aimed at pauses inside a turn), [The Trade-off Was in the Labels](https://arxiv.org/abs/2609.04225) (turn-aware streaming recogniser; a snippet mentions "pause pairs" and "minimal pairs", lead), [Talking Turns](https://arxiv.org/abs/2503.01174) (audio foundation models are poor at turn-taking), [probes of Moshi's internal states](https://arxiv.org/abs/2605.20356) for turn cues. Foundations: VAP ([2205.09812](https://arxiv.org/abs/2205.09812)), TurnGPT ([2010.10874](https://arxiv.org/abs/2010.10874)), Moshi ([2410.00037](https://arxiv.org/abs/2410.00037)).
- Turn end and intent in one model: AudioJev (separate SLURP and transition questions, no recogniser), Heard Enough to Act (ready to act, plus which tool), Easy Turn and SpeakerTurn (transcript plus turn state). Nobody asks "is this a complete command I can act on, and which one?" with calibrated typed answers on real partial speech.

## Probing speech LLMs

By late 2026 this is well established: information about tone and voice survives the audio encoder and the projection into the LLM, and the LLM represents it weakly or doesn't use it.

- [Represented but Ignored](https://arxiv.org/html/2608.19211v1) (Aug 2026): Qwen2.5-Omni-7B, Phi-4-mm, AF3, DeSTA2.5, on question-against-statement intonation (IViE) and emotion. **Intonation is still readable in the LLM layers** (AUC 0.81–0.83), but the models express only 30–36% of it in their answers; causal tests show they fail to use a representation they have. This cuts against the strong form of milestone 2's "the LLM layers go by the words".
- [Heard but Not Heeded](https://arxiv.org/html/2609.00727v1) (CMU, Sep 2026): speaking style is strongest in the late encoder (about 84% for Omni), survives the projection, and fades through Omni's LLM layers from about 81% to 74%. Omni's generated tone accuracy is 53.7%.
- [VoxParadox](https://arxiv.org/abs/2605.27772) (ICML 2026): cues weaken in deep encoder layers and at the encoder-to-LLM interface, and the LLM ignores what remains. Fixes: a layer mixer conditioned on the prompt, and DPO.
- [Separating Decision-Rule Misalignment from Readout-Coverage Limitations](https://arxiv.org/abs/2608.06409): emotion only; a linear classifier on the hidden state at the answer token beats the generated answer by 27.8 points. It doesn't compare encoder and LLM.
- [SonicBench](https://arxiv.org/abs/2601.11039) (2026): audio LLMs are near chance on 12 physical attributes (pitch, loudness, location, …), but linear probes on their frozen audio encoders reach at least 60%.
- [Whisper-AT](https://arxiv.org/abs/2307.03183): Whisper's representation "is actually not noise-invariant" but correlates with the kind of background sound. This weakens the guess that our Whisper-based encoder drops what NISQA measures.
- Nobody has probed turn end or "more coming" intonation across encoder, projection and LLM in a speech LLM (two searches). The closest are IViE in Represented but Ignored and the Moshi probes.

## Backbones with text, audio and image input

| Model | Size | License | Notes |
|---|---|---|---|
| Qwen2.5-Omni-3B | 3B LLM | Qwen Research (non-commercial) | Our choice; audio encoder attends in 2 s blocks |
| Gemma 4 E4B | ~4.5B | Apache 2.0 (per one listing) | Audio only in the small Gemma 4 sizes |
| Phi-4-multimodal | 5.6B | MIT | |
| LFM3-Omni-2B (Liquid AI, 2026-10-27) | 2B | LFM Open License v1.0 | Same family as d1; also takes video |

Qwen2.5-Omni-3B facts ([report](https://arxiv.org/html/2503.20215), [config](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/raw/main/config.json)): the audio encoder starts from Whisper-large-v3 (32 layers, 1280 wide); the vision encoder comes from Qwen2.5-VL (675M parameters, 1280 wide); both project to the LLM's 2048; the LLM has 36 layers and a 151,936-token vocabulary. Pretraining stage 1 froze the LLM while training the encoders; stage 2 trained everything. The processor's `WhisperFeatureExtractor` doesn't normalise loudness, so absolute level reaches the encoder.

Qwen Research License ([LICENSE](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE)): research or evaluation only; LoRA and heads are allowed for non-commercial use; a NOTICE file is required and a distributed model must say "Built with Qwen" or "Improved using Qwen"; commercial use needs a licence from Alibaba.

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
| [TurnBench](https://www.sesame.com/blog/turnbench) | Turn ends in two-channel conversation, three annotators | 30 h test + 104 h train | non-commercial | Turn-end benchmark |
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

### Score data

Searched 2026-10-31, after NISQA gave no zero-shot signal. What the score head needs:
- **Every code 0–9 trained.** A code beyond a question's K is masked and gets no gradient, so labels that are continuous or have many levels are worth most: they can be cut into any K from 2 to 10.
- **Levels written as situations**, as TypeSafe advises; some datasets' rubrics already are.
- **Each rater's score**, so label noise is known and the raters' spread can be a soft target ([DeQA-Score](https://arxiv.org/abs/2501.11561) gains up to 4.6% PLCC on other datasets this way).
- **Precedent:** [Q-Align](https://arxiv.org/html/2312.17090v1) trains an image model on five rating words and reads the score as the expected level over those tokens, as our score head does. Training on levels beat training on raw scores by about 10% on other datasets, and mixing datasets held or improved results.

Likely order from most to least readable by the LLM layers, given milestone 2 and the probing papers: words and content > timing (pauses, rate, progress) > energy, loudness, arousal > background noise, reverberation > pitch detail > codec, bandwidth and packet-loss artefacts.

Audio datasets, best first:

| Dataset | Label | Raters | Size | Licence | Note |
|---|---|---|---|---|---|
| [speechocean762](https://www.openslr.org/101/) | Sentence accuracy, fluency, prosody 0–10, each band described in words; word and phone scores | 5 experts, each one's scores released | 5,000 utterances (2,500 train / 2,500 test), 520 MB | CC BY 4.0 | English read by Mandarin speakers, half children. Fluency is mostly pauses and timing. Fixed prompts, so the words barely predict the score. |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | Perceived emotion intensity, rated from voice alone | about 10 per clip (2,443 raters × 30 clips ÷ 7,442) | 7,442 clips, 91 actors, 471 MB audio ([16 kHz mirror](https://huggingface.co/datasets/myleslinder/crema-d)) | ODbL | Only 12 sentences, so the words can't give the answer. Voice-only emotion recognition was 40.9% in the original study (lead), so labels are noisy. |
| [RAVDESS](https://zenodo.org/records/1188976) | Intensity 1–5, "very weak" to "very strong" | 10 per file, 247 raters ([ratings in the paper's supplement](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196391)) | 1,440 speech files, 24 actors, 2 sentences, 208.5 MB | CC BY-NC-SA 4.0 | Small: keep it as an untouched test set |
| NISQA (on disk) | MOS plus `noi`, `col`, `dis`, `loud` (1–5); exact distortion settings in `NISQA_TRAIN_SIM_file.csv` | about 5 per training clip | 10,000 simulated + 2,500 + 1,020 + 200 | Non-commercial research | 3,077 clips with background noise at a known `bgn_snr`, 428 with white noise (`wbgn_snr`), 1,133 band-pass filtered, 3,608 with packet loss. 616 have noise and nothing else; there SNR correlates 0.65 with noisiness. About half combine 2–7 distortions. |
| [MSP-Podcast 2.0](https://arxiv.org/html/2509.09791v1) | Arousal, valence, dominance 1–7 | at least 5, each one's ratings released | 409 h, 267,905 turns, 3,641 speakers, ~47 GB | Free academic licence signed by a university's research office | The best natural arousal data, but a personal project probably can't get it |
| [EmoNet-Voice Bench](https://arxiv.org/html/2506.09827v3) | 40 emotions × 3 levels (absent, mild, intense) | 2–4 psychology experts | 12,600 clips | Said to be open; release not found | Synthetic GPT-4o voices; 40 wordings of one scale |
| [Switchboard-Affect](https://github.com/apple/ml-switchboard-affect) | Activation, valence, dominance 1–5 | 6, each one's labels released | 10,000 segments, ~25 h | Audio needs paid LDC Switchboard | 8 kHz telephone audio |
| IEMOCAP, [Speak & Improve 2025](https://arxiv.org/html/2412.11986v1) | Valence/activation/dominance; CEFR level (8 levels) | | ~12 h; ~340 h | Release forms; academic only | Low priority |
| [Audiobox Aesthetics](https://github.com/facebookresearch/audiobox-aesthetics) AES-Natural | Production quality, complexity, enjoyment, usefulness 1–10 | 10 per axis | 2,950 clips (950 speech), labels only | Data licence not stated | A test on an unfamiliar scale |
| [CMU-MOSEI / MOSI](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK) | Sentiment −3 to +3 | | | Raw audio not shared, only features | Skip: mostly words anyway |

- No open dataset has graded ratings of confidence, urgency, politeness or frustration. Leads: a [Harvard certainty corpus](https://arxiv.org/pdf/1103.1898) (600 utterances, 5-point scale, availability unknown), AlloSat (French call centres, continuous frustration). 2025–2026 paralinguistic benchmarks for audio LLMs ask questions or compare pairs rather than grading one clip. For the user's own domain these have to be recorded.
- Fine-tuned audio LLMs do learn NISQA: on our three test sets, Qwen2-Audio reaches LCC 0.768, SALMONN 0.861 and the NISQA model itself 0.894 ([2409.16644](https://arxiv.org/html/2409.16644v3), Table I).

Labels we can derive ourselves, exact and cheap:
- **Command progress** ("How much of the command has the speaker said so far?"): SLURP cut at word boundaries, as a fraction of words said or "no target yet / target started / target complete" from SLURP's entity spans. The LLM reads words, and it is the core streaming decision. Needs word timings (WhisperX or the Montreal Forced Aligner).
- **Transcript match**: audio plus a text state with k words changed. No download.
- **Speaking rate**: from SLURP word timings, or [Dataspeech's LibriTTS-R labels](https://huggingface.co/datasets/parler-tts/libritts-r-filtered-speaker-descriptions) (7 bins from "very slowly" to "very fast", plus SNR and reverberation; CC BY 4.0; audio from LibriTTS-R).
- **Background noise**: NISQA's `bgn_snr`, or SLURP mixed with [OpenSLR 28](https://www.openslr.org/28/) noises (Apache 2.0, 1.3 GB) or [MUSAN](https://www.openslr.org/17/) (CC BY 4.0, 11 GB).
- **Distance from the microphone**: SLURP's headset and room microphone for every take (2 levels), or rooms simulated at set reverberation.
- Pause length inside a command (milestone 2's cut-off pairs); loudness by applying gain. Bandwidth, codec and packet loss are exact in NISQA but unlikely to be heard: nothing above 8 kHz survives resampling.
- On images: "How cluttered is the screen?" or "How many windows are open?" from `data/desktop/` snapshots.

Text and image score data, to teach the head to use a scale whose meaning comes from the prompt: [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) (five 0–4 scales on the same 21,362 responses, 40.6 MB, CC BY 4.0), [STS-B](https://huggingface.co/datasets/mteb/stsbenchmark-sts) (similarity 0–5; could be made cross-modal by speaking one sentence), [EmoBank](https://github.com/JULIELab/EmoBank) (text valence/arousal, CC BY-SA 4.0), [KonIQ-10k](https://database.mmsp-kn.de/koniq-10k-database.html) (image quality, about 120 ratings per image, 767 MB) and [KADID-10k](https://database.mmsp-kn.de/kadid-10k-database.html) (25 distortions at 5 exact levels plus ratings, 3.1 GB).

## Novelty and a write-up

Checked 2026-10-31, and again on 2026-11-01 after d1-Omni-2B (three searches on calibrated intent from partial or streaming speech, voice agents acting before the user finishes, and early intent on truncated SLURP or STOP audio: nothing beyond what's listed here; vendor guides describe starting work on partial speech and rolling back on interruption, as practice, not measured work). The most likely novel contribution is calibrated decisions on partial real speech. A cheap first check: d1-Omni-2B zero-shot on SLURP prefixes; if it's already calibrated there, the gap shrinks. As the results stand, they aren't novel enough for a paper: each part has a closer published neighbour. AudioJev covers the same backbone, intents and turn transitions with open weights; Heard Enough to Act covers acting on partial audio; FD-VAD and TurnBench cover turn ends from audio; 2610.39742 covers Smart Turn data failing at pauses; the probing papers cover tone that is present but unused; RBDash covers the head.

| What we might claim | Status |
|---|---|
| An audio decision model that answers while speech is in progress | Partly done (Toddler-Jev windows, AudioJev at pauses, Heard Enough to Act, FD-VAD). Still open: calibrated typed answers on partial real speech, with "can't tell yet" and a measured rate of acting too early. We have no streaming results yet. |
| Turn end and intent in one model, from tone rather than a transcript | Partly done (AudioJev, LiveKit v1, Heard Enough to Act). Still open: "complete command I can act on, and which one?" calibrated, on real speech, tested at pauses inside commands. |
| Turn-end cues are in the encoder and the LLM layers go by the words | Not yet supported. The LLM-layer probes were trained on Smart Turn data, where words give the label away; the last-0.5 s encoder average can't see words, so it had to use sound; the test is 30 takes per way from one speaker; the encoder point was picked after seeing results (best of nine). Represented but Ignored finds intonation readable in the LLM layers. A fair test: the same words said finished and "more coming" by several speakers, probes trained and tested on those pairs at every layer. Probing turn completion this way would be new. |
| Cut-off pause pairs for "still going?", beating Smart Turn at pauses | Partly done: the diagnosis is published (2610.39742) and cutting complete clips is a known way to make negatives. Likely new: pairing each recording with itself cut at an internal pause (same start, same trailing silence, weighted for length), and the two kinds of "unfinished". Evidence is 22 takes; it needs TurnBench, where Smart Turn's false-positive rate at pauses is 4.7%. |
| An audio decision benchmark | Done for complete clips (AudioJevBench, TurnBench, eot-bench). Open for partial speech with word timings, "can't tell yet" labels and a desktop state. |
| Calibration and position bias for an audio decision model | Mostly done (AudioJev, Qwen-Audio-Jev, AudioJevBench). Useful as a table, not as a contribution. |
| Typed decisions over audio (choice, yes/no, score, text) in one open model | Done (2026-11-01): d1-Omni-2B covers these and more (multi-select, spans, ranges, boxes, 12 speech languages), and AudioJev, Clef-Omni, Saina Helm and Toddler-Jev cover parts. Our model is plumbing for the contributions below, not one itself. |
| A voice harness that acts from typed decisions | Done as practice (jev-voice-use and others). Ours matters as the source of a real desktop test set and as a demo. |

Probably unreported and cheap to write up now: the Smart Turn v3.2 test-set shortcut audit (milestone 2: about 13 points of its per-source accuracy come from loudness and start cues), with the cut-off pair construction, as a blog post or note labelled as one-speaker evidence.

What a paper would need, aiming at Interspeech 2027 (deadline not yet announced; recent ones fell between mid-February and late March; ICASSP 2027's passed on 2026-09-16):
- A SLURP (and STOP) prefix benchmark from forced alignments, with labels at word boundaries and pauses, including "can't tell yet".
- Calibrated answers, scored for accuracy and calibration error against how much has been heard, and for time saved against the rate of acting too early.
- Comparisons on the same clips with AudioJev, Toddler-Jev's windowed mode, d1-Omni-2B, and a transcribe-then-decide pipeline.
- TurnBench results for "still going?", and fresh recordings from at least 10 speakers, with the evaluation point chosen beforehand.

Fallback: a controlled probing study of turn-completion intonation across encoder, projection and LLM in Qwen2.5-Omni 3B and 7B, for SIGDIAL or a workshop. Any release is research-only (Qwen licence, SLURP audio CC BY-NC, TurnBench non-commercial); a release-grade model needs Gemma 4 E4B, Phi-4-multimodal or LFM3-Omni.

## Ideas considered

- **Consistency layer for Jev**: declare how questions relate (exclusive, implies, negation), ask the redundant versions and adjust the answers to the nearest set of probabilities that agree. This is guaranteed to lower the Brier score when the declared relations are correct (de Finetti; Predd et al. 2009). Parked, but the same idea applies across modalities.
- **Streaming audio decision model plus benchmark**: the current direction. See `plan.md`. The clearest gap is decisions on partial real speech (see Novelty).
