# Concepts

ML concepts already explained to the user, in the terms used. Each entry says what the concept is and where it shows up in this project. Add a new entry once the user has understood a new concept.

## Hidden state, logits and softmax

- **Hidden state**: the vector of numbers a model computes at each position of its input. Qwen2.5-Omni-3B's language model produces 2048 numbers per position. A model that reads left to right only sees the whole input at the last position, so that's where we read.
- **Output layer (LM head)**: a `[vocabulary, hidden]` matrix, `[151936, 2048]` for Qwen. Multiplying the last hidden state by it gives one **logit** (an unnormalised score) per token. Text generation picks a high-scoring token, appends it and repeats.
- **Softmax** turns logits into probabilities that sum to 1. **Temperature** divides the logits before the softmax: a value above 1 softens overconfident probabilities, below 1 sharpens them.

## Numerical precision

- **float32** stores each number in 32 bits: 8 for its size (exponent), 23 for precision, about 7 significant digits. **bfloat16** keeps the same 8 exponent bits but only 7 precision bits, about 2–3 significant digits. Same range, so nothing overflows (unlike float16); values just get rounded.
- Every layer's output is rounded before the next reads it, so errors add up over 36 layers and nudge the final logits. Probabilities near 0.5 move most and confident ones barely move, so uncertain questions show the most rounding noise.
- **Rounding the logits themselves was a bigger effect.** bfloat16's step grows with the number: between 16 and 32, where our code logits sit, it is 0.125. With the heads in bfloat16, every Yes − No gap was a multiple of 0.125, so P(finished) took only 25 distinct values on 1,000 Smart Turn clips, and 119 were exactly 0.5. The ≥ 0.5 rule counts a tie as Yes, which put accuracy at 0.5 at 58.1% instead of 55.9%. So the heads run in float32 (the hidden state is cast up before the multiply), which costs nothing measurable. The body's rounding that remains is small: against a full float32 run, P moved by a median of 0.005 per clip and 24 of 1,000 answers changed.
- Measured on the smoke requests: probabilities moved by at most 0.019, no answer changed; bfloat16 was twice as fast and used under half the memory. We use bfloat16.
- The checkpoint itself is stored in bfloat16, so float32 doesn't recover precision in the weights; it only makes the arithmetic between them more precise.
- Answer codes are rescaled to sum to 1 within each question (a softmax over only the code logits). The codes held 95–100% of the full-vocabulary probability on the smoke requests, so little is hidden by that rescaling.

## Linear readout (probe)

One matrix multiply on top of a frozen hidden state: `logits = W·h + b`, then softmax. Only `W` and `b` are trained (about 4,000 numbers for a yes/no question on a 2048-wide state). Because the body never changes, you run each example through it once, save the vectors and fit logistic regression in seconds. Used as a diagnostic it's called a **probe**: if a straight line can separate the answers, the model already has the information. For a sequence of encoder frames, first reduce them to one vector (average all frames, average the last half second, or learn a weighted average). Milestone 2 uses this.

## Regularisation and how much data a readout needs

- **Weights against examples**: in d dimensions a straight line can perfectly separate almost any labelling of up to about 2d random points (Cover's result). A readout on 2048 numbers has 2,049 weights, so on fewer than about 4,000 clips it can reach 100% training accuracy even on coin-flip labels. Training accuracy then says nothing; only held-out clips do. Unregularised, the rule of thumb is about 10 examples per weight.
- **What goes wrong without regularisation**: on separable data the loss keeps falling as the weights grow, so they grow without limit and the probabilities are pushed to 0 and 1.
- **L2 regularisation**: the loss becomes cross-entropy + λ·Σw². A weight only grows if it lowers the loss on enough examples to pay for its penalty, so directions that fit a few examples' noise stay small. The readout behaves as if it had fewer weights (its effective number of parameters, set by λ), so it needs fewer examples. The cost is a little bias (weights shrunk towards zero, slightly softer probabilities) for much less variance (how much the fit would change on a different draw of examples). It doesn't create information: if the signal needs every dimension, more data still helps.
- **Choosing λ**: try about 10 values on a log scale, fit each on the training clips, and keep the one with the lowest cross-entropy on validation clips. Cross-entropy rather than accuracy, because accuracy only moves when a clip crosses 0.5. The test clips are scored once at the end: choosing on them picks partly for luck and makes the number too good.
- **Standardising**: shift and scale each feature to mean 0 and standard deviation 1, with the means and spreads computed on the training clips only and reused unchanged on validation and test. The processor only normalises the model's input; the hidden states we read have very different scales per dimension (the encoder output and projection aren't normalised at all, RMSNorm multiplies each dimension by its own gain and doesn't centre, and a few "massive activation" dimensions are hundreds of times larger). L2 charges every weight the same, so without standardising it barely touches large-scale features and crushes small ones. Equal scales also make gradient descent converge faster.
- **Pull towards the starting point (L2-SP)**: when the weights start somewhere useful, such as the zero-shot answer-code rows, the penalty is λ·‖w − w₀‖² instead of λ·‖w‖². A small λ lets the rows move freely; a huge one keeps them at w₀, so only the unpenalised biases train. That end is a free baseline: on SLURP, λ = 10 reached 66.9% on devel against 67.5% at the best λ, so nearly all the gain was in the biases.
- **Epochs**: logistic regression on saved vectors is convex, with one minimum, so it runs until the loss stops changing; λ does the job early stopping does in neural networks. Epochs become a real choice when each pass runs clips through the model (milestone 3).

## Optimisers and training curves

- **Training curve**: loss on the fit clips and on held-out clips after every step. Fit loss always falls; held-out loss falls, flattens and, if the model overfits, climbs again. The gap between the two is the overfitting. On the last-layer probe with almost no penalty (λ = 10⁻⁵), validation loss bottomed out near step 80 and climbed from 0.17 to 0.29 while the fit loss fell to 0.014. Stopping at the bottom (early stopping) would have been about as good as the best λ, which is why stopping early counts as regularisation.
- **Full batch**: every step uses all the fit clips, so a step is one pass (an epoch). Possible here because the saved vectors fit in memory and the problem is small.
- **Adam**: gradient descent where each weight gets its own step size, from running averages of its gradient and squared gradient. Near the minimum the gradients get tiny, the step sizes grow and it can overshoot, which shows as spikes in the curve.
- **Learning-rate schedule**: change the step size during training. Cosine decay lowers it smoothly to 0 by the last step, so the fit settles on the minimum instead of bouncing around it. It removed most of Adam's spikes on the probe.
- **L-BFGS**: a quasi-Newton method. It estimates the loss surface's curvature from the last few gradients and uses it to jump towards the minimum, with no learning rate. scikit-learn's default for logistic regression; we use it as an independent check on our own loop (its C relates to our λ by C = 1/(2λn)).
- **Validation curve**: final fit and validation loss against λ. Validation loss makes a U: too little penalty overfits, too much underfits. Pick the bottom.

## Answer codes

Label each option with a single token (`A`, `B`, `C`…), ask the question, and read only those tokens' logits at the answer position. One forward pass, no text generation, and the output can't be malformed.

- **Zero-shot**: the scores come straight from the existing output layer.
- **Trained head**: replace the full output layer with a small one (one row per code) and start each row as a copy of the original row for that code token, so training begins from the zero-shot answer instead of random. In our code this is `AnswerCodeHead`. It reads the final hidden state, as the full output layer does, not the token logits: it computes just the code tokens' logits (2 of 151,936 for noul) and skips the rest. The rows are copies, so the original output layer and the frozen body never change; only the head's few rows of 2048 numbers train.
- **Masking**: for a question with K options, set the logits of codes beyond K to −∞ so they get no probability. Our head does the same thing by returning only the question's own codes and taking the softmax over those: e^−∞ is 0, so the codes left out add nothing to the sum.
- **A masked code gets no training.** Its probability is exactly 0, so the loss doesn't depend on its row and the gradient is 0. Trained only on 4–8 options, rows I–Z would stay at their zero-shot values, and a 20-option question would compare trained and untrained rows in one softmax. With letters in order, uneven lengths also train rows unevenly: Z appears only in 26-option questions, and there it is always the last option, `none_of_these`. Two fixes, for two different gaps: random letters (every row is used equally, and no letter is tied to "none") and long lists in training (the hidden states of a long question differ from those of a short one, and only long-list data covers them).
- **Train in the format you'll use.** A head only learns from the hidden states it is shown. The frozen model reads A, B, C about 10 points better than random letters, and a head trained on random letters gained on random letters but not on A, B, C, which `decide()` uses. With a frozen body, the format at inference decides the format for training; a trained body (LoRA) could learn a new format itself.
- **Position bias**: models learn to favour certain list positions ("A is often right"). Counter it by shuffling options in training (AudioJev also penalises disagreement between a question and a reshuffled copy) or by rotating options and averaging at inference.
- **Why not score the option text itself**: multi-token options need several probabilities multiplied together, which favours short options. A code makes every option one token.
- **noul with two codes**: P(Yes) is a softmax over just the Yes and No logits, which equals sigmoid(logit_Yes − logit_No), so only the gap between the two logits matters. P(Yes) between 0.4 and 0.6 means a gap under 0.41: the model barely prefers one word. So the noul head is in effect a single direction in the hidden space, w_Yes − w_No, and the logit gap is the dot product of the hidden state with it; training both rows spends one degree of freedom on nothing, which does no harm.
- **Opposite wordings for noul** (noul's version of rotating options): ask the question and its opposite ("Has the speaker finished?" and "Is the speaker going to say more?"). The two P(Yes) should add up to about 1; above 1 is a lean towards Yes. A contradiction is both answers Yes or both No. Averaging one probability with 1 minus the other cancels part of each wording's noise: on Smart Turn the AUC went from 0.628 and 0.693 to 0.779. It is a zero-shot workaround; after training one wording should be enough, and the contradiction rate checks that.
- **Alternative, candidate scoring**: score each option separately against the shared input (K options → K scores → softmax). If options can't see each other, their order can't affect the answer.

## Question types and their outputs

| Type | Head output | Returned |
|---|---|---|
| `choice` (K options) | K logits | probability per option, the top option, confidence |
| `noul` | 2 codes (Yes/No), or 1 logit through a sigmoid | P(yes) |
| `score` (L levels, 2–10) | L logits | probability per level, `score` = Σ level × probability, legend, confidence |
| `box` (Jev 1.14) | 4 coordinates | a bounding box; this shape has nowhere to say "not here" |

- **noul is uncertainty, score is degree**: noul 0.5 means "can't tell", while "moderately urgent" belongs on a score scale.
- **score levels** are written as concrete situations, each judged on its own. Read the probabilities as well as the score: [0.5, 0, 0, 0.5] gives a score of 1.5, a level the model put no weight on.
- **Why 2–10 levels** (our reasoning; TypeSafe gives none): a scale needs two ends; past about 7–10 levels written descriptions blur together; every level needs examples for calibration; the score already falls between levels, so it's fairly smooth anyway.
- **Ordered loss for score**: plain cross-entropy treats off-by-one the same as off-by-five, so score training should add a loss that respects order (for example the ranked probability score, which compares running totals).
- **Confidence** (TypeSafe's formulas) measures how concentrated the probabilities are, not whether the answer is right. choice: `(max(p) − 1/n) / (1 − 1/n)`. score: `max(0, 1 − Σ p_i·|i − m| / u)`, where `m` is the most likely level and `u` is the same spread for a uniform distribution. noul has none.

## Calibration

A model is **calibrated** when its stated probabilities match how often it's right: of the answers given at 0.8, about 80% are correct.
- **Brier score**: the average squared gap between the predicted probabilities and what actually happened. Lower is better. It is a **proper scoring rule**, meaning it's best when the model reports its honest probabilities.
- **Expected calibration error (ECE)**: group answers by confidence and average the gap between confidence and accuracy in each group.
- **Temperature scaling**: after training, fit a single temperature on held-out data; this is the standard first fix. The temperature T divides every logit before the softmax. In text generation the result is then sampled (T → 0 is greedy argmax, T = 1 samples the model's own probabilities, T > 1 flattens them); in our model nothing is sampled, so T only changes how confident the answers are, never which answer wins, and accuracy and AUC stay the same. Fitting means: compute the held-out clips' logits once and pick the T with the lowest mean cross-entropy (one parameter, milliseconds). Held-out, because a model is over-confident on the data it was fitted to. T > 1 softens an over-confident head (zero-shot SLURP stated 64% where it was right 50%), T < 1 sharpens a hedging one. Temperature stretches and squeezes around 0.5 but can't shift; an offset (zero-shot Smart Turn's lean towards No) needs a bias too, σ(a·gap + b), called **Platt scaling**. It matters for the harness because it acts on thresholds ("act early only above 0.9"), which are only safe if 0.9 means right 9 times in 10.
- **Calibrated isn't enough; it has to be sharp too.** A model that always says the base rate is calibrated and useless. On Smart Turn the zero-shot model says about 0.45 for nearly everything and is right about that often: calibration error 0.016, yet a Brier score of 0.481 against 0.5 for always saying 0.5. Brier rewards honest and confident probabilities together, so read it beside calibration error.
- **Accuracy at a cutoff**: to count right and wrong, a probability becomes a decision with a cutoff; at 0.5 that's whichever code has the larger logit. A model shifted below 0.5 calls nearly everything "No" (Smart Turn: 79.1% right on unfinished clips, 36.5% on finished). We fix that shift by training, not by moving the cutoff, which only trades one error for the other. A harness may still choose its cutoff by what each error costs (cutting someone off is worse than waiting), using calibrated probabilities.

## AUC

The chance that a random positive example has a larger value than a random negative one, ties counting half. 0.5 means the value says nothing about the label, 1 that it separates them perfectly, and below 0.5 that it separates them the other way round (0.20 is as informative as 0.80). It needs no threshold, so a model whose probabilities are all shifted can still score well if it ranks the examples in the right order; the smoke test gave P(finished) 0.20 and 0.32, both under 0.5, but in the right order. `auc(rows, key, label)` compares one field between rows where `label` is true and rows where it is false: clip length, trailing silence, or the model's P(finished).

## Confidence intervals and the paired bootstrap

A score on one test set depends on which questions happened to be in it; another set of the same kind would give a slightly different number. A **95% interval** is the range we'd plausibly see across such sets. Results are written as the difference and its interval: run 2 minus run 1 on `iot` is −0.6% [−2.3, +1.0].
- **Reading one:** entirely above 0 means B is better, and the choice of questions doesn't explain it; including 0 means the two can't be told apart; entirely below 0 means B is worse.
- **The bootstrap** (`tools/metrics.paired_bootstrap`) estimates the interval from the one set we have. Draw as many questions as the set holds, with replacement, so some come twice and some not at all; score the difference on that draw; repeat 2,000 times; the interval is the middle 95% of those differences (2.5th to 97.5th percentile). Nothing is rerun: each model's answers are saved once, and a draw is just a list of indices into them.
- **Paired:** each draw takes the same questions for both models, so how hard the drawn questions are cancels out. That makes it much narrower than two separate margins. The ± after a single accuracy (92.4% ±2.3) is the unpaired version for one model.
- **Why 2,000 draws:** they only set the simulation noise. The 2.5th percentile of 2,000 is about the 50th lowest value, stable to about a tenth of a point here; 200 draws would rest it on the 5th lowest. More draws don't narrow the interval.
- **Why 95%:** convention; an interval that excludes 0 matches a two-sided test at the 5% level. A wider level (99%) misses more real differences, a narrower one (90%) raises more false alarms. With no real difference, about 1 comparison in 20 still excludes 0, so a report with 15 comparisons will show the odd spurious win: that's why the rules that matter are named before a run.
- **What it leaves out:** run-to-run variation (training again with another seed could land elsewhere), and dependence between questions. The bootstrap assumes questions are independent, but SLURP records each take on a headset and a room microphone, and sentences and speakers recur, so resampling single recordings treats near-copies as separate evidence and makes intervals too narrow. Resampling whole sentences (a **cluster bootstrap**) fixes it.

## Selective prediction (acting above a threshold)

A harness doesn't have to act on every answer: it can act only when the top option isn't "none" and its probability clears a threshold, and otherwise ask again. A wrong action (opening the wrong app, closing a tab nobody mentioned) costs much more than asking again, so the threshold trades one for the other.
- **Wrong actions**: actions the speaker didn't ask for, including acting when the answer is "none", as a share of all questions. **Right actions**: real commands acted on correctly, as a share of the questions that have one. Raising the threshold lowers both.
- **The curve** (`tools/metrics.selective_curve`): right actions against wrong actions at every threshold at once, from the highest down. A better model's curve sits higher at the left, where wrong actions are rare. It's the choice version of "recall under a false-positive cap", as TurnBench ranks turn detectors.
- **Choose the threshold on devel** (`threshold_for`: the lowest that keeps wrong actions at or under the cap), then apply it unchanged to the test sets. That checks what a harness depends on: whether a threshold set on our data keeps its promise on commands it never saw. It only can if the probabilities are calibrated there too, which is why temperature fitting matters.
- **Best under the cap** (`right_at_cap`): the threshold chosen on the set itself. It's a best case, but it compares models without choosing a threshold, as AUC does.
- A cap as tight as 1% is decided by a handful of errors, so its numbers have wide intervals.

## Scores against a continuous target

NISQA's label is a **MOS** (mean opinion score): the average of 24–31 listeners' ratings of a clip on 1 Bad, 2 Poor, 3 Fair, 4 Good, 5 Excellent, so it is a number anywhere from 1 to 5.
- **Rating noise** (standard error of the mean): listeners' spread over √votes, about 0.13 per clip. A fresh group of listeners would move the MOS about that much, so no model can look better than that on single clips. Averaging the 4 clips of a **condition** (one distortion, such as a codec with packet loss) shrinks it, which is why results are also reported per condition.
- **RMSE** (root mean squared error): the typical miss in MOS points; squaring first makes big misses count more. Always predicting the average MOS gives RMSE equal to the standard deviation of MOS (0.95 on the NISQA test sets): the blind baseline.
- **Pearson correlation (PCC)**: r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √(Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²), the covariance over the product of the standard deviations. 1 is a rising straight line, 0 no linear relationship. Subtracting the means and dividing by the spreads makes it ignore any offset or stretch in the predictions, so like AUC it measures the ranking, though it also asks for a straight line. Spearman correlation is the same formula on ranks.
- **Compare accuracy with the commonest answer, not only with chance.** On NISQA the model says "Fair" for nearly every clip, and "Fair" is the commonest rounded MOS, so 31.5% accuracy and 82.0% within one level look like something but match always answering "Fair" (31.2%, 81.9%).
- **RMSE mixes offset and spread:** RMSE² = (mean error)² + the variance of the errors. NISQA's predictions are 0.52 too high on average; removing that leaves RMSE 0.946, no better than the fixed guess, so the offset wasn't hiding any signal.
- **A zero-shot failure doesn't mean the information is missing.** The model may hear it but never have learned to put it into words. A probe at the encoder, after the projection and at the last layer tells which, and where it is lost.
- **Fixed versus fitted mapping**: our score runs 0–4 (5 levels, codes 5–9 masked) and MOS 1–5, so we compare score + 1, a shift fixed by how the levels are defined. NISQA papers fit a line from predictions to MOS before RMSE, which bends to the model; we report raw RMSE instead.

## Frozen body, LoRA, full fine-tuning

- **Frozen body + head**: train only the head. Cheapest, and it shows how much the pretrained model already knows.
- **LoRA**: add small trainable low-rank matrices inside the frozen layers, so the body can adjust slightly at a small cost. Toddler-Jev trained 8.4M parameters this way.
- **Full fine-tuning**: update everything; AudioJev did this. Most expensive.
- **How LoRA works**: a frozen linear layer computes W·x; LoRA adds (α/r)·B·A·x with A of size r × d_in and B of size d_out × r, r much smaller than either. B starts at zero, so before training the model is exactly the frozen one (checked: cached vectors reproduced exactly); A starts small and random so gradients reach B from the first step. At rank 16, the attention projections of all 36 layers add 7.4M trainable numbers and the feed-forward ones 22.6M more, against 3.1B in the language model. Full fine-tuning would need gradients and Adam state for all 3B weights.
- **Gradient checkpointing**: keep only some activations in the forward pass and recompute the rest during the backward pass. It trades time for memory: on the M5 Max, 369 ms against 209 ms per question and 10.4 GB against 11.9 GB, so it isn't needed here.

## Inside the Qwen2.5-Omni Thinker

- **Thinker vs Talker**: the Thinker understands text, audio and images and outputs text; the Talker turns text into speech. We use only the Thinker.
- **Encoders and projection**: the audio encoder (from Whisper-large-v3) and the vision encoder (from Qwen2.5-VL) each output 1280-wide vectors, which are projected to the LLM's width of 2048.
- **Placeholder swap**: the prompt contains placeholder tokens (`<|AUDIO|>`, `<|IMAGE|>`), expanded to the right count. The model replaces their embeddings with the encoder outputs (`masked_scatter`), so from the first layer the LLM sees one sequence of 2048-wide vectors.
- **Same shape, not the same meaning**: training only makes media vectors usable to the LLM. Nothing places the sound of a dog near the text token "dog". The measurable separation is called the **modality gap**; representations become more shared in deeper layers.
- **TMRoPE**: positions have three parts (time, height, width). Text uses ordinary positions; audio gets one time step per 40 ms; images get height and width per patch; video follows real timestamps. Video with sound is split into 2-second chunks, video first, then audio.

## The processor

Fixed preprocessing with no learned weights, turning raw inputs into the tensors the model reads:
- **Tokenizer**: text → token IDs.
- **Mel spectrogram** (Whisper feature extractor): the sound's energy in 128 frequency bands, one column every 10 ms, each computed over a 25 ms window. The processor pads it to 30,000 columns (5 minutes); `feature_attention_mask` marks the real columns.
- **Image patches** (Qwen2VL image processor): resize so each side is a multiple of 28 pixels, then cut into 14×14 patches. Each row of `pixel_values` holds one patch: 3 colours × 2 frames × 14 × 14 = 1,176 numbers. A still image is stored as two identical frames because the encoder is built for video. Rows are ordered so each 2×2 block of patches is contiguous, because the encoder merges every four consecutive rows into one token.
- **Worked example**: a 0.92 s clip plus a 1280×800 screenshot gives 92 spectrogram columns → 23 audio tokens (25 per second), and a 58 × 92 grid of 5,336 patches → 1,334 image tokens. With 15 text tokens that's 1,372 in total, so the screenshot is 97% of the sequence.

## Turn detection and tone of voice

Deciding when someone has finished speaking. The usual approach waits for a fixed silence (700–1000 ms), which is slow and cuts people off mid-pause. Audio models such as Smart Turn hear the tone instead: pitch falls at the end of a finished sentence and holds or rises mid-thought. A transcript loses that signal.

## Streaming with a cache (planned)

A model that reads left to right can keep the intermediate results (its key/value cache) for everything it has already read. Order the input as state, audio so far, then question. On each update, add only the new audio chunk to the cache and run just the question's few dozen tokens. This needs an audio encoder that works in chunks; Qwen's attends within 2-second blocks.

## Training for prompt specialisation

To make one general model specialise through the prompt, it must learn to read the options and the state rather than memorise labels: put candidates in the state, shuffle and reword the options every time, always offer "none of these" and "can't tell yet", and hold out whole domains for testing.

## Data splits and leakage

- **Training, validation, test**: the model learns from training data; validation data is for choices (temperature, thresholds, state format); the test set is used once, for the final numbers.
- **Leakage**: something from the test side (a sentence, a speaker, a voice) also turns up in training, so the test score partly measures memory. A head trained on stored hidden states can latch onto sentence-specific details. In SLURP, `train_synthetic` holds 1,889 of the 2,974 test sentence IDs, and the official split shares 136 of 142 test speakers with train.
- **Split by what must generalise**: by sentence for new commands, by speaker for new voices, by scenario for new domains. We keep SLURP's sentence split, comparable with published results, and hold out about 10% of speakers as unseen voices, the closest measure of how the model will do on the user's voice.
- **Check**: the code that builds a split refuses to run if a test sentence ID, sentence or held-out speaker appears in training, and prints the overlap counts each time.
- **Fixed seed**: a random choice (which speakers are held out, which options a question gets) starts from a fixed seed, so every run makes the same choice and the test set stays the same between runs. Check: run twice and compare the files.
- **Stratified sampling**: split the population into groups and sample the same fraction from each. A plain draw of 14 held-out speakers out of 142 gave 3 women; sampling per group (FE, FO, ME, MO, UNK) gives the same mix as the test speakers, so an unseen-voice gap can't come from gender or accent.

## Shortcuts and blind baselines

- **Shortcut**: any cue besides the real signal that predicts the answer. Our question text and option lists are generated, so any pattern in how we generate them is something the model can learn instead of listening.
- **Blind baseline**: answer from everything except the audio and compare with chance. Well above chance means the format gives the answer away. `data/slurp/questions.py` prints two blind rules each run: "most common intent" and "crowded scenario" (pick from the scenario with the most options).
- **Draw distractors like answers**: if the right answer's scenario gets extra siblings, the crowded-scenario rule reaches 52.6% against 17.7% chance; if distractors are drawn with every intent equally likely, rare intents become distractors while answers follow how often intents are said, and "most common intent" reaches 35.7%. Drawing every option in proportion to how often it is the answer keeps both rules near chance, because nothing about the list then marks the right option.
- **Count the answers from the recordings you test on.** The counts first included synthetic recordings, which have 9 intents no real speaker says. Those became options that are never right on test (19% of options), and a blind rule that learns each intent's answer rate from other questions reached 31.5%. The "most common intent" rule had missed it, because it pointed the other way (17.2%). Counted from real recordings, the strongest blind rule gets about 20% against 17.7% chance. The rest comes from the sampling itself: common intents are drawn so often that they're nearly always in the list, so when one is shown it's slightly more often the answer. That ~20% is SLURP's blind floor, the number a trained head has to be compared with, not 17.7%.
- **Blind baselines for audio**: for "has the speaker finished?", the cues besides the voice are clip length and trailing silence. `data/smart_turn/sample.py` prints the AUC of each on its own: 0.54 and 0.50 on the 1,000-clip sample, so neither gives the label away, except length within `human_5`. Trailing silence is measured in 25 ms frames every 10 ms, the spectrogram's frames, and a frame is silent when it is 40 dB below the clip's loudest. With librosa's default 128 ms frames the last frame overlaps the speech and the silence comes out about 90 ms short; a unit test on a tone followed by 0.5 s of zeros caught it.
- **A probe that can't hear the real signal is the blind baseline for a probe that can.** For "finished?", a probe on each clip's first 2 s alone can't know whether the speaker stops at the end. On Smart Turn it reached AUC 0.997 on `midcentury_1` (its finished clips are 9 dB quieter), 0.817 on `liva_1` and 0.796 on `human_5`, so the headline accuracies there are partly shortcut, Smart Turn's published 94% included.
- **Matched pairs remove shortcuts by construction.** Cutting each finished recording to make its unfinished partner keeps speaker, recording, loudness and start identical across the labels. What's left (here, a cut clip is always shorter) is measured and handled: scored within length bins (AUC averaged inside bands of similar length), and weighted in training so both labels have the same length distribution (`probe.length_weights`). With every shortcut controlled, telling a pause inside a turn from the end of a turn is hard for every model: AUC about 0.7.
- **Choose an input that can't see the shortcut.** The encoder's last-0.5 s average never sees a clip's start, length or overall loudness, so a probe on it has to learn from the ending, even when trained on data full of shortcuts. It transferred best to the user's own voice (AUC 0.975 on trimmed takes), while the language-model layers, which see everything, did worse there.
- **A test set nobody has shortcuts in: record it.** No public source was clean, so the user recorded 210 scripted takes, shuffled so session drift can't line up with the label, and blind baselines were checked on them too (length 0.42, trailing silence 0.37 as recorded, so trimmed copies were made). Once results on a test set have guided a choice (here, which point to read), that set no longer gives an unbiased number for that choice; a fresh recording would.
