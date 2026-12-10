# Fix the durations, not the sampler

The fastest route to intelligible single takes is to stop the student from quantizing short phones away, which costs no training. This means changing the flow-matching duration path from `round` to `ceil`, adding per-phone minimum floors, and testing the deterministic duration head (or a low-ratio blend with the FM sampler). If that falls short, fix the duration *targets* MAS produces, or put an intelligibility signal on the predictor with online RL. The published evidence points one way. The 3.7-point gap (6.5% sampled vs 2.8% with MAS durations and real pitch) matches the literature's typical predictor bottleneck: an unoptimized duration predictor roughly doubled WER over ground-truth durations in DMOSpeech 2 (3.75 vs 1.82), and a flow-based VITS duration predictor nearly doubled WER over a deterministic one in FNH-TTS (6.06 vs 3.42). The project's symptoms all fit a duration-target problem rather than a data or temperature problem. Wrong takes give the word about one frame less and squeeze its shortest consonant. Many real phonemes get exactly one MAS frame while the blanks carry the audio. Errors cluster on long words and at sentence edges. Ceiling and per-phone floors attack this directly at zero training cost. The one direct report found says moving Matcha from ceil to round raised CER from 1.2 to 1.9, which is the change this codebase currently has in place. The deterministic head already exists, so it costs one evaluation run. Online RL on the duration predictor with a dense ASR reward is the best-evidenced *trained* fix (DMOSpeech 2: 3.75 → 1.75 WER). It is the right fallback if the cheap fixes leave more than about a point on the table. The main uncertainty: no published paper tests these fixes in a VITS2 model with interspersed blanks distilled from an AR codec teacher. Every recommendation below transfers evidence from neighbouring setups, so each needs a held-out Whisper check.

## The 6.5% vs 2.8% gap is a known duration bottleneck, not a data shortage

The decoder is not the problem. With MAS durations and real pitch it reaches 2.8%, better than plain reconstruction (3.5%) and within sight of the teacher (1.5%). The same shape appears across the literature. DMOSpeech 2 reports WER 1.821 with ground-truth durations, 3.750 with its unoptimized learned predictor, and 1.723 with an oracle best-of-8 over sampled durations ([DMOSpeech 2](https://arxiv.org/html/2507.14988)). FNH-TTS, a VITS-family model at about 40–48M parameters on LibriTTS, found the **flow-based stochastic duration predictor gave 6.06% WER against 3.42% for a deterministic predictor** and 3.34% for VITS2's adversarial one ([FNH-TTS](https://arxiv.org/html/2508.12001)). Voicebox saw the same split: a regression duration model gave WER 3.1 and an unguided flow-matching duration model 5.6 ([Voicebox](https://arxiv.org/html/2306.15687v1)). SANE-TTS abandoned the VITS stochastic predictor because it "generates unnatural duration causing unclear pronunciation" ([SANE-TTS](https://arxiv.org/pdf/2206.12132)).

The evidence is not one-sided, and the counter-case should be stated plainly. In Mehta et al.'s controlled 24-system study on 5.7–24 h single-speaker corpora, OT-CFM durations *lowered* WER for VITS (for example 2.67 → 2.40 on LJ, 10.62 → 8.31 on spontaneous AptSpeech) and for Matcha. Those were averaged over five samples at temperature 0.667 with 10 NFE, and deterministic durations won only with the FastSpeech 2 decoder ([Mehta et al.](https://arxiv.org/html/2406.05401v1)). The project sees the opposite result. That suggests its FM predictor learns a biased target rather than that FM is inherently worse, and the project's own diagnostics point to where the bias comes from.

### Blanks plus rounding squeeze exactly the phones Whisper needs

Glow-TTS and VITS added interspersed blanks empirically "to improve pronunciation," with no published ablation ([glow-tts repo](https://github.com/abidlabs/glow-tts)). VITS2 explicitly names the blank token as a workaround for weak alignment and duration modelling, and drops it. VITS2 also improves CER over VITS (3.92 vs 4.26 on phonemes), though the paper does not isolate the blank's contribution ([VITS2](https://arxiv.org/html/2307.16430v1)). With blanks present, MAS satisfies its one-frame-per-token constraint by giving a consonant exactly one frame and parking the acoustics on the neighbouring blank. The project observed exactly this. The decoder copes with that when durations are exact, which explains the 2.8%. But the predictor is now asked to output values near 1 frame for many real phones. Under `torch.round(exp(logw))` clamped at 1, any phone whose true need is 2 frames and whose prediction drifts slightly below 1.5 collapses to 1. A blank that over-predicts takes up the slack. That is the observed failure signature: the word is about one frame shorter, and the frame is lost from its shortest consonant. Practitioner notes say the same thing: VITS-style predictors "often predict very short durations for important phones, causing audible phone skips," and duration is "the weakest point of VITS successors" ([alphacephei](https://alphacephei.com/nsh/2025/01/03/matcha-tts-notes.html)).

### Why the five tried approaches moved WER by under a point

**More data (2.9 → 8.1 h) and LibriTTS-R pretraining (245 h) failed** because the bias is structural. Each new hour is aligned by the same MAS-with-blanks procedure and decoded through the same rounding, so the predictor learns the 1-frame-phone convention more confidently rather than escaping it. This is consistent with the practitioner observation that MAS is fragile on small fine-tuning sets ([alphacephei](https://alphacephei.com/nsh/2025/01/03/matcha-tts-notes.html)).

**Temperature 0 (6.9%) failed** for two reasons. First, integrating a flow-matching ODE from zero noise does not give the conditional mean or mode of the duration distribution. Second, regressing to any central value still leaves predictions near the 1.5-frame rounding boundary, where one frame is lost. NaturalSpeech 3 also found that a central-tendency L2 objective hurt WER versus a classification objective (2.38 vs 1.94) ([NaturalSpeech 3](https://arxiv.org/html/2403.03100v3)).

**Global speed ×1.1 (6.7%) failed** because it adds time proportionally. Long vowels and blanks gain most, while a 1.2-frame consonant becomes 1.32 and still rounds to 1. Eskimez et al. show uniform rescaling damages intelligibility because phones should not scale equally ([Eskimez et al.](https://arxiv.org/html/2406.04281v1)). Other work found extra time is better spent on pauses than on uniform stretching ([jump-diffusion TTS](https://arxiv.org/pdf/2603.14032)).

**Pitch range ×1.3 (6.5%) changed nothing.** That suggests pitch is not the dominant error source. This should be confirmed with the attribution diagnostic below rather than assumed.

**Offline flow-matching DPO (6.8 → 6.2%, near-chance held-out preference accuracy)** failed for four compounding reasons:

- **Too few pairs.** INTP needed about 251.5K pairs, plus deliberately perturbed hard-text negatives and a second on-policy round, to move F5-TTS from 17.78 to 9.62 average WER ([INTP](https://arxiv.org/html/2505.04113v2)). About 900 pairs is two to three orders of magnitude smaller.
- **A noisy likelihood proxy.** The Diffusion-DPO log-ratio is a single-timestep velocity-error difference, and it is very noisy for a low-dimensional duration or pitch flow.
- **Sparse labels.** Single-take Whisper WER at about 6% is mostly zero or one word, so many "pairs" are ties.
- **Muddled credit assignment.** A bad take may be bad because of the acoustic sampler, not the duration choice.

DMOSpeech 2 avoids all four. It uses a categorical policy with exact log-probabilities, a continuous CTC log-likelihood reward, on-policy groups of 16, and a KL anchor ([DMOSpeech 2](https://arxiv.org/html/2507.14988v1)). These four reasons are inference; no paper reports Diffusion-DPO preference accuracy for TTS.

## Ranked recommendations, cheapest and best-evidenced first

The table gives the ranking. The subsections that follow give evidence, how each fix applies here, effort and risk. "Eval run" means a full Whisper large-v3 pass on the existing held-out set; it is the dominant cost of every inference-only item.

| Rank | Change | Training? | Evidence strength | Effort on one 8 GB GPU |
|---|---|---|---|---|
| 0 | Attribution diagnostics (swap in MAS durations or pitch separately, per phone class and per word position) | No | Standard control | ~1 h code, 2–4 eval runs |
| 1 | `ceil` instead of `round` for real phones; per-phone floors from MAS percentiles | No | Direct practitioner report (CER 1.2 vs 1.9) | <1 h code, 2–3 eval runs |
| 2 | Use the existing deterministic duration head, or a blend with FM at a low FM ratio | No | Three papers: DP beats FM duration on WER | <1 h code, 3–4 eval runs |
| 3 | Average K FM duration samples in log space; more NFE / midpoint solver | No | Inference, partial support | <1 h, 2–3 eval runs |
| 4 | Merge blank frames into adjacent phones for duration targets; retrain predictors only | Predictors only | Supported by CTC-aligner study (WER −45% rel.) | Half a day code, hours of training |
| 5 | MAS minimum-frames constraint for real phones, or `add_blank=False` retrain with noisy MAS | Full retrain | VITS2 blank removal + alignment noise; indirect | 1 day code + one full retrain |
| 6 | Online GRPO on a categorical/Gaussian duration head with a dense ASR reward | Predictors only | DMOSpeech 2: 3.75 → 1.75 WER | 2–4 days code, ~1 day GPU |
| 7 | Frozen-CTC intelligibility loss through pitch and decoder; differentiable durations | Fine-tune | DMOSpeech: 5.67 → 1.79 WER (acoustic model) | Several days, highest engineering risk |

### Rank 0: attribute the gap before changing anything

Run four configurations on the same held-out sentences and the same decoder noise seed:

1. MAS durations with sampled pitch.
2. Sampled durations with real pitch.
3. Sampled durations, but MAS durations substituted for only the first and last word.
4. Sampled durations, but MAS durations substituted for only consonants.

DMOSpeech 2 and an Indian-language duration study use exactly this kind of ground-truth vs predicted duration control to isolate the duration contribution ([DMOSpeech 2](https://arxiv.org/html/2507.14988); [arXiv 2507.16875](https://arxiv.org/html/2507.16875v1)). The project's pitch-range result hints that configuration 2 will land close to 6.5%, which would put almost the whole gap on duration. Configurations 3 and 4 decide whether to prioritise boundary handling (rank 5) or consonant floors (rank 1).

Also log, per phone class, the fraction of predicted tokens that land on exactly 1 frame against the MAS fraction. That number is the cheapest leading indicator for every later experiment.

**Effort:** about an hour of scripting and four eval runs. **Risk:** essentially none.

One caveat: errors on sentence-edge words and interjections can be partly Whisper-side. Whisper is sensitive to clipped onsets and missing leading or trailing silence. Configuration 3 helps separate the two causes.

### Rank 1: ceil short phones and floor them by class

The one direct report found is from the Vosk author's Matcha notes. Ceiling durations gave CER 1.2. Switching to rounding improved FAD from 2.3 to 2.0 but **raised CER to 1.9 because of phone skips** ([alphacephei](https://alphacephei.com/nsh/2025/01/03/matcha-tts-notes.html)). This is a single, non-peer-reviewed measurement on Matcha, not VITS2. But it matches the project's failure mode and its current code path (`torch.round(exp(logw))`, clamp ≥1). Coqui TTS added a per-token minimum-length option at inference that treats blanks and punctuation separately from real phones ([Coqui commit](https://hiplab.mc.vanderbilt.edu/git/Medix-AI/coqui-tts/commit/687789558e151c07b022b20506dd4a4ec00401c0)). That supports applying the fix to phones only.

**How it applies here.** Test three variants against each other:

- `ceil` on every token.
- `ceil` on real phones and `round` on blanks.
- `round`, plus per-phone-class floors set from the MAS duration distribution, for example the 2nd–5th percentile per phone, following the floor heuristic in the distillation notes.

The second variant is the one to bet on. Ceiling every blank adds about half a frame per blank, roughly a 10–15% global slowdown, and the speed test already showed that kind of change does little. Ceiling phones only puts the extra frame exactly where wrong takes lose it. Consider a word-level variant too: compute each word's total predicted frames, and if it falls short of the MAS word-length floor for its phone count, give the missing frame to the word's shortest consonant. That targets the "long content words" cluster, though no literature tests it.

**Effort:** under an hour of code, two to three eval runs. **Risks:** prosody becomes slightly more rhythmic and slower (the FAD cost in the Matcha report). Over-slowing also hurts intelligibility, since an inflated duration distorts prosody ([Cross-Lingual F5-TTS 2](https://arxiv.org/pdf/2609.15184)), so check UTMOSv2 and the speaking rate alongside WER. There is also a known paradox with this decoder. MAS itself assigns many phones one frame and the decoder reaches 2.8% that way, so forcing two frames on a phone the decoder learned to render in one could sound smeared. The blank-merging fix (rank 4) addresses this at the target level if it does.

### Rank 2: switch on the deterministic head you already have

Across three independent sources, deterministic or regression durations beat flow-based ones on WER:

- FNH-TTS, VITS family: 3.42 vs 6.06 ([FNH-TTS](https://arxiv.org/html/2508.12001)).
- Voicebox: 3.1 vs 5.6 ([Voicebox](https://arxiv.org/html/2306.15687v1)).
- SANE-TTS: switched to a deterministic predictor specifically for pronunciation stability ([SANE-TTS](https://arxiv.org/pdf/2206.12132)).

Small production models with low WER overwhelmingly use deterministic log-duration regression. Paradee distilled Kokoro-82M into an **8M-parameter student that matched the teacher's Whisper-base WER of 5.7%**, using L1 losses on the teacher's log-durations, F0 and energy. It found durations the easiest signal to distill ([Paradee](https://arxiv.org/html/2610.06817)). Matcha's deterministic duration predictor at 18M parameters comes within 0.12 WER of vocoded ground truth on LJSpeech ([Matcha-TTS](https://arxiv.org/html/2309.03199v2)).

**How it applies here.** The model already has a deterministic `pp/dp` head, so this is an inference switch. Evaluate:

- The DP head alone, with `ceil` for phones (combining with rank 1).
- A log-domain blend, logw = r·logw_FM + (1−r)·logw_DP, at r ∈ {0.2, 0.5}, keeping pitch FM-sampled.

Bert-VITS2 and MeloTTS reportedly expose this blend as `sdp_ratio`, but its defaults were not confirmed from a primary source.

**Effort:** under an hour, three to four eval runs. **Risks:** regression underestimates duration variance and gives over-regular rhythm ([Mehta et al.](https://arxiv.org/html/2406.05401v1)). VITS2 measured a 0.14 MOS cost for replacing its stochastic predictor with an L2 deterministic one ([VITS2](https://arxiv.org/pdf/2307.16430)). There is also a specific worry here: the DP head was trained on the same blank-heavy MAS targets, so its mean may sit right at the rounding boundary too. If the DP head alone lands near the temperature-0 result (about 6.9%), that confirms the targets are the problem, and rank 4 becomes the priority. If the DP head was trained with log-MSE, its exp() output is biased toward the geometric mean, which makes ceiling more important.

### Rank 3: average K samples in log space and integrate the ODE properly

This produces a single-take synthesis with no reranking. Draw K = 8–16 FM duration samples per phone, average log-durations, then `ceil`. The average is a Monte Carlo estimate of the conditional log-mean, which temperature 0 does not give you. Separately, check the predictor's NFE and solver. F5-TTS found midpoint beat Euler at low NFE (2.43 vs 2.53 at 16 NFE), and its sway sampling cut WER from 2.84 to 2.41 ([F5-TTS](https://arxiv.org/html/2410.06885v3)). Those gains were on the mel model, and transfer to a scalar duration flow is untested.

**Effort:** under an hour; the cost of K predictor passes is negligible. **Risks:** the evidence here is the weakest of the inference-only items; this is a reasoned recommendation, not a measured one. It also yields a prediction close to the DP head's, so skip it if rank 2 already works.

Classifier-free guidance on the predictor (Voicebox's α_dur) is a related knob. It requires a condition-dropout fine-tune first, and no paper reports duration-CFG WER sweeps, so it ranks below this.

### Rank 4: merge blank frames into neighbouring phones for duration targets

A CTC-aligner study on Mandarin StyleSpeech assigned silence and blank frames to the adjacent phoneme when extracting durations. It cut **WER from 0.361 to 0.199** (phoneme-level 0.271 → 0.110) against dataset-supplied durations ([arXiv 2412.08112](https://arxiv.org/html/2412.08112v1)). That study did not compare against MAS, and even its best aligner produced 1–2-frame phones. Its significance here is that the duration target *a predictor learns* need not have a separate blank token absorbing the audio.

**How it applies here.** Keep blanks at the encoder input and keep the decoder untouched. Re-derive the predictor's training targets so that each real phone owns its own MAS frames plus a share of its neighbouring blanks' frames, either half of each neighbour or all of the following blank. Retrain only the duration (and optionally pitch) predictors on these merged targets. At inference, predict phone-level durations and split each back into phone and blank frames using the average MAS phone:blank ratio for that phone type. The predictor then never has to output a near-1-frame value for a real phone, so rounding stops deleting consonants.

**Effort:** half a day of code, then a few hours of predictor-only training. The decoder and flow are frozen, so this fits easily on 8 GB. **Risks:** the split back to phone and blank is a heuristic and could blur consonant onsets. Mitigate it by learning the split ratio as a second small output. There is no published VITS-specific WER for this change.

### Rank 5: constrain MAS itself, or drop blanks as VITS2 did

Two alignment-side changes go to the root cause but need a full retrain.

**Option (a): enforce a minimum frame count for real phones inside MAS**, for example ≥2 frames for phones and ≥0–1 for blanks. This is a small change to the MAS dynamic-programming kernel. No paper reports WER for it.

**Option (b): retrain with `add_blank=False`, as VITS2 does**, plus VITS2's noisy MAS. VITS2 adds Gaussian noise scaled 0.01 × std to the MAS log-likelihood matrix, decaying by 2×10⁻⁶ per step. Removing that noise cost the most MOS of any VITS2 ablation (4.47 → 4.32) ([VITS2](https://arxiv.org/html/2307.16430v1)).

The stronger aligner evidence favours a dedicated alignment module (forward-sum loss, beta-binomial prior, binarization loss). JETS uses one and reported **LJSpeech CER 1.3 vs 3.6 for VITS**, though the comparison changes more than the aligner ([JETS](https://ar5iv.labs.arxiv.org/html/2203.16852)). Badlani et al. found the same module "improves all tested TTS architectures," mainly on long utterances ([One TTS Alignment](https://ar5iv.labs.arxiv.org/html/2108.10447)). The beta-binomial prior, narrow at the ends, is also a plausible fix for the sentence-edge cluster: it discourages MAS from dumping leading and trailing silence onto the first and last phones.

**Effort:** a day of code plus one full retrain at the cost of the current 8.1 h run. **Risks:** the highest variance of the non-RL options. Removing blanks changes the token count, so the text encoder and predictors must be re-learned. Glow-TTS added blanks *because* pronunciation was worse without them. Do this only if ranks 1–4 leave a gap larger than about one point.

### Rank 6: online GRPO on the duration predictor with a dense ASR reward

This is the best-evidenced trained fix. DMOSpeech 2 applied GRPO only to its duration predictor and **cut WER from 3.750 to 1.752, beating ground-truth durations (1.821)** and nearly matching an oracle best-of-8 (1.723). Chinese CER also fell from 2.000 to 1.527 ([DMOSpeech 2](https://arxiv.org/html/2507.14988v1)). Its recipe:

- A categorical duration policy with exact log-probabilities.
- K = 16 samples per input. K = 8 was unstable.
- Reward = ASR CTC log-likelihood + 3 × speaker cosine.
- Clip 0.2, KL β = 0.04 to a frozen reference.
- Only about 1.5K steps. Quality degraded after 1.5–2K steps from reward over-optimization.

F5R-TTS used GRPO with a Gaussian head on a flow model and got a 29.5% relative WER cut in 1,100 updates ([F5R-TTS](https://arxiv.org/html/2504.02407v3)).

**How it applies here.** The VITS decoder is single-pass and cheap, which suits the many rollouts RL needs. Give the duration predictor a tractable policy:

- Easiest: a per-phone Gaussian or log-normal head initialised from the DP head.
- Alternatively: a categorical head over frame counts 1–N.

Sample 8–16 duration sets per sentence, decode, and score each. The project has no local CTC model, and downloading one (such as a wav2vec2 phoneme CTC) needs the user's approval. Two approval-free reward options exist:

- **Whisper large-v3 teacher-forced log-likelihood** of the reference text. This is continuous and informative even when WER is 0, like the CTC reward. It is inference, not a published recipe.
- **A small CTC phoneme recognizer trained from scratch** on the local LibriTTS-R and teacher audio. This also gives a cheaper reward.

Add ECAPA cosine as the speaker term, and add a speaking-rate guard. Evaluate on held-out Whisper WER with greedy decoding, which differs from the reward.

DMOSpeech 2 acts on a single total-length value. A per-phone action space is much higher-dimensional, so gains may not transfer one-to-one. That is the main unknown.

**Effort:** two to four days of engineering. GPU time is roughly a day: Whisper large-v3 in fp16 fits on 8 GB but makes rollouts slow, so batch scoring or a small CTC model helps. **Risks:** reward hacking toward slow, over-articulated speech, as reported in Seed-TTS ([Seed-TTS](https://arxiv.org/html/2406.02430v1)), or monotone prosody ([arXiv 2509.18531](https://arxiv.org/html/2509.18531v1)). Mitigate with the KL term, early stopping near 1.5K steps, and rate and F0-variance guards.

### Rank 7: CTC intelligibility loss and differentiable durations

DMOSpeech showed that backpropagating a frozen CTC ASR loss into a distilled student cut **WER from 5.67 to 1.79**. Its speaker-verification loss alone *raised* WER to 6.62, and it needed a 5K-iteration warm-up before turning the CTC loss on ([DMOSpeech](https://arxiv.org/html/2410.11097)). In this model the decoder and pitch path are differentiable, so a CTC loss can reach pitch sampling directly. Durations are not differentiable through hard repeat-upsampling. They would need soft/Gaussian upsampling (NaturalSpeech's differentiable durator, Parallel Tacotron 2's Soft-DTW) to receive gradient ([NaturalSpeech](https://arxiv.org/pdf/2205.04421); [Parallel Tacotron 2](https://arxiv.org/abs/2103.14574)). Neither has a published WER delta in a comparable setup.

**Effort:** several days. This changes the training path and needs a CTC recognizer (local training or an approved download). **Risks:** the highest engineering risk of all eight. Worth it only if rank 0 shows pitch, not duration, carries a real share of the gap.

A Paradee-style distillation of explicit teacher durations is not available here, because Qwen3-TTS, an AR codec LM, exposes no per-phoneme durations. Alignment-free F5-style models are also a poor fit for 8 h of data: a 158M F5 on 24 h of LJSpeech peaked at 2.93 WER and then overfit to 5.25 ([F5-TTS](https://arxiv.org/html/2410.06885v3)).

## Suggested experiment order

**Day one is all inference.**

1. Run the rank-0 attribution set and the 1-frame-fraction log.
2. Run rank 1: the three ceil/floor variants on the FM predictor.
3. Run rank 2: the DP head and r = 0.2/0.5 blends, each with the best variant from step 2.
4. Run rank 3: the K-sample average, only if the DP head disappoints.

That is roughly ten eval runs, and it should show whether the gap closes without training.

A reasonable success bar is about 3.5% single-take WER, which matches plain reconstruction. It is defensible because MAS durations reach 2.8% with this same decoder.

**If the gap stays above roughly 4.5%**, move to rank 4, blank-merged targets with predictor-only retraining. Its cost is a few hours, and its outcome also tells you whether the full alignment retrain (rank 5) is worth doing.

**Choose between rank 5 and rank 6 based on rank 0:**

- Rank 6 (GRPO) is the better next bet when the residual errors are scattered across word positions.
- Rank 5 (constrained MAS, or no blanks with noisy MAS and a beta-binomial prior) is better when they concentrate on sentence-edge words even with floors in place.

Rank 7 comes last. At every step, report UTMOSv2, speaking rate and ECAPA similarity next to WER, because every fix here trades a little naturalness or pace for intelligibility.

## Conclusion

The project's own diagnosis contains a sharper clue than most published work: errors come from losing about one frame from the shortest consonant. That makes the round-vs-ceil quantization and the blank-heavy MAS targets the likely mechanism, rather than the predictor's capacity, its training data, or its sampling temperature. It explains why four of the five tried fixes did almost nothing. None of them changed what happens to a phone predicted at 1.3 frames. The fifth, offline DPO, had too little and too noisy a signal to learn the fix. If ceil-plus-floors and the deterministic head together close most of the gap, the flow-matching duration sampler is adding variance the decoder cannot use. In that case the long-term design should be deterministic durations with FM-sampled pitch, the configuration nearly every low-WER small TTS uses.

If they do not, the remaining gap is a target-quality problem. The next moves are to fix what MAS teaches, or to let an ASR reward teach the predictor directly. Online RL with a dense reward has the strongest evidence for that, and it fits on one 8 GB GPU because the VITS decoder makes rollouts cheap.
