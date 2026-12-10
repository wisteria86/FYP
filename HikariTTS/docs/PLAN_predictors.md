# Plan: rework the timing and pitch predictors (2026-12-09)

Part of PLAN_single_take.md (one take good enough on its own, no checker).

## Why

- A single take gets 6.8% of words wrong (6.2% after preference training).
  - With the clip's real timing and pitch, the same model gets 2.8%.
  - So the two prosody predictors cost about 3–4 points.
- **The predictors have only ever seen Hu Tao.**
  - fdp (timing) and fpp (pitch) are trained from scratch in the Hu Tao chain, on 8.1 h of one voice:
    the hutao2_fm stage for 7k steps, then ctx for 6k steps.
  - The LibriTTS base model never had them.
- **That explains every result so far:**
  - They miss even on sentences they trained on (4.8% on training lines).
  - Adding more Hu Tao data (2.9 → 8.1 h) did not help.
  - Preference training did not carry over to new lines.
  - Global fixes (10% slower, wider pitch range) did nothing.
  - The errors are word-specific: long words, first and last words, interjections.
- **What is missing is general English timing and pitch.** For example, how long the stressed syllable of a long
  word is, and how a sentence starts and ends. That has to be learned from many speakers and many sentences.
  LibriTTS-R has about 245 h and 1,150 speakers, and we already have it on disk with pitch tracks.

## Idea

1. Pretrain fdp, fpp and the word-context projections on LibriTTS-R. **No Hu Tao data in this step.**
2. Fine-tune them briefly on the Hu Tao set.
3. Everything else stays exactly as in v2 polished: text encoder, flow, acoustic model, decoder, voice.

## Steps

**1. Prepare LibriTTS inputs** (no training; about 1–2 h)
- Word-context vectors for the LibriTTS training lines.
  - Same ELECTRA-small model as now; it is already downloaded, so nothing new to download.
  - Same format as data/hutao_ft/ctx.pt.
- Check that every training clip has a pitch track in data/f0. Skip any clip that doesn't.
- Hold out about 1,000 clips (val speakers) to measure overfitting.

**2. Pretrain on LibriTTS** (about 3 h, one GPU job)
- Inputs to the predictors: the text-encoder output of the **v2 polished** model, which is what they see at
  run time, and the clip's speaker embedding.
- Timing targets: MAS alignments from the **LibriTTS base model** (base_dec/ckpt_180000). The Hu Tao model's
  posterior side was retrained on Hu Tao only, so it may align other speakers badly.
- Pitch targets: the existing LibriTTS pitch tracks.
- Same predictor architecture as today, so the effect of the data is measured alone.
- Pick the checkpoint by held-out loss; stop when it plateaus.
- Check point: render the 100 Hu Tao test lines with the pretrained predictors as they are (no Hu Tao
  fine-tune). This shows how much general English timing alone gives.

**3. Fine-tune on Hu Tao** (about 30 min)
- Start from step 2. Use the 8.1 h Hu Tao training set with a low learning rate.
- Every 500 steps, check held-out timing and pitch loss, so we stop before it memorizes again. The old run
  memorized after about 2k steps.

**4. Test** (about 25 min per checkpoint)
- single_take_eval on all 100 held-out lines, devoicing on.
- Compare with 6.8% (current) and 6.2% (preference step 500).
- Also re-run diag_words.py on the new takes, to see whether first and last words, long words and
  interjections improved.
- Send about 10 clips so you can judge naturalness. Better WER with flat-sounding speech is not a win.

**5. Only if step 4 helps:**
- Run one preference round on top (gen_pref.py + train_pref.py), which gave 0.6 points before.

**6. Only if step 4 is close but stuck:**
- Architecture change for timing: add 2 self-attention layers to fdp so it sees the whole sentence. Today it
  sees about ±14 sounds, so it cannot know where the sentence starts and ends.
- Then redo steps 2–4. Kept separate so each change is measured alone.

## Targets

- 2.5% is below what our sound-making side can do: 2.8% with real timing and pitch, 3.5% from plain
  reconstruction. That floor is Phase 4 work.
- For this plan:
  - Single take **≤4.5%** of words wrong on the 100 lines (from 6.8%). Stretch goal: ≤3.5%.
  - Voice match ≥0.73 and naturalness ≥2.55 (no loss).
  - No flat or robotic prosody by ear.
- Stop and report if step 4 does not beat 6.2%.

## Rules kept

- Hu Tao data is only used in fine-tuning (step 3), never in pretraining (step 2).
- Free tier, local GPU, one heavy job at a time. Nothing new to download.
- runs/hutao2_fma/polished.pt stays untouched. New checkpoints go to new run folders.

## Risks

- **Reading style:** LibriTTS is audiobook reading, and Hu Tao is lively. Fine-tuning should bring her style
  back; the step 4 listening check catches it if not.
- **Mismatched inputs:** pretraining uses polished's text encoder with LibriTTS speakers. That encoder was
  fine-tuned on Hu Tao, but it is a text-only encoder, so the shift should be small.
- **Speech too fast:** if base-model alignments on LibriTTS rush consonants (we saw that "blank habit" on
  2026-12-06), it shows up in the step 2 check, before any Hu Tao time is spent.

## Result (2026-12-09) — stopped by the stop rule
- Step 2 (LibriTTS): val timing 2.00 → 0.97, pitch 2.25 → 0.48. With no Hu Tao fine-tune: 12.2% on the Hu Tao
  test lines (expected, wrong voice and pitch).
- Step 3 (Hu Tao fine-tune, 4000 steps): Hu Tao held-out timing loss 0.960 (Hu Tao-only predictors: 0.97).
- Step 4: one take 6.9% (best-val ckpt_3500) and 6.7% (ckpt_4000) vs 6.8% today. No gain; did not beat 6.2%.
