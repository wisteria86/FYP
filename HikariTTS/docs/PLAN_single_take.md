# Plan: a single take good enough on its own (no checker at run time)

Agreed with the user on 2026-12-09. Best-of-4 + Whisper picking reaches 1.3% WER but costs 3-9 s per line,
too slow for live conversation, and it only hides an unreliable model. Goal: one take per sentence,
streamed (~0.3 s per line), with the checker gone or kept as a rare safety net.

What fails in a single take (from 2026-12-08): mostly one bad take in three, not words it cannot say.
- rushed / smeared words: the timing model sometimes gives sounds too few frames (dur_temp 0.7 cut WER 7.1 -> 4.7%)
- moans / whines: the pitch model sometimes draws a wild contour (s22 final "grew" rising 353 -> 445 Hz)
- soft consonants: the decoder renders high frequencies weaker than her real clips
- echo at line ends: too many frames after the last word

## Targets (single take; 40-line test x 3 takes AND a 100-line held-out set)
| metric | now (v2 polished, dur 0.7, f0 0.85) | target |
|---|---|---|
| word errors | 5.4% | <= 2.5% |
| naturalness (UTMOSv2) | 2.64 | >= 2.9 |
| voice match | 0.74 | >= 0.74 |
| moans / echo tails | some | none in 300 takes |

## Phases (each ends with the single-take test; stop and report if its target does not move)
1. Measure the failures: 100-line held-out set (all 100 teacher val lines; the old test used the first 40),
   automatic detectors (rushed sounds, final pitch rise on '.' lines, held final vowel, echo tail),
   compare bad vs good takes of the same line -> which model to fix first. No training.
2. Preference training on the timing/pitch flow-matching models: ~4 takes x ~2000 TRAINING lines, scored by
   Whisper + voice + detectors; DPO-style loss adapted to flow matching. Guardrails: dur/f0 variance
   ratios and MOS each eval (risk: flattened prosody).
3. Line endings at the source: trim trailing silence in training clips, retrain the end-of-line timing.
4. Sharper consonants (only if needed): decoder with extra high-frequency weight and real-clip weight.
5. Drop the checker: live = one take per sentence, streamed; best-of-N only for making training data.

User input needed: ears on ~20 lines after phase 2. No downloads needed.

## Phase 1 results (2026-12-09)
Single take, v2 polished, dur 0.7 / f0 0.85, 100 held-out lines x 4 takes (single_take_eval.py):
- WER 7.4% (old40 4.5%, new60 9.6%; teacher 1.5% on the same 100) / voice 0.737 / MOS 2.60; 40% of takes
  have a word error. The old 40-line test was flattering: judge on all 100 from now on.
- Error words: 39% vary take to take, 25% wrong in every take (teacher right), 36% teacher also "wrong"
  (spelling such as good bye / goodbye, harbouring, rare names) = scoring noise.
- Detectors (ttsnet/detect.py): speaking rate / short sounds do NOT differ between bad and good takes;
  echo tail inaudible at these settings (phase 3 likely unnecessary); final pitch rise weakly worse in bad takes.
- Freezing all sampling (temps 0): 6.9%. Randomness is not the main cause; the predictors' MEAN is off.
- Where the errors come from (split_eval.py, recon_eval.py; real timing = MAS alignment of the clip):
  real timing + real pitch through the full model 2.8%; decoder-only reconstruction 3.5%;
  real timing + predicted pitch 4.7%; full TTS 6.9-7.4%.
  -> acoustic side (enc_p / flow / fma / decoder) is fine; pitch predictor ~ +2 pts, timing predictor ~ +2.5 pts.
- Voicing switch (pp, pred[:,1] > 0) voices 14% of frames of p t k f th s sh h (2.6% unvoices b d g z ...).
  Forcing those voiceless (infer devoice=..., single_take_eval --devoice): 6.8% / 0.735 / 2.58 (small gain).
=> Revised phase 2: fix the timing and pitch PREDICTORS (not the sampling). Preference pairs from
   (a) good vs bad takes of the same training line (random part) and (b) the clip's real timing / pitch
   (MAS) as "preferred" vs a bad sample (systematic part, where every take is wrong). Phase 4 (decoder) low
   priority (~1 pt); phase 3 dropped unless tails reappear.

## Phase 2 round 1 result (2026-12-09)
Offline flow-matching DPO on timing+pitch (1694 lines, 1000 steps): best ckpt_500 6.2% vs 6.8% baseline (devoice).
Gain is on old40 (4.6->3.5); new60 unchanged (8.5->8.3). Not enough: target is 2.5%.

## Word check + inference fixes (2026-12-09)
Replaced Phase 3 (user OK) with a word-level check instead of new teacher data (more data was tried 2026-12-06, no gain;
training lines still 4.8%). Wrong words: long content words, first/last words, interjections. Systematic: words ~9%
short, pitch range 28% narrow. But length_scale 1.1 (6.7%) and f0_scale 1.3 (6.5%) do not help. Target 2.5% is below
our real-timing+real-pitch floor (2.8%) and reconstruction (3.5%).

## Timing fix at generation time (2026-12-09) — single take now 3.3%
From the research report (reports/Single take TTS intelligibility fixes.md): rounding predicted frame counts to nearest
squeezed sounds and made speech 13% too fast. Average 16 timing draws (one batched call) + always round up:
one take 3.3% WER (old40 1.6%, new60 4.7%), voice 0.751, MOS 2.57, length = teacher's. Base was 6.8%. No checker,
0.25 s per take. Settings: dur_avg 16, dur_mode ceil (+ the existing live settings and devoice).
