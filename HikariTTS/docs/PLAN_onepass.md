# Plan: single-pass predictors (CPU speed close to Piper), 2026-12-10

## Why

- On the CPU, a take costs ~0.4–0.5x real time, against Piper's 0.04x.
- 90% of that is the three small flow-matching predictors running many times per sentence:
  - timing: 16 draws x 32 steps = 512 runs;
  - pitch: 32 runs;
  - acoustic: 8 runs.
- The 42M parameters that make the sound run once, and cost ~10%.
- The user approved replacing the loops with single-pass predictors.

## Idea

The same modules, the same inference code, one call each. Each student starts from its teacher's weights and is
trained on the teacher's own outputs (step distillation, as in rectified-flow one-step distillation):

- **Timing (fdp):** the live timing is the mean of 16 draws, so the student is deterministic.
  - Input: noise 0, t = 0.
  - One Euler step must land on the teacher's 16-draw mean (normalized log frames).
  - At run time: dur_temp 0, dur_avg 1, 1 step.
- **Pitch (fpp):** still a sampler, so each take keeps its own melody.
  - Pairs: (noise x0 * 0.85, the teacher's 32-step result from that same x0).
  - The student's one step must map x0 to that result.
- **Acoustic (fma):** pairs of (x0 * 0.3, the teacher's 8-step result), same recipe.

Conditions are the live ones: teacher timing (mean + ceil), the deterministic voicing switch and baseline, the
pitch prior and the flow. With fm_steps 1, ac_steps 1, dur_avg 1, dur_temp 0, `infer()` and `onnx_live.py` need no
changes beyond loading the student weights.

## Steps

1. **`onepass_data.py`:** for the 7,659 training lines (train_v2, with word context), run the live teacher once and
   store per line: logw mean (T), the pitch pair (x0, x1) and the acoustic pair (x0, x1), all fp16.
   - About 7.6k teacher takes: about 1 h on the GPU, ~5 h on the CPU.
   - Disk: about 3–5 GB.
   - The held-out test sentences are not used.
2. **`train_onepass.py`:** train the three students.
   - Masked MSE, AdamW, lr 1e-4, about 20k steps.
   - Everything else is frozen; held-out 3% of lines track the loss.
   - Checkpoint = the full model with the student weights swapped in.
3. **Test:**
   - Words wrong: the 600-sentence test (testset_eval.py with fm_steps 1, ac_steps 1, dur_avg 1, dur_temp 0), against 1.51%.
   - Speed: ONNX CPU speed vs Piper.
   - Ears: 10 clips for the user (flat or robotic prosody is a fail even if words-wrong holds).
4. If it holds, re-export ONNX and point the VoiceBot engine at it.

## Targets and stop rule

- Single take within ~0.3 points of the current 1.51% words wrong, with voice match and naturalness not worse.
- CPU speed ≤ 0.1x real time (about 30 GFLOP per sentence instead of ~300).
- If the one-step pitch or acoustic student sounds worse, fall back to 2–4 steps for that part only.
