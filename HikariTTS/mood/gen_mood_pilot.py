"""Mood pilot (mood plan step 2): the teacher (Qwen3-TTS 0.6B Base, local) reads the same lines once per mood,
cloning from that mood's reference (refs/mood/<mood>.wav, from make_mood_refs.py). Does the mood carry over?

Writes mood/pilot/<mood>/<i>_t<k>.wav and mood/pilot/manifest.jsonl.
  python mood/gen_mood_pilot.py --takes 2
"""
import argparse, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf, torch

ROOT = Path("F:/TTS")
ap = argparse.ArgumentParser()
ap.add_argument("--lines", type=Path, default=ROOT / "mood/pilot_lines.txt")
ap.add_argument("--moods", nargs="+", default=["neutral", "happy", "sad", "angry", "shout", "insane", "whisper"])
ap.add_argument("--takes", type=int, default=2)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--out", type=Path, default=ROOT / "mood/pilot")
a = ap.parse_args()

from qwen_tts import Qwen3TTSModel
meta = json.loads((ROOT / "refs/mood/moods.json").read_text(encoding="utf-8"))
lines = [l.strip() for l in a.lines.read_text(encoding="utf-8").splitlines() if l.strip()]
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map="cuda:0", dtype=torch.bfloat16)
t0 = time.time()
with open(a.out.parent / "pilot_manifest.jsonl" if False else (a.out.mkdir(parents=True, exist_ok=True) or a.out / "manifest.jsonl"), "a", encoding="utf-8") as man:
    for mood in a.moods:
        d = a.out / mood; d.mkdir(parents=True, exist_ok=True)
        prompt = model.create_voice_clone_prompt(ref_audio=str(ROOT / "refs/mood" / meta[mood]["file"]), ref_text=meta[mood]["text"])
        jobs = [(i, k, t) for k in range(a.takes) for i, t in enumerate(lines) if not (d / f"{i:02d}_t{k}.wav").exists()]
        for b in range(0, len(jobs), a.batch):
            chunk = jobs[b:b + a.batch]
            torch.manual_seed(1000 * chunk[0][1] + chunk[0][0] + hash(mood) % 997)
            cap = int(12.5 * (3 + 1.2 * max(len(c[2].split()) for c in chunk)))
            wavs, sr = model.generate_voice_clone(text=[c[2] for c in chunk], language=["English"] * len(chunk),
                                                  voice_clone_prompt=prompt * len(chunk), max_new_tokens=cap)
            for (i, k, t), w in zip(chunk, wavs):
                f = d / f"{i:02d}_t{k}.wav"
                sf.write(f, np.asarray(w, dtype=np.float32), sr)
                man.write(json.dumps({"mood": mood, "line": i, "take": k, "text": t, "file": str(f), "sr": sr}) + "\n")
            man.flush()
        print(f"{mood}: done ({time.time() - t0:.0f}s)", flush=True)
