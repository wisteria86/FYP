"""Better whisper references (the LPC one sounded bad to the user, 2026-12-10).

WORLD vocoder (pyworld, local): analyse her calm clips, keep the spectral envelope, set every frame unvoiced
(f0 = 0), so WORLD rebuilds the speech from shaped noise only -- a smoother whisper than raw LPC. Two variants:
  whisper_w1: plain unvoiced resynthesis, -10 dB
  whisper_w2: + envelope warped up 6% (whispered vowels have raised formants) and a gentle high-shelf, -10 dB
Writes refs/mood/whisper_w1.wav, whisper_w2.wav and adds them to refs/mood/moods.json.
"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa, pyworld as pw

ROOT = Path("F:/TTS"); OUT = ROOT / "refs/mood"; SR = 24000
meta = json.loads((OUT / "moods.json").read_text(encoding="utf-8"))
files = meta["neutral"]["sources"][:1] + ["VO_Hu_Tao_Good_Night.wav"]
text = {Path(l.split("|", 1)[0]).name: l.split("|", 1)[1] for l in (ROOT / "data/hutao_ft/text.tsv").read_text(encoding="utf-8").splitlines()}


def warp(sp, k):
    """Stretch the spectral envelope up by factor k (formants * k)."""
    n = sp.shape[1]; src = np.arange(n) / k
    return np.stack([np.interp(src, np.arange(n), row, right=row[-1]) for row in sp])


def whisper(y, variant):
    x = y.astype(np.float64)
    f0, t = pw.harvest(x, SR, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = np.ones_like(sp)                        # fully aperiodic = noise excitation
    if variant == 2:
        sp = warp(sp, 1.06)
        fr = np.linspace(0, SR / 2, sp.shape[1])
        sp = sp * (1 + 1.5 * np.clip((fr - 2500) / 3000, 0, 1)) ** 2   # up to ~+8 dB above 5.5 kHz
    w = pw.synthesize(np.zeros_like(f0), sp, ap, SR, frame_period=5.0).astype(np.float32)[:len(y)]
    w *= np.sqrt(np.mean(y ** 2)) / max(np.sqrt(np.mean(w ** 2)), 1e-8) * 10 ** (-10 / 20)
    return w


gap = np.zeros(int(0.35 * SR), np.float32)
parts, texts = [], []
for f in files:
    y, sr = sf.read(ROOT / "data/hutao/wav" / f, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
    y, _ = librosa.effects.trim(y, top_db=35)
    parts += [y, gap]; texts.append(text[f])
y = np.concatenate(parts[:-1])
for v in (1, 2):
    w = whisper(y, v)
    sf.write(OUT / f"whisper_w{v}.wav", w, SR)
    meta[f"whisper_w{v}"] = {"file": f"whisper_w{v}.wav", "text": " ".join(texts), "sources": files, "seconds": round(len(w) / SR, 2)}
    print(f"whisper_w{v}: {len(w) / SR:.1f}s")
(OUT / "moods.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
