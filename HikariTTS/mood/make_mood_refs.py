"""Mood reference clips for the teacher (mood plan step 1, reports/TTS WER and mood tag control.md).

The teacher (Qwen3-TTS Base) takes no instructions; it copies the delivery of its reference clip. So each mood gets
a reference built from her real clips in that mood (2-3 clips joined with short pauses, so the reference is long
enough to clone from). There are no real whispers, so "whisper" is made from calm clips by LPC whisperization:
keep each frame's vocal-tract filter, replace the voiced excitation with noise, and drop the level ~12 dB.

Writes refs/mood/<mood>.wav and refs/mood/moods.json ({mood: {file, text, sources}}). CPU only.
"""
import json, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf, librosa
from scipy.signal import lfilter

ROOT = Path("F:/TTS")
WAV = ROOT / "data/hutao/wav"
OUT = ROOT / "refs/mood"; OUT.mkdir(parents=True, exist_ok=True)
text = {Path(l.split("|", 1)[0]).name: l.split("|", 1)[1] for l in (ROOT / "data/hutao_ft/text.tsv").read_text(encoding="utf-8").splitlines()}
SR = 24000

MOODS = {  # picked from reports/mood_candidates.md by text + loudness/pitch; the pilot is the check
    "neutral": ["VO_Hu_Tao_About_Us_-_Curiosity.wav", "VO_Hu_Tao_Interesting_Things.wav"],
    "happy": ["VO_Hu_Tao_Good_Afternoon.wav", "VO_Hu_Tao_Feelings_About_Ascension_-_02.wav", "VO_Hu_Tao_About_Us_-_Helper.wav"],
    "sad": ["VO_Hu_Tao_Fallen_01.wav", "VO_Hu_Tao_When_It_Rains.wav", "VO_Hu_Tao_Good_Night.wav"],
    "angry": ["VO_Hu_Tao_About_Baizhu.wav", "VO_Hu_Tao_Heavy_Hit_Taken_02.wav", "VO_Hu_Tao_Receiving_a_Gift_-_03.wav"],
    "shout": ["VO_Hu_Tao_When_Thunder_Strikes.wav", "VO_Hu_Tao_Elemental_Burst_01.wav", "VO_Hu_Tao_When_the_Wind_Is_Blowing.wav"],
    "insane": ["VO_Hu_Tao_About_Hu_Tao_-_Name.wav", "VO_Hu_Tao_About_Qiqi.wav"],
    "whisper": ["VO_Hu_Tao_About_Us_-_Curiosity.wav", "VO_Hu_Tao_Good_Night.wav"],  # whisperized below
}
FALLBACK_TEXT = {"VO_Hu_Tao_Heavy_Hit_Taken_02.wav": "Quit it!", "VO_Hu_Tao_Elemental_Burst_01.wav": "Time to go!",
                 "VO_Hu_Tao_Fallen_01.wav": "Is it... my time?"}


def clean(t):
    t = re.sub(r"<sigh>", "", t)
    return re.sub(r"\s+", " ", t).strip()


def whisperize(y, sr=SR, order=24, n=1024, hop=256):
    win = np.hanning(n).astype(np.float32)
    out = np.zeros(len(y) + n, np.float32); norm = np.zeros(len(y) + n, np.float32)
    yp = np.pad(y, (0, n))
    rng = np.random.default_rng(0)
    for s in range(0, len(y), hop):
        f = yp[s:s + n] * win
        if np.abs(f).max() < 1e-4:
            continue
        a = librosa.lpc(f.astype(np.float64) + 1e-9 * rng.standard_normal(n), order=order)
        res = lfilter(a, [1.0], f)                         # excitation (residual)
        noise = rng.standard_normal(n) * res.std()          # same energy, no pitch
        g = lfilter([1.0], a, noise).astype(np.float32) * win
        out[s:s + n] += g; norm[s:s + n] += win ** 2
    w = out[:len(y)] / np.maximum(norm[:len(y)], 1e-3)
    w = librosa.effects.preemphasis(w, coef=0.6)            # breathy speech is brighter
    w *= (np.sqrt(np.mean(y ** 2)) / max(np.sqrt(np.mean(w ** 2)), 1e-8)) * 10 ** (-12 / 20)
    return w.astype(np.float32)


meta = {}
gap = np.zeros(int(0.35 * SR), np.float32)
for mood, files in MOODS.items():
    parts, texts = [], []
    for f in files:
        y, sr = sf.read(WAV / f, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        y, _ = librosa.effects.trim(y, top_db=35)
        parts += [y, gap]; texts.append(clean(text.get(f) or FALLBACK_TEXT.get(f, "")))
    y = np.concatenate(parts[:-1])
    if mood == "whisper":
        y = whisperize(y)
    peak = np.abs(y).max()
    y = y / peak * 0.9 if peak > 0.9 else y
    sf.write(OUT / f"{mood}.wav", y, SR)
    meta[mood] = {"file": f"{mood}.wav", "text": " ".join(texts), "sources": files, "seconds": round(len(y) / SR, 2)}
    print(f"{mood:8s} {len(y) / SR:5.1f}s  {meta[mood]['text'][:90]}")
(OUT / "moods.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
