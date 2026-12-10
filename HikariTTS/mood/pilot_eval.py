"""Score the mood pilot: did each mood carry over from the reference, and does the voice / clarity survive?

Per take: Whisper large-v3 WER (ttsnet/wer.py), ECAPA voice match vs her real clips, and acoustic measures —
loudness (dBFS, active frames), pitch median (Hz) and range (semitones), voiced share, brightness (1-4 kHz vs
<1 kHz), speaking rate (words/s). Each mood is compared with neutral on the SAME lines (paired difference).
No emotion recognizer yet (emotion2vec would be a download).

  python mood/pilot_eval.py
"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
from collections import defaultdict
from pathlib import Path
import numpy as np, librosa, torch
sys.path.insert(0, "F:/TTS")
from ttsnet.wer import normalize, corpus_wer

ROOT = Path("F:/TTS")
rows = [json.loads(l) for l in open(ROOT / "mood/pilot/manifest.jsonl", encoding="utf-8")]
seen = {}
for r in rows:
    seen[(r["mood"], r["line"], r["take"])] = r
rows = list(seen.values())


def acoustics(f):
    y, sr = librosa.load(f, sr=24000)
    f0, vflag, vprob = librosa.pyin(y, fmin=120, fmax=900, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6); act = db > db.max() - 35
    n = min(len(f0), len(act)); f0, act, vflag = f0[:n], act[:n], vflag[:n]
    fv = f0[vflag & act]
    st = 12 * np.log2(fv / np.median(fv)) if fv.size > 5 else np.zeros(1)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
    return {"loud_db": float(np.percentile(db[act], 90)), "f0": float(np.median(fv)) if fv.size > 5 else 0.0,
            "f0_range": float(np.percentile(st, 95) - np.percentile(st, 5)),
            "voiced": float((vflag & act).sum() / max(act.sum(), 1)),
            "bright": float(S[(fr > 1000) & (fr < 4000)].sum() / max(S[fr < 1000].sum(), 1e-9)),
            "dur": len(y) / sr}


for r in rows:
    r.update(acoustics(r["file"]))
    r["wps"] = len(r["text"].split()) / r["dur"]
print("acoustics done", flush=True)

from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"}, savedir="F:/TTS/.cache/ecapa")
def emb(p):
    x = librosa.load(p, sr=16000)[0]
    e = spk.encode_batch(torch.from_numpy(x)[None]).squeeze().detach().cpu().numpy()
    return e / np.linalg.norm(e)
REAL = [l.split("|")[0] for l in (ROOT / "data/hutao_ft/val.txt").read_text(encoding="utf-8").splitlines() if "/teacher" not in l]
ref = np.mean([emb(p) for p in REAL], 0); ref /= np.linalg.norm(ref)
for r in rows:
    x = librosa.load(r["file"], sr=16000)[0]
    r["hyp"] = normalize(" ".join(s.text for s in wm.transcribe(x, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    r["ref"] = normalize(r["text"]); r["sim"] = float(emb(r["file"]) @ ref)
json.dump(rows, open(ROOT / "mood/pilot/scores.json", "w", encoding="utf-8"), indent=1)

by = defaultdict(list)
for r in rows:
    by[r["mood"]].append(r)
neu = {(r["line"], r["take"]): r for r in by["neutral"]}
K = ["loud_db", "f0", "f0_range", "voiced", "bright", "wps"]
print(f"\n{'mood':8s} {'WER':>6s} {'voice':>6s} " + " ".join(f"{k:>9s}" for k in K) + "   (change vs neutral, same lines)")
for m, rs in by.items():
    vals = " ".join(f"{np.mean([r[k] for r in rs]):9.2f}" for k in K)
    print(f"{m:8s} {corpus_wer([r['ref'] for r in rs], [r['hyp'] for r in rs]):5.1f}% {np.mean([r['sim'] for r in rs]):6.3f} {vals}")
    if m != "neutral":
        d = " ".join(f"{np.mean([r[k] - neu[(r['line'], r['take'])][k] for r in rs if (r['line'], r['take']) in neu]):+9.2f}" for k in K)
        print(f"{'':8s} {'':6s} {'':6s} {d}")
