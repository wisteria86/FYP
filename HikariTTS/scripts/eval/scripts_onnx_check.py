"""ONNX check, CPU only: (1) exactness -- same sampler, same noise, graphs run in ONNX Runtime vs PyTorch;
(2) speed -- ONNX vs the PyTorch live engine vs Piper-like targets, per sentence, 4 threads.
  python scripts_onnx_check.py
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
sys.path.insert(0, "F:/TTS")
from ttsnet.onnx_live import OnnxTTS

S = ["Hey, you made it!", "Come on, the lanterns are already lit, and I saved you the best spot by the river.",
     "Tonight, it's on me!", "Did you really think I wouldn't notice?"]
t0 = time.time(); ort = OnnxTTS("F:/TTS/runs/onnx", threads=4, eq_db=0); print(f"ONNX load {time.time() - t0:.1f}s", flush=True)
t0 = time.time(); ref = OnnxTTS("F:/TTS/runs/onnx", threads=4, eq_db=0, backend="torch", model="F:/TTS/runs/dec_gta/gta.pt")
print(f"torch-graphs load {time.time() - t0:.1f}s", flush=True)

print("\n(1) exactness, same noise:")
for i, s in enumerate(S):
    a, b = ort.say(s, seed=i), ref.say(s, seed=i)
    n = min(len(a), len(b))
    snr = 10 * np.log10(np.sum(b[:n] ** 2) / max(np.sum((a[:n] - b[:n]) ** 2), 1e-12))
    print(f"  len ort {len(a)} torch {len(b)}  max|diff| {np.abs(a[:n] - b[:n]).max():.2e}  SNR {snr:.1f} dB")

print("\n(2) speed, 4 threads, per sentence (best of 2 runs):")
def bench(name, fn):
    tot = aud = 0; first = []
    for s in S:
        best = 1e9
        for r in range(2):
            t = time.perf_counter(); w = fn(s); best = min(best, time.perf_counter() - t)
        tot += best; aud += len(w) / 24000; first.append(best)
    print(f"  {name:28s} RTF {tot / aud:.3f}   per-sentence {np.mean(first):.2f}s (short line {first[0]:.2f}s)")
bench("ONNX, live setting", lambda s: ort.say(s, seed=1))
ort.kw["fm_steps"] = 8
bench("ONNX, 8 predictor steps", lambda s: ort.say(s, seed=1))
ort.kw.update(fm_steps=32)

import torch
torch.set_num_threads(4)
from ttsnet.live import LiveTTS
pt = LiveTTS(model="F:/TTS/runs/dec_gta/gta.pt", device="cpu", eq_db=0)
bench("PyTorch live engine", lambda s: pt.say(s, seed=1))
