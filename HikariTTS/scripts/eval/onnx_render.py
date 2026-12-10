"""Render the 300 dev sentences (data/testset_v2/dev.tsv) with the ONNX engine on CPU at several speed settings,
1 take each, timing every sentence. Scoring (Whisper) is a separate step: onnx_score.py.
  python onnx_render.py runs/onnx_eval
"""
import json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "F:/TTS")
from ttsnet.onnx_live import OnnxTTS

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CFG = {"live": {}, "steps8": {"fm_steps": 8},
       "fast": {"dur_steps": 8, "dur_avg": 8, "f0_steps": 8, "ac_steps": 4}}
rows = [l.split("|") for l in Path("F:/TTS/data/testset_v2/dev.tsv").read_text(encoding="utf-8").splitlines()]
tts = OnnxTTS("F:/TTS/runs/onnx", threads=4, eq_db=0)
base = dict(tts.kw)
for name, kw in CFG.items():
    d = OUT / name; d.mkdir(exist_ok=True)
    tts.kw = dict(base, **kw)
    recs, tot, aud = [], 0.0, 0.0
    for n, (i, t, s) in enumerate(rows):
        t0 = time.perf_counter(); w = tts.say(t, seed=1234 + n); dt = time.perf_counter() - t0
        sf.write(d / f"{i}.wav", w, tts.sr)
        recs.append({"id": i, "text": t, "stratum": s, "file": str(d / f"{i}.wav"), "secs": dt, "audio": len(w) / tts.sr})
        tot += dt; aud += len(w) / tts.sr
    json.dump(recs, open(d / "render.json", "w"), indent=0)
    print(f"{name:7s} {kw}  RTF {tot / aud:.3f}  mean {tot / len(rows):.2f}s/sentence  median {np.median([r['secs'] for r in recs]):.2f}s", flush=True)
