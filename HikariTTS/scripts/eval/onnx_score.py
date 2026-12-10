"""Score onnx_render.py output with Whisper large-v3 (frozen recipe ttsnet/wer.py, sentence bootstrap intervals).
  python onnx_score.py runs/onnx_eval [--device cuda|cpu]
"""
import argparse, json, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import librosa
sys.path.insert(0, "F:/TTS")
from ttsnet.wer import normalize, bootstrap_ci

ap = argparse.ArgumentParser(); ap.add_argument("out", type=Path); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device=a.device, compute_type="float16" if a.device == "cuda" else "int8")
for d in sorted(p for p in a.out.iterdir() if (p / "render.json").exists()):
    recs = json.load(open(d / "render.json"))
    for r in recs:
        x = librosa.load(r["file"], sr=16000)[0]
        r["hyp"] = normalize(" ".join(s.text for s in wm.transcribe(x, language="en", beam_size=5, condition_on_previous_text=False)[0]))
        r["ref"] = normalize(r["text"])
    json.dump(recs, open(d / "scored.json", "w"), indent=0)
    w, lo, hi = bootstrap_ci([r["ref"] for r in recs], [r["hyp"] for r in recs], [r["id"] for r in recs])
    rtf = sum(r["secs"] for r in recs) / sum(r["audio"] for r in recs)
    print(f"{d.name:7s} WER {w:.2f}% [{lo:.2f}, {hi:.2f}]  CPU RTF {rtf:.3f}  bad {100 * sum(r['ref'] != r['hyp'] for r in recs) / len(recs):.0f}%", flush=True)
