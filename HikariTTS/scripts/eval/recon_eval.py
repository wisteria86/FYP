"""Decoder-vs-text-side split (PLAN_single_take.md phase 1): run each of the 100 held-out teacher clips
through the model's own posterior encoder and straight back out of the decoder (real pitch track, no text
side), then Whisper-score it. If the reconstruction is as clear as the teacher, the decoder is not the
bottleneck for word errors; if it garbles the same words as TTS does, it is.

  python recon_eval.py OUTDIR [--model runs/hutao2_fma/polished.pt]
"""
import argparse, json, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.audio import Features

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
L = [l for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher/" in l]
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["config"]; d = cfg["data"]
net, _, _ = build(cfg, ck["n_speakers"], dev); net.load_state_dict(ck["g"]); net.eval()
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"])
(a.out / "wav").mkdir(parents=True, exist_ok=True)
files = []
with torch.no_grad():
    for i, l in enumerate(L):
        wav, spk = l.split("|")[:2]
        y = torch.from_numpy(sf.read(wav, dtype="float32")[0])[None]
        g = net._g(torch.LongTensor([int(spk)]).to(dev))
        spec = feats.linear(y).to(dev)
        _, m_q, _, ymask = net.enc_q(spec, torch.LongTensor([spec.size(2)]).to(dev), g=g)
        src = None
        if getattr(net, "use_f0", False):
            f0 = np.load(wav.replace(d["audio_root"], d["f0_root"])[:-4] + ".npy").astype(np.float32)
            f0 = torch.from_numpy(np.pad(f0, (0, max(0, spec.size(2) - len(f0))))[:spec.size(2)])[None].to(dev)
            src = net.src(f0)
        rec = net.dec(m_q * ymask, g=g, src=src).reshape(-1).float().cpu().numpy()
        f = a.out / "wav" / f"{i:03d}.wav"
        sf.write(f, rec, 24000)
        files.append((i, f, norm(text[wav])))
del net; torch.cuda.empty_cache()
from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
rows = []
for i, f, ref in files:
    w = librosa.load(f, sr=16000)[0]
    hyp = norm(" ".join(s.text for s in wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    rows.append({"line": i, "ref": ref, "hyp": hyp, "wer": jiwer.wer(ref, hyp)})
json.dump(rows, open(a.out / "recon.json", "w"))
for name, sel in (("old40", lambda i: i < 40), ("new60", lambda i: i >= 40), ("all", lambda i: True)):
    rs = [r for r in rows if sel(r["line"])]
    print(f"{name}: reconstruction WER {100 * jiwer.wer([r['ref'] for r in rs], [r['hyp'] for r in rs]):.1f}%")
for i in (48, 82, 99, 75, 56, 46):
    print(f"  {i:03d} {rows[i]['hyp']}")
