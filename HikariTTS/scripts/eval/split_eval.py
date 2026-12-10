"""Text-side split (PLAN_single_take.md phase 1). For the 100 held-out teacher clips, render with the REAL
timing (MAS alignment of the clip to its text) through the current inference path
(enc_p -> fpn -> flow reverse -> fma -> dec), once with the real pitch and once with predicted pitch,
then Whisper-score. Compare with recon_eval.py (decoder only) and single_take_eval.py (full TTS):
  real timing + real pitch  ~ recon  -> the acoustic prior is fine; timing/pitch predictors cause the errors
  real timing + real pitch  ~ TTS    -> the acoustic prior (enc_p / flow / fma) causes them

  python split_eval.py OUTDIR [--model runs/hutao2_fma/polished.pt] [--f0-temp 0.85] [--ac-temp 0.3]
"""
import argparse, json, math, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.audio import Features
from ttsnet.text import intersperse
from ttsnet.context import expand
from ttsnet.mas import maximum_path

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--f0-temp", type=float, default=0.85)
ap.add_argument("--ac-temp", type=float, default=0.3)
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
L = [l for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher/" in l]
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["config"]; d = cfg["data"]
net, _, _ = build(cfg, ck["n_speakers"], dev); net.load_state_dict(ck["g"]); net.eval()
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"])
V = {"realT_realF0": a.out / "realT_realF0", "realT_predF0": a.out / "realT_predF0"}
for p in V.values():
    p.mkdir(parents=True, exist_ok=True)
files = []
with torch.no_grad():
    for i, l in enumerate(L):
        wav, spk, ids_s, _ = l.split("|")
        sid = torch.LongTensor([int(spk)]).to(dev); g = net._g(sid)
        y = torch.from_numpy(sf.read(wav, dtype="float32")[0])[None]
        spec = feats.linear(y).to(dev); T = spec.size(2)
        x = torch.LongTensor([intersperse([int(t) for t in ids_s.split()])]).to(dev)
        xl = torch.LongTensor([x.size(1)]).to(dev)
        h, m_p, logs_p, x_mask = net.enc_p(x, xl, g=g)
        _, m_q, _, y_mask = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g)
        z_p = net.flow(m_q, y_mask, g=g)
        s = torch.exp(-2 * logs_p)
        neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
               + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
               + torch.matmul(z_p.transpose(1, 2), m_p * s)
               + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
        A = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1)).unsqueeze(1).squeeze(1).to(h.dtype)
        m_e = torch.matmul(A, m_p.transpose(1, 2)).transpose(1, 2)
        l_e = torch.matmul(A, logs_p.transpose(1, 2)).transpose(1, 2)
        h_e = torch.matmul(A, h.transpose(1, 2)).transpose(1, 2)
        f0r = np.load(wav.replace(d["audio_root"], d["f0_root"])[:-4] + ".npy").astype(np.float32)
        f0_real = torch.from_numpy(np.pad(f0r, (0, max(0, T - len(f0r))))[:T])[None].to(dev)
        # predicted pitch on the real timing, as infer() does it
        v, ix = ctxd[wav]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
        pred = net.pp(h_e, y_mask, g=g)
        hp = net.ctx_cond(h, c, "pitch", x_mask)
        hp = torch.matmul(A, hp.transpose(1, 2)).transpose(1, 2)
        torch.manual_seed(1234 + i)
        lf0 = net.sample_lf0(hp, pred, y_mask, g, a.f0_temp, 32)
        f0_pred = torch.where(pred[:, 1] > 0, torch.exp(lf0[:, 0].float()), torch.zeros_like(lf0[:, 0], dtype=torch.float32))
        f0_pred = f0_pred * y_mask.squeeze(1)
        for name, f0 in (("realT_realF0", f0_real), ("realT_predF0", f0_pred)):
            m, lg = m_e, l_e
            if net.f0_prior:
                dm, dl = net.fpn(h_e, f0, y_mask, g=g)
                m, lg = m + dm, lg + dl
            z_hat = net.flow(m * y_mask, y_mask, g=g, reverse=True)
            torch.manual_seed(1234 + i)
            z = net.fma.sample(z_hat, h_e, f0, y_mask, g, temp=a.ac_temp, steps=8)
            o = net.dec(z * y_mask, g=g, src=net.src(f0)).reshape(-1).float().cpu().numpy()
            f = V[name] / f"{i:03d}.wav"
            sf.write(f, o, 24000)
            files.append((name, i, f, norm(text[wav])))
del net; torch.cuda.empty_cache()
from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
rows = []
for name, i, f, ref in files:
    w = librosa.load(f, sr=16000)[0]
    hyp = norm(" ".join(s.text for s in wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    rows.append({"v": name, "line": i, "ref": ref, "hyp": hyp, "wer": jiwer.wer(ref, hyp)})
json.dump(rows, open(a.out / "split.json", "w"))
for name in V:
    rs = [r for r in rows if r["v"] == name]
    print(f"{name}: WER {100 * jiwer.wer([r['ref'] for r in rs], [r['hyp'] for r in rs]):.1f}%")
