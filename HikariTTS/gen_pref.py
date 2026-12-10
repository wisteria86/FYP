"""Phase 2 data (PLAN_single_take.md): preference material for the timing (fdp) and pitch (fpp) predictors.

For ~N TRAINING lines (never the 100 val lines; no v3 single-word clips):
  1. Whisper the original clip; keep the line only if it is transcribed perfectly (a clean reference).
  2. Render K single takes with the deploy settings, recording each take's raw timing draw (logw, tokens)
     and pitch draw (lf0, frames) and its rounded frames (w).
  3. Whisper every take -> WER.
Saves OUT/data.pt: list of {path, sid, ids, text, takes: [{logw, lf0, w, wer, hyp}]}.

  python gen_pref.py runs/pref --lines 2000 --takes 4
"""
import argparse, random, re, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.text import intersperse, SYMBOL_TO_ID
from ttsnet.context import expand

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--lines", type=int, default=2000)
ap.add_argument("--takes", type=int, default=4)
ap.add_argument("--dur-temp", type=float, default=0.7)
ap.add_argument("--f0-temp", type=float, default=0.85)
ap.add_argument("--max-tokens", type=int, default=160)
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
a.out.mkdir(parents=True, exist_ok=True)
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
val = {l.split("|")[0] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines()}
seen, pool = set(), []
for l in (FT / "train.txt").read_text(encoding="utf-8").splitlines():
    p = l.split("|")[0]
    if p in seen or p in val or "/wav/words/" in p or p not in text:
        continue
    seen.add(p)
    if len(l.split("|")[2].split()) <= a.max_tokens:
        pool.append(l)
real = [l for l in pool if "/wav/real/" in l]
rest = [l for l in pool if "/wav/real/" not in l]
random.Random(0).shuffle(rest)
L = real + rest[:max(0, a.lines - len(real))]
print(f"pool {len(pool)} unique training lines; using {len(L)} ({len(real)} real)", flush=True)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()

from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
def asr(w16):
    return norm(" ".join(s.text for s in wm.transcribe(w16, language="en", beam_size=5, condition_on_previous_text=False)[0]))

# 1. clean references only
keep, t0 = [], time.time()
for n, l in enumerate(L):
    p = l.split("|")[0]
    if jiwer.wer(norm(text[p]), asr(librosa.load(p, sr=16000)[0])) == 0:
        keep.append(l)
    if n % 250 == 0:
        print(f"refs {n}/{len(L)} kept {len(keep)} ({time.time() - t0:.0f}s)", flush=True)
print(f"clean references: {len(keep)}/{len(L)}", flush=True)
del wm; torch.cuda.empty_cache()

# 2. render takes
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
ck = torch.load(a.model, map_location="cpu", weights_only=False)
net, _, _ = build(ck["config"], ck["n_speakers"], dev)
net.load_state_dict(ck["g"]); net.eval()
J = dict(dur_temp=a.dur_temp, f0_temp=a.f0_temp, fm_steps=32, dur_max=45, ac_temp=0.3,
         devoice=torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"]))
wd = a.out / "wav"; wd.mkdir(exist_ok=True)
recs, t0 = [], time.time()
with torch.no_grad():
    for n, l in enumerate(keep):
        p, sid, ids_s, _ = l.split("|")
        ids = intersperse([int(t) for t in ids_s.split()])
        x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
        v, ix = ctxd[p]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
        r = {"path": p, "sid": int(sid), "ids": ids_s, "text": text[p], "takes": []}
        for k in range(a.takes):
            torch.manual_seed(7 + 1000 * k + n)
            info = {}
            o = net.infer(x, xl, sid=torch.LongTensor([592]).to(dev), max_len=3000, ctx=c, info=info, **J)[0, 0].float().cpu().numpy()
            f = wd / f"{n:05d}_t{k}.wav"
            sf.write(f, o, 24000)
            r["takes"].append({"file": str(f), "logw": info["logw"], "lf0": info["lf0"], "w": info["w"]})
        recs.append(r)
        if n % 250 == 0:
            print(f"render {n}/{len(keep)} ({time.time() - t0:.0f}s)", flush=True)
del net; torch.cuda.empty_cache()

# 3. score takes
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
t0 = time.time()
for n, r in enumerate(recs):
    ref = norm(r["text"])
    for tk in r["takes"]:
        tk["hyp"] = asr(librosa.load(tk["file"], sr=16000)[0])
        tk["wer"] = jiwer.wer(ref, tk["hyp"])
    if n % 250 == 0:
        print(f"score {n}/{len(recs)} ({time.time() - t0:.0f}s)", flush=True)
torch.save(recs, a.out / "data.pt")
wers = np.array([[tk["wer"] for tk in r["takes"]] for r in recs])
print(f"saved {len(recs)} lines x {a.takes} takes -> {a.out / 'data.pt'}")
print(f"takes with a word error: {100 * (wers > 0).mean():.0f}%; lines all good {int((wers.max(1) == 0).sum())}, "
      f"mixed {int(((wers.max(1) > 0) & (wers.min(1) == 0)).sum())}, all bad {int((wers.min(1) > 0).sum())}")
