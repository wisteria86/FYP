"""Data-slice test: render the 40 held-out teacher lines with setting J from several checkpoints;
Whisper WER, ECAPA voice match (to her real clips), UTMOSv2 naturalness.

  python slice_eval.py OUTDIR [--seeds 1] [--no-mos] label=path/to/ckpt.pt ...
Writes OUTDIR/<label>/<seed>_s<i>.wav and prints one row per label (+ the teacher)."""
import argparse, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False  # train.py turns autotuning on; every test line has a new length, so it re-tunes each clip (~14 s/clip)
from ttsnet.text import intersperse
from ttsnet.context import expand

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("models", nargs="+")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--no-mos", action="store_true")
ap.add_argument("--tail", type=int, default=None, help="cap frames after the last sound (echo fix), e.g. 6")
ap.add_argument("--best", type=int, default=1, help="best-of-N takes per line, picked by Whisper + voice match")
ap.add_argument("--dur-temp", type=float, default=None, help="override timing sampling temperature (J uses 1.0)")
ap.add_argument("--f0-temp", type=float, default=None, help="override pitch sampling temperature (J uses 1.0)")
ap.add_argument("--ac-temp", type=float, default=None, help="override acoustic detail temperature (J uses 0.3)")
ap.add_argument("--pick-mos", action="store_true", help="best-of-N also prefers the most natural take (UTMOS)")
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
VAL = (FT / "val.txt").read_text(encoding="utf-8").splitlines()
L = [l for l in VAL if "/teacher/" in l][:40]
REAL = [l.split("|")[0] for l in VAL if "/teacher" not in l]
J = dict(dur_temp=1.0, f0_temp=1.0, fm_steps=32, dur_max=45, ac_temp=0.3)
if a.f0_temp is not None:
    J["f0_temp"] = a.f0_temp
if a.ac_temp is not None:
    J["ac_temp"] = a.ac_temp
if a.dur_temp is not None:
    J["dur_temp"] = a.dur_temp
if a.tail is not None:
    J["tail_max"] = a.tail
rr = None
if a.best > 1:
    sys.path.insert(0, "F:/TTS")
    from ttsnet.rerank import Reranker
    rr = Reranker(REAL, device=dev, mos=a.pick_mos)
picks = []

dirs = {"teacher": a.out / "teacher"}
dirs["teacher"].mkdir(parents=True, exist_ok=True)
items = {"teacher": []}
for i, l in enumerate(L):
    wav = l.split("|")[0]
    y = sf.read(wav, dtype="float32")[0]
    sf.write(dirs["teacher"] / f"0_s{i:02d}.wav", y, 24000)
    items["teacher"].append((dirs["teacher"] / f"0_s{i:02d}.wav", text[wav]))

for spec in a.models:
    label, path = spec.split("=", 1)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net, _, _ = build(ck["config"], ck["n_speakers"], dev)
    net.load_state_dict(ck["g"]); net.eval()
    dirs[label] = a.out / label; dirs[label].mkdir(parents=True, exist_ok=True)
    items[label] = []
    with torch.no_grad():
        for i, l in enumerate(L):
            wav, _, ids_s, _ = l.split("|")
            ids = intersperse([int(t) for t in ids_s.split()])
            x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
            v, ix = ctxd[wav]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
            for s in range(a.seeds):
                def render(k, s=s):
                    torch.manual_seed(1234 + s + 1000 * k)  # k=0 is the same take as without --best
                    return net.infer(x, xl, sid=torch.LongTensor([592]).to(dev), max_len=3000, ctx=c, **J)[0, 0].float().cpu().numpy()
                if rr is None:
                    o = render(0)
                else:
                    o, info = rr.best(render, text[wav], n=a.best)
                    picks.append(info["seed"])
                f = dirs[label] / f"{s}_s{i:02d}.wav"
                sf.write(f, o, 24000)
                items[label].append((f, text[wav]))
    del net; torch.cuda.empty_cache()
    print(f"rendered {label}" + (f" (best-of-{a.best}; picked take 0 in {picks.count(0)}/{len(picks)})" if rr else ""), flush=True)
    picks.clear()

if rr is not None:
    del rr; torch.cuda.empty_cache()
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                     savedir="F:/TTS/.cache/ecapa")
def emb(p):
    w, _ = librosa.load(p, sr=16000)
    with torch.no_grad():
        e = spk.encode_batch(torch.from_numpy(w)[None]).squeeze().cpu().numpy()
    return e / np.linalg.norm(e)
ref = np.mean([emb(p) for p in REAL], 0); ref /= np.linalg.norm(ref)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
res = {}
for k, its in items.items():
    R, H = [], []
    for f, t in its:
        w, _ = librosa.load(f, sr=16000)
        segs, _ = wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)
        H.append(norm(" ".join(s.text for s in segs))); R.append(norm(t))
    res[k] = [100 * jiwer.wer(R, H), float(np.mean([emb(f) @ ref for f, _ in its]))]
del wm; torch.cuda.empty_cache()
if not a.no_mos:
    os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
    import utmosv2
    m = utmosv2.create_model(pretrained=True, device=dev)
    for k in items:
        r = m.predict(input_dir=str(dirs[k]), device=dev, num_workers=0, verbose=False)
        res[k].append(float(np.mean([x.get("predicted_mos", list(x.values())[-1]) for x in r])))
print(f"\n{'version':22s} {'WER':>6s} {'voice':>6s} {'MOS':>5s}")
for k, v in res.items():
    print(f"{k:22s} {v[0]:5.1f}% {v[1]:6.3f} " + (f"{v[2]:5.2f}" if len(v) > 2 else ""), flush=True)
