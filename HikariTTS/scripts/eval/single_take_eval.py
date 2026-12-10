"""Single-take test (PLAN_single_take.md): render each held-out teacher line N times as independent single
takes and score every take: Whisper word errors, ECAPA voice match, UTMOSv2 naturalness, failure detectors.

  python single_take_eval.py OUTDIR --model runs/hutao2_fma/polished.pt [--takes 4] [--dur-temp 0.7] [--f0-temp 0.85]

Lines: all 100 teacher lines in data/hutao_ft/val.txt (never trained on). "old40" = the first 40 (the old
40-line test), "new60" = the rest. Writes OUTDIR/wav/<line>_t<k>.wav and OUTDIR/takes.jsonl, prints a summary.
"""
import argparse, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False  # train.py enables autotuning; every line has a new length
from ttsnet.text import intersperse
from ttsnet.context import expand
from ttsnet.detect import detect

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--takes", type=int, default=4)
ap.add_argument("--dur-temp", type=float, default=0.7)
ap.add_argument("--f0-temp", type=float, default=0.85)
ap.add_argument("--ac-temp", type=float, default=0.3)
ap.add_argument("--tail", type=int, default=None)
ap.add_argument("--length-scale", type=float, default=1.0)
ap.add_argument("--f0-scale", type=float, default=1.0)
ap.add_argument("--dur-mode", default="round", choices=["round", "ceil", "ceil_phone"])
ap.add_argument("--dur-min-phone", type=int, default=1)
ap.add_argument("--dur-det", type=float, default=0.0)
ap.add_argument("--dur-avg", type=int, default=1)
ap.add_argument("--no-mos", action="store_true")
ap.add_argument("--devoice", action="store_true", help="force p t k f th s sh h voiceless (no pitch buzz)")
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
VAL = (FT / "val.txt").read_text(encoding="utf-8").splitlines()
L = [l for l in VAL if "/teacher/" in l]
REAL = [l.split("|")[0] for l in VAL if "/teacher" not in l]
J = dict(dur_temp=a.dur_temp, f0_temp=a.f0_temp, fm_steps=32, dur_max=45, ac_temp=a.ac_temp,
         length_scale=a.length_scale, f0_scale=a.f0_scale, dur_mode=a.dur_mode, dur_min_phone=a.dur_min_phone,
         dur_det=a.dur_det, dur_avg=a.dur_avg)
if a.tail is not None:
    J["tail_max"] = a.tail
if a.devoice:
    from ttsnet.text import SYMBOL_TO_ID
    J["devoice"] = torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"])
wd = a.out / "wav"; wd.mkdir(parents=True, exist_ok=True)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()

ck = torch.load(a.model, map_location="cpu", weights_only=False)
net, _, _ = build(ck["config"], ck["n_speakers"], dev)
net.load_state_dict(ck["g"]); net.eval()
rows = []
with torch.no_grad():
    for i, l in enumerate(L):
        wav, _, ids_s, _ = l.split("|")
        ids = intersperse([int(t) for t in ids_s.split()])
        x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
        v, ix = ctxd[wav]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
        for k in range(a.takes):
            torch.manual_seed(1234 + 1000 * k + i)
            info = {}
            o = net.infer(x, xl, sid=torch.LongTensor([592]).to(dev), max_len=3000, ctx=c, info=info, **J)[0, 0].float().cpu().numpy()
            f = wd / f"{i:03d}_t{k}.wav"
            sf.write(f, o, 24000)
            rows.append({"line": i, "take": k, "set": "old40" if i < 40 else "new60", "file": str(f),
                         "text": text[wav], "dur_s": len(o) / 24000, **detect(info, o, text[wav])})
del net; torch.cuda.empty_cache()
print(f"rendered {len(rows)} takes", flush=True)

from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                     savedir="F:/TTS/.cache/ecapa")
def emb(p):
    w = librosa.load(p, sr=16000)[0]
    e = spk.encode_batch(torch.from_numpy(w)[None]).squeeze().detach().cpu().numpy()
    return e / np.linalg.norm(e)
ref = np.mean([emb(p) for p in REAL], 0); ref /= np.linalg.norm(ref)
for r in rows:
    w = librosa.load(r["file"], sr=16000)[0]
    segs, _ = wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)
    r["hyp"] = norm(" ".join(s.text for s in segs))
    r["ref"] = norm(r["text"])
    r["wer"] = jiwer.wer(r["ref"], r["hyp"]) if r["ref"] else 0.0
    r["sim"] = float(emb(r["file"]) @ ref)
del wm, spk; torch.cuda.empty_cache()
if not a.no_mos:
    os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
    import utmosv2
    m = utmosv2.create_model(pretrained=True, device=dev)
    pred = m.predict(input_dir=str(wd), device=dev, num_workers=0, verbose=False)
    mos = {Path(p["file_path"]).name: p["predicted_mos"] for p in pred}
    for r in rows:
        r["mos"] = float(mos[Path(r["file"]).name])
with open(a.out / "takes.jsonl", "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")


def corpus_wer(rs):
    return 100 * jiwer.wer([r["ref"] for r in rs], [r["hyp"] for r in rs])


print(f"\nsingle take, {a.takes} takes/line, dur {a.dur_temp} f0 {a.f0_temp} ac {a.ac_temp}  ({a.model})")
print(f"{'set':8s} {'takes':>5s} {'WER':>6s} {'voice':>6s} {'MOS':>5s} {'bad takes':>9s}")
for name in ("old40", "new60", "all"):
    rs = [r for r in rows if name == "all" or r["set"] == name]
    print(f"{name:8s} {len(rs):5d} {corpus_wer(rs):5.1f}% {np.mean([r['sim'] for r in rs]):6.3f} "
          + (f"{np.mean([r['mos'] for r in rs]):5.2f} " if "mos" in rs[0] else "      ")
          + f"{100 * np.mean([r['wer'] > 0 for r in rs]):8.0f}%")
