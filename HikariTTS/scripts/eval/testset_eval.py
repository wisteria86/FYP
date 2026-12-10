"""Single-take test on the 600-sentence held-out set (data/testset_v2, dev/test 300 each), frozen WER recipe
(ttsnet/wer.py) with sentence-level bootstrap intervals, per-stratum WER, ECAPA voice match vs her real clips, and
UTMOSv2 on take 0. Renders with the live engine (ttsnet/live.py, best setting); scores each take raw and with each
--eq presence boost, so EQ effects are measured on identical takes.

  python testset_eval.py runs/ts2_base --split dev --takes 3 --eq 0 7
  python testset_eval.py runs/ts2_new --model runs/xxx/ckpt.pt --split dev
"""
import argparse, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf, librosa, torch
sys.path.insert(0, "F:/TTS")
from ttsnet.live import LiveTTS, MODEL
from ttsnet.eq import presence
from ttsnet.wer import normalize, bootstrap_ci, corpus_wer

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default=str(MODEL))
ap.add_argument("--split", default="dev", choices=["dev", "test", "both"])
ap.add_argument("--takes", type=int, default=3)
ap.add_argument("--eq", type=float, nargs="+", default=[0.0, 7.0])
ap.add_argument("--no-mos", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--kw", default="{}", help="extra infer settings as JSON, e.g. {\"dur_spread\": 1.6}")
ap.add_argument("--onepass", action="store_true", help="single-pass students: fm_steps 1, ac_steps 1, dur_avg 1, dur_temp 0")
a = ap.parse_args()
dev = "cuda"
TS = Path("F:/TTS/data/testset_v2")
rows_in = []
for sp in (["dev", "test"] if a.split == "both" else [a.split]):
    for l in (TS / f"{sp}.tsv").read_text(encoding="utf-8").splitlines():
        i, t, s = l.split("|")
        rows_in.append({"id": i, "text": t, "stratum": s})
if a.limit:
    rows_in = rows_in[:a.limit]
FT = Path("F:/TTS/data/hutao_ft")
REAL = [l.split("|")[0] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher" not in l]

import json as _j
tts = LiveTTS(model=a.model, eq_db=0, **dict((dict(fm_steps=1, ac_steps=1, dur_avg=1, dur_temp=0.0) if a.onepass else {}), **_j.loads(a.kw)))
eqs = sorted(set(a.eq))
dirs = {e: a.out / f"eq{e:g}" for e in eqs}
for d in dirs.values():
    d.mkdir(parents=True, exist_ok=True)
rows, t0 = [], time.time()
for n, r in enumerate(rows_in):
    for k in range(a.takes):
        w = tts.say(r["text"], seed=1234 + 1000 * k + n)
        for e in eqs:
            f = dirs[e] / f"{r['id']}_t{k}.wav"
            sf.write(f, presence(w, tts.sr, gain_db=e) if e else w, tts.sr)
            rows.append({**r, "take": k, "eq": e, "file": str(f), "dur_s": len(w) / tts.sr})
    if n % 50 == 0:
        print(f"rendered {n}/{len(rows_in)} ({time.time() - t0:.0f}s)", flush=True)
del tts; torch.cuda.empty_cache()

from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                     savedir="F:/TTS/.cache/ecapa")
def emb(p):
    x = librosa.load(p, sr=16000)[0]
    e = spk.encode_batch(torch.from_numpy(x)[None]).squeeze().detach().cpu().numpy()
    return e / np.linalg.norm(e)
ref = np.mean([emb(p) for p in REAL], 0); ref /= np.linalg.norm(ref)
for n, r in enumerate(rows):
    x = librosa.load(r["file"], sr=16000)[0]
    r["hyp_raw"] = " ".join(s.text for s in wm.transcribe(x, language="en", beam_size=5, condition_on_previous_text=False)[0])
    r["ref"], r["hyp"] = normalize(r["text"]), normalize(r["hyp_raw"])
    r["sim"] = float(emb(r["file"]) @ ref)
    if n % 500 == 0:
        print(f"scored {n}/{len(rows)}", flush=True)
del wm, spk; torch.cuda.empty_cache()
if not a.no_mos:
    os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
    import utmosv2
    m = utmosv2.create_model(pretrained=True, device=dev)
    for e, d in dirs.items():
        sub = d.parent / f"mos_eq{e:g}"; sub.mkdir(exist_ok=True)
        for r in rows:
            if r["eq"] == e and r["take"] == 0:
                p = sub / Path(r["file"]).name
                if not p.exists():
                    os.link(r["file"], p)
        pred = m.predict(input_dir=str(sub), device=dev, num_workers=0, verbose=False)
        mos = {Path(p["file_path"]).name: p["predicted_mos"] for p in pred}
        for r in rows:
            if r["eq"] == e and Path(r["file"]).name in mos:
                r["mos"] = float(mos[Path(r["file"]).name])
with open(a.out / "takes.jsonl", "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")

print(f"\n{a.model}  split {a.split}  {len(rows_in)} sentences x {a.takes} takes")
for e in eqs:
    rs = [r for r in rows if r["eq"] == e]
    w, lo, hi = bootstrap_ci([r["ref"] for r in rs], [r["hyp"] for r in rs], [r["id"] for r in rs])
    mos = [r["mos"] for r in rs if "mos" in r]
    print(f"eq +{e:g} dB: WER {w:.2f}% [{lo:.2f}, {hi:.2f}]  voice {np.mean([r['sim'] for r in rs]):.3f}  "
          + (f"MOS {np.mean(mos):.2f}  " if mos else "") + f"bad takes {100 * np.mean([r['ref'] != r['hyp'] for r in rs]):.0f}%")
    print("   by stratum: " + ", ".join(f"{s} {corpus_wer([r['ref'] for r in rs if r['stratum'] == s], [r['hyp'] for r in rs if r['stratum'] == s]):.1f}%"
                                       for s in sorted({r['stratum'] for r in rs})))
