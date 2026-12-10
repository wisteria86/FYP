"""Score presence-EQ variants on the existing best-setting takes (runs/dur_avg16ceil, 400 takes; no re-render).
Same metrics as single_take_eval.py: Whisper large-v3 WER, ECAPA voice match vs her real clips, UTMOSv2,
plus the presence ratio (1-4 kHz vs <1 kHz energy; teacher 0.20, her real clips 0.29).

  python eq_eval.py runs/eq_eval
"""
import argparse, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf, librosa, jiwer, torch
sys.path.insert(0, "F:/TTS")
from ttsnet.eq import presence

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--src", default="runs/dur_avg16ceil")
a = ap.parse_args()
VARS = {"eq0": dict(gain_db=0), "p3": dict(gain_db=3), "p5": dict(gain_db=5), "p7": dict(gain_db=7),
        "p5s3": dict(gain_db=5, shelf_db=3)}
rows0 = [json.loads(l) for l in open(Path(a.src) / "takes.jsonl", encoding="utf-8")]
FT = Path("F:/TTS/data/hutao_ft")
REAL = [l.split("|")[0] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher" not in l]


def pres(y, sr=24000):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    return S[(f > 1000) & (f < 4000)].sum() / S[f < 1000].sum()


rows = []
for v, kw in VARS.items():
    d = a.out / v; d.mkdir(parents=True, exist_ok=True)
    for r in rows0:
        y, _ = sf.read(r["file"], dtype="float32")
        z = presence(y, 24000, **kw)
        f = d / Path(r["file"]).name
        sf.write(f, z, 24000)
        rows.append({"v": v, "line": r["line"], "take": r["take"], "set": r["set"], "file": str(f), "text": r["text"], "pres": float(pres(z))})
print("EQ applied", flush=True)

dev = "cuda"
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev}, savedir="F:/TTS/.cache/ecapa")
def emb(p):
    w = librosa.load(p, sr=16000)[0]
    e = spk.encode_batch(torch.from_numpy(w)[None]).squeeze().detach().cpu().numpy()
    return e / np.linalg.norm(e)
ref = np.mean([emb(p) for p in REAL], 0); ref /= np.linalg.norm(ref)
for r in rows:
    w = librosa.load(r["file"], sr=16000)[0]
    r["hyp"] = norm(" ".join(s.text for s in wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    r["ref"] = norm(r["text"]); r["wer"] = jiwer.wer(r["ref"], r["hyp"]) if r["ref"] else 0.0
    r["sim"] = float(emb(r["file"]) @ ref)
del wm, spk; torch.cuda.empty_cache()
os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
import utmosv2
m = utmosv2.create_model(pretrained=True, device=dev)
for v in VARS:
    pred = m.predict(input_dir=str(a.out / v), device=dev, num_workers=0, verbose=False)
    mos = {Path(p["file_path"]).name: p["predicted_mos"] for p in pred}
    for r in rows:
        if r["v"] == v:
            r["mos"] = float(mos[Path(r["file"]).name])
with open(a.out / "eq.jsonl", "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")
print(f"{'variant':8s} {'WER':>6s} {'voice':>6s} {'MOS':>5s} {'presence':>8s}")
for v in VARS:
    rs = [r for r in rows if r["v"] == v]
    print(f"{v:8s} {100 * jiwer.wer([r['ref'] for r in rs], [r['hyp'] for r in rs]):5.1f}% {np.mean([r['sim'] for r in rs]):6.3f} "
          f"{np.mean([r['mos'] for r in rs]):5.2f} {np.median([r['pres'] for r in rs]):8.2f}")
