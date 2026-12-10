"""Pitch (F0) track for every clip, aligned to the model's feature frames.
Frame i of our features is centred on sample i*hop + 128 (reflect pad 384, no centring),
so harvest's track is resampled onto exactly those times and refined with stonemask.
Writes data/f0/<same relative path>.npy (float16 Hz, 0 = unvoiced). Resumable.
Runs at below-normal priority so the training data loader keeps the CPU it needs.
Usage: python -I extract_f0.py <filelist>... [--workers 8]"""
import sys, os, time, ctypes
from pathlib import Path
from multiprocessing import Pool
import numpy as np, soundfile as sf, pyworld as pw

ROOT = Path("F:/TTS/data")
SRC = Path(os.environ.get("F0_SRC", ROOT / "libritts_r"))
DST = Path(os.environ.get("F0_DST", ROOT / "f0"))
HOP, SR = 256, 24000


def f0_path(wav):
    return DST / Path(wav).relative_to(SRC).with_suffix(".npy")


def low_priority():
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def one(wav):
    out = f0_path(wav)
    if out.exists():
        return 0
    y, sr = sf.read(wav, dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    assert sr == SR, (wav, sr)
    n = len(y) // HOP
    t_ours = (np.arange(n) * HOP + 128) / SR
    f0, t = pw.harvest(y, SR, f0_floor=55, f0_ceil=600, frame_period=HOP / SR * 1000)
    f = np.interp(t_ours, t, f0)
    f[np.interp(t_ours, t, (f0 > 0).astype(float)) < 0.5] = 0
    f = pw.stonemask(y, f, t_ours, SR)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, f.astype(np.float16))
    os.replace(tmp, out)
    return 1


if __name__ == "__main__":
    args = sys.argv[1:]
    workers = 8
    if "--workers" in args:
        i = args.index("--workers"); workers = int(args[i + 1]); del args[i:i + 2]
    wavs = []
    for fl in args:
        wavs += [l.split("|", 1)[0] for l in open(fl, encoding="utf-8") if l.strip()]
    wavs = sorted(set(wavs))
    todo = [w for w in wavs if not f0_path(w).exists()]
    print(f"{len(wavs)} clips, {len(todo)} to do, {workers} workers", flush=True)
    t0, done = time.time(), 0
    with Pool(workers, initializer=low_priority) as pool:
        for r in pool.imap_unordered(one, todo, chunksize=16):
            done += 1
            if done % 2000 == 0:
                el = time.time() - t0
                print(f"{done}/{len(todo)}  {el/60:.0f} min  eta {el/done*(len(todo)-done)/60:.0f} min", flush=True)
    print(f"finished in {(time.time()-t0)/60:.0f} min", flush=True)
