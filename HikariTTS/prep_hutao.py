"""Build the Hu Tao fine-tune set from her real English voice lines (never used in pretraining).

Writes data/hutao/wav/*.wav (24 kHz mono), data/hutao/train.txt and val.txt in the
wav|sid|ids|n_samples format. She takes over the existing speaker ID whose median pitch
is closest to hers, so every checkpoint weight shape stays the same.
"""
import json, re, subprocess, sys, random
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from ttsnet.text import phonemize, to_ids  # noqa: E402

ROOT = Path("F:/TTS")
SRC = ROOT / "hutao_voices"
OUT = ROOT / "data/hutao"
WAV = OUT / "wav"
SR = 24000


def clean(t):
    t = re.sub(r"^Media:\S.*?\.ogg\s*", "", t)
    t = re.sub(r"\*\s*sigh\w*\s*\*", " <sigh> ", t, flags=re.I)
    t = re.sub(r"\*\s*(laugh|giggle|chuckle)\w*\s*\*", " <laugh> ", t, flags=re.I)
    t = re.sub(r"\*[^*]*\*", " ", t)           # other stage directions
    t = re.sub(r"[♪~\"“”]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    WAV.mkdir(parents=True, exist_ok=True)
    items = [x for x in json.loads((SRC / "dataset.json").read_text(encoding="utf-8"))
             if x["language"] == "english"]
    rows = []
    for x in items:
        if not x.get("transcript"):
            continue
        text = clean(x["transcript"])
        words = re.findall(r"[A-Za-z']+", text)
        if len(words) < 2:
            continue
        src = SRC / x["local_path"].replace("\\", "/")
        dst = WAV / (Path(x["file"]).stem + ".wav")
        if not dst.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                            "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)], check=True)
        n = sf.info(dst).frames
        if not 0.8 * SR <= n <= 25 * SR:
            continue
        rows.append((dst.as_posix(), text, n))
    phons = phonemize([r[1] for r in rows])

    sid = pick_speaker()
    lines = [f"{w}|{sid}|{' '.join(map(str, to_ids(p)))}|{n}" for (w, _, n), p in zip(rows, phons)]
    random.Random(0).shuffle(lines)
    val, train = lines[:6], lines[6:]
    (OUT / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (OUT / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    secs = sum(r[2] for r in rows) / SR
    print(f"{len(rows)} clips ({secs/60:.1f} min), train {len(train)}, val {len(val)}, speaker id {sid}")


def pick_speaker():
    """Existing speaker with the highest median pitch (closest to her voice)."""
    import collections
    per = collections.defaultdict(list)
    for l in open(ROOT / "data/filelists/libritts_train.txt", encoding="utf-8"):
        w, s = l.split("|")[:2]
        if len(per[s]) < 4:
            per[s].append(w)
    best = []
    for s, ws in per.items():
        f = []
        for w in ws:
            p = ROOT / "data/f0" / Path(w).relative_to(ROOT / "data/libritts_r").with_suffix(".npy")
            if p.exists():
                a = np.load(p).astype(np.float32); f.append(a[a > 0])
        if f:
            best.append((float(np.median(np.concatenate(f))), int(s)))
    best.sort()
    print("highest-pitch speakers (Hz, id):", [(round(a), b) for a, b in best[-5:]])
    return best[-1][1]


if __name__ == "__main__":
    main()
