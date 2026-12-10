"""Build the Hu Tao fine-tune filelists (PLAN.md §7) from the filtered teacher set plus her real clips.

data/hutao_ft/wav/teacher/*.wav : filtered Qwen3-TTS takes (24 kHz)
data/hutao_ft/wav/real/*.wav    : her real clips (only those with matching transcripts)
train.txt : teacher clips + real clips oversampled x REAL_X ; val.txt : 100 teacher + 5 real held out
All lines use speaker id SID (the existing slot the trial used), so every weight shape is unchanged.
"""
import random
import shutil
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, "F:/TTS")
from ttsnet.text import phonemize, to_ids  # noqa: E402

ROOT = Path("F:/TTS")
OUT = ROOT / "data/hutao_ft"
SID, REAL_X, N_VAL = 592, 8, 100


def main():
    (OUT / "wav/teacher").mkdir(parents=True, exist_ok=True)
    (OUT / "wav/real").mkdir(parents=True, exist_ok=True)
    src = ROOT / "teacher/filtered"
    rows = []
    for l in (src / "metadata.csv").read_text(encoding="utf-8").splitlines():
        f, text = l.split("|", 1)
        dst = OUT / "wav/teacher" / f
        if not dst.exists():
            shutil.copy(src / "wavs" / f, dst)
        rows.append((dst.as_posix(), text, sf.info(dst).frames))
    ids = [" ".join(map(str, to_ids(p))) for p in phonemize([r[1] for r in rows])]
    teacher = [f"{w}|{SID}|{i}|{n}" for (w, _, n), i in zip(rows, ids)]
    random.Random(0).shuffle(teacher)

    def real(listfile):
        out = []
        for l in (ROOT / "data/hutao" / listfile).read_text(encoding="utf-8").splitlines():
            w, _, i, n = l.split("|")
            dst = OUT / "wav/real" / Path(w).name
            if not dst.exists():
                shutil.copy(w, dst)
            out.append(f"{dst.as_posix()}|{SID}|{i}|{n}")
        return out

    real_train, real_val = real("train.txt"), real("val.txt")
    train = teacher[N_VAL:] + real_train * REAL_X
    random.Random(1).shuffle(train)
    (OUT / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (OUT / "val.txt").write_text("\n".join(teacher[:N_VAL] + real_val) + "\n", encoding="utf-8")
    sec = lambda ls: sum(int(l.rsplit("|", 1)[1]) for l in ls) / 24000 / 3600
    print(f"train: {len(teacher) - N_VAL} teacher ({sec(teacher[N_VAL:]):.2f} h) + "
          f"{len(real_train)} real x{REAL_X} ({sec(real_train * REAL_X):.2f} h); val {N_VAL}+{len(real_val)}")


if __name__ == "__main__":
    main()
