"""Decoder fine-tune 2 data (reports/Smoother TTS sound quality.md, step 3): teacher-generated clips brightened with
the live post-filter (matched EQ + de-esser, both chosen by ear) so the decoder learns that sound directly; real
clips copied unchanged and repeated so they are ~half of the training lines. CPU only.
Writes data/hutao_ft/wav_eq/<same subpaths> and data/hutao_ft/train_eq.txt."""
import os, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "F:/TTS")
from ttsnet.eq import matched, deess
FT = Path("F:/TTS/data/hutao_ft")
SRC, DST = "F:/TTS/data/hutao_ft/wav/", "F:/TTS/data/hutao_ft/wav_eq/"  # forward slashes, as written in the lists
lines = (FT / "train_v2.txt").read_text(encoding="utf-8").splitlines()
real, gen = [], []
for n, l in enumerate(lines):
    p = l.split("|")[0]; q = p.replace(SRC, DST)
    Path(q).parent.mkdir(parents=True, exist_ok=True)
    if "/wav/real/" in p:
        if not os.path.exists(q):
            shutil.copyfile(p, q)
        real.append(l.replace(SRC, DST))
    else:
        if not os.path.exists(q):
            y, sr = sf.read(p, dtype="float32")
            sf.write(q, deess(matched(y, sr), sr), sr, subtype="PCM_16")
        gen.append(l.replace(SRC, DST))
    if n % 1000 == 0:
        print(n, len(lines), flush=True)
rep = max(1, round(len(gen) / max(len(real), 1)))
out = gen + real * rep
(FT / "train_eq.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"generated {len(gen)} (EQ + de-essed), real {len(real)} x {rep} -> {len(out)} lines")
