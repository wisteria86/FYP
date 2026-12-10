"""Add newly filtered teacher sets to the Hu Tao fine-tune data without touching val.txt.

  python prep_more.py teacher/filtered2:teacher2 teacher/filtered_lessons:lessons
Each <filtered dir>:<tag> is copied to data/hutao_ft/wav/<tag>/ (file names kept, so tags keep
them apart from the first set) and appended to train.txt. The first build's train.txt is kept
as train_v1.txt; rerunning starts from it again, so it is safe to repeat. Texts go to
data/hutao_ft/extra_text.tsv (file|text) for prep_context.py. Val lines are never changed.
"""
import shutil
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ttsnet.text import phonemize, to_ids  # noqa: E402

ROOT = Path("F:/TTS")
FT = ROOT / "data/hutao_ft"
SID = 592


def main():
    v1 = FT / "train_v1.txt"
    if not v1.exists():
        shutil.copy(FT / "train.txt", v1)
    train = v1.read_text(encoding="utf-8").splitlines()
    val = {l.split("|")[0] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines()}
    extra, added = [], []
    for spec in sys.argv[1:]:
        src, tag = spec.split(":")
        src = ROOT / src
        (FT / "wav" / tag).mkdir(parents=True, exist_ok=True)
        rows = []
        for l in (src / "metadata.csv").read_text(encoding="utf-8").splitlines():
            f, text = l.split("|", 1)
            dst = FT / "wav" / tag / f
            if not dst.exists():
                shutil.copy(src / "wavs" / f, dst)
            rows.append((dst.as_posix(), text, sf.info(dst).frames))
        ids = [" ".join(map(str, to_ids(p))) for p in phonemize([r[1] for r in rows])]
        new = [f"{w}|{SID}|{i}|{n}" for (w, _, n), i in zip(rows, ids) if w not in val]
        added += new
        extra += [f"{w}|{t}" for w, t, _ in rows]
        print(f"{tag}: {len(new)} clips, {sum(n for _, _, n in rows) / 24000 / 3600:.2f} h", flush=True)
    (FT / "train.txt").write_text("\n".join(train + added) + "\n", encoding="utf-8")
    (FT / "extra_text.tsv").write_text("\n".join(extra) + "\n", encoding="utf-8")
    sec = sum(int(l.rsplit("|", 1)[1]) for l in train + added) / 24000 / 3600
    print(f"train.txt: {len(train)} old + {len(added)} new lines, {sec:.2f} h total (real clips still x8); val unchanged")


if __name__ == "__main__":
    main()
