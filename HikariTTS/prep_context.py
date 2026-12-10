"""Precompute word-meaning features for the Hu Tao fine-tune set.

  python prep_context.py
Writes data/hutao_ft/text.tsv (wav|text) and data/hutao_ft/ctx.pt:
  {wav_path: (word vectors [W, 256] float16, token->word index [T] int16)}
and checks that each transcript still phonemizes to the ids in the filelists.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_hutao import clean  # noqa: E402
from ttsnet.context import WordContext  # noqa: E402
from ttsnet.text import phonemize, to_ids  # noqa: E402

ROOT = Path("F:/TTS")
FT = ROOT / "data/hutao_ft"


def main():
    text = {}
    for l in (ROOT / "teacher/filtered/metadata.csv").read_text(encoding="utf-8").splitlines():
        f, t = l.split("|", 1)
        text[f] = t
    extra = FT / "extra_text.tsv"  # later teacher sets (prep_more.py), keyed by full path
    if extra.exists():
        for l in extra.read_text(encoding="utf-8").splitlines():
            p, t = l.split("|", 1)
            text[p] = t
    for x in json.loads((ROOT / "hutao_voices/dataset.json").read_text(encoding="utf-8")):
        if x["language"] == "english" and x.get("transcript"):
            text.setdefault(Path(x["file"]).stem + ".wav", clean(x["transcript"]))
    rows = {}
    for fl in ["train.txt", "val.txt"]:
        for l in (FT / fl).read_text(encoding="utf-8").splitlines():
            w, _, ids, _ = l.split("|")
            rows[w] = ids
    paths = sorted(rows)
    texts = [text[p] if p in text else text[Path(p).name] for p in paths]
    phons = phonemize(texts)
    bad = sum(" ".join(map(str, to_ids(p))) != rows[w] for w, p in zip(paths, phons))
    print(f"{len(paths)} clips, {bad} whose transcript no longer phonemizes to the filelist ids")
    (FT / "text.tsv").write_text("\n".join(f"{p}|{t}" for p, t in zip(paths, texts)) + "\n", encoding="utf-8")
    wc = WordContext("cuda" if torch.cuda.is_available() else "cpu")
    out, exact = {}, 0
    B = 64
    for i in range(0, len(paths), B):
        vecs = wc.word_vectors(texts[i:i + B])
        idxs = wc.token_word_index(texts[i:i + B], phons[i:i + B])
        for p, v, ix, ph in zip(paths[i:i + B], vecs, idxs, phons[i:i + B]):
            out[p] = (torch.from_numpy(v.astype(np.float16)), torch.from_numpy(ix.astype(np.int16)))
    torch.save(out, FT / "ctx.pt")
    print(f"saved {len(out)} -> {FT / 'ctx.pt'}; {100 * WordContext.n_exact / WordContext.n_seen:.1f}% of phoneme tokens matched exactly to a word")


if __name__ == "__main__":
    main()
