#!/usr/bin/env python3
"""Unpack one LibriTTS-R parquet shard (Hugging Face mirror) into the standard
LibriTTS_R/<subset>/<speaker>/<chapter>/<id>.wav + .normalized.txt layout,
then delete the shard. Safe to re-run."""

import sys
from pathlib import Path

import pyarrow.parquet as pq

SUBSET_DIR = {"dev.clean": "dev-clean", "train.clean.100": "train-clean-100",
              "train.clean.360": "train-clean-360"}


def main(shard: str, root: str) -> int:
    shard_p = Path(shard)
    subset = SUBSET_DIR[shard_p.parent.name]
    out_root = Path(root) / "LibriTTS_R" / subset
    n = 0
    # Open through a Python handle we control: on Windows the shard cannot be
    # deleted while pyarrow still holds it open.
    with open(shard_p, "rb") as fh:
        f = pq.ParquetFile(fh)
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=["audio", "text_normalized", "speaker_id",
                                              "chapter_id", "id"]).to_pylist()
            for r in t:
                d = out_root / r["speaker_id"] / r["chapter_id"]
                d.mkdir(parents=True, exist_ok=True)
                wav = d / f"{r['id']}.wav"
                if not wav.exists():
                    wav.write_bytes(r["audio"]["bytes"])
                (d / f"{r['id']}.normalized.txt").write_text(r["text_normalized"], encoding="utf-8")
                n += 1
        del f
    shard_p.unlink()
    print(f"{shard_p.name}: {n} utterances -> {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
