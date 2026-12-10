#!/usr/bin/env python3
"""Build train/val filelists from extracted LibriTTS-R.

Reads <spk>/<chapter>/<utt>.wav + <utt>.normalized.txt, phonemizes with
espeak-ng, and writes  wav|sid|ids|n_samples.  Speaker IDs are assigned in
sorted order and saved, so the mapping is stable across runs.

The fine-tune voice data (hutao_voices, refs, ab) is never read here.

    python preprocess_libritts.py --subsets train-clean-100 train-clean-360
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ttsnet.text import phonemize, to_ids  # noqa: E402

SR = 24000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "libritts_r" / "LibriTTS_R")
    ap.add_argument("--subsets", nargs="+", default=["train-clean-100", "train-clean-360"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "filelists")
    ap.add_argument("--val-per-speaker", type=int, default=0,
                    help="hold out N utterances per speaker (default: use dev-clean)")
    ap.add_argument("--val-subset", default="dev-clean")
    ap.add_argument("--min-sec", type=float, default=0.8)
    ap.add_argument("--max-sec", type=float, default=14.0)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    def collect(subset):
        items = []
        for wav in sorted((a.root / subset).rglob("*.wav")):
            txt = wav.with_suffix(".normalized.txt")
            if not txt.exists():
                continue
            spk = wav.parent.parent.name
            items.append((wav, spk, txt.read_text(encoding="utf-8").strip()))
        return items

    train = [it for s in a.subsets for it in collect(s)]
    val = collect(a.val_subset) if a.val_subset else []
    speakers = sorted({spk for _, spk, _ in train})
    spk_to_id = {s: i for i, s in enumerate(speakers)}
    print(f"train utterances {len(train)}, speakers {len(speakers)}, val {len(val)}")

    unknown = Counter()

    def process(items, path, allow_unknown_spk):
        kept = dropped = 0
        secs = 0.0
        with open(path, "w", encoding="utf-8") as f:
            for i in range(0, len(items), a.chunk):
                chunk = items[i:i + a.chunk]
                infos = []
                for wav, spk, text in chunk:
                    try:
                        info = sf.info(str(wav))
                    except Exception:
                        infos.append(None); continue
                    infos.append(info)
                ok = [(it, inf) for it, inf in zip(chunk, infos)
                      if inf is not None and inf.samplerate == SR
                      and a.min_sec <= inf.duration <= a.max_sec]
                dropped += len(chunk) - len(ok)
                phons = phonemize([it[2] for it, _ in ok])
                for ((wav, spk, text), inf), ph in zip(ok, phons):
                    ids = to_ids(ph, unknown)
                    if len(ids) < 2:
                        dropped += 1; continue
                    sid = spk_to_id.get(spk, 0 if allow_unknown_spk else None)
                    if sid is None:
                        dropped += 1; continue
                    f.write(f"{wav.as_posix()}|{sid}|{' '.join(map(str, ids))}|{inf.frames}\n")
                    kept += 1; secs += inf.duration
                print(f"  {path.name}: {min(i + a.chunk, len(items))}/{len(items)} "
                      f"kept {kept} ({secs/3600:.1f} h)", flush=True)
        return kept, dropped, secs

    k, dr, s = process(train, a.out / "libritts_train.txt", False)
    print(f"train: kept {k}, dropped {dr}, {s/3600:.1f} h")
    # dev-clean speakers are unseen; map them to speaker 0 for loss monitoring only
    vk, vdr, vs = process(val[:600], a.out / "libritts_val.txt", True)
    print(f"val: kept {vk}, {vs/60:.1f} min")
    (a.out / "libritts_speakers.json").write_text(json.dumps(spk_to_id, indent=0), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    if unknown:
        print("unmapped phoneme characters (dropped):",
              ", ".join(f"{repr(c)}x{n}" for c, n in unknown.most_common(15)))


if __name__ == "__main__":
    main()
