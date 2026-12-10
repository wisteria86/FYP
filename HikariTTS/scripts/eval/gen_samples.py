#!/usr/bin/env python3
"""
Teacher sanity check: clone the target voice with Qwen3-TTS and synthesize
unseen sentences, laid out for A/B listening against the real clip.

This is the gate described in REPORT.md 2b, run by ear before any training.
If the clone is not convincing here, no amount of student training fixes it.

Usage:
    python gen_samples.py                       # 3 refs x 8 sentences, 0.6B
    python gen_samples.py --model 1.7B --refs ref02.wav
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODELS = {
    "0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}

# Unseen text, deliberately not from the source material: the point is to hear
# whether the voice generalizes, not whether it echoes the reference. Spread
# across the registers a conversational voice has to cover.
SENTENCES = [
    ("01_greeting", "Oh, there you are. I was starting to think you'd forgotten all about me."),
    ("02_question", "So, what do you think happens if we just try it and see?"),
    ("03_excited", "No way! That actually worked on the very first attempt?"),
    ("04_long", "The thing about a long sentence is that it gives a voice room to drift, "
                "so if the timbre is going to wander or the energy is going to sag halfway "
                "through, this is usually where you hear it happen."),
    ("05_numbers", "We counted thirty-seven of them, which is about twice what I expected."),
    ("06_pause", "I could explain it now, or — and hear me out — we could find out the fun way."),
    ("07_teaching", "Let's try that sentence once more, a little slower this time, and listen "
                    "to where the stress falls."),
    ("08_short", "Hmm. Interesting."),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="0.6B")
    ap.add_argument("--refdir", type=Path, default=ROOT / "refs")
    ap.add_argument("--out", type=Path, default=ROOT / "samples")
    ap.add_argument("--refs", nargs="*", default=["ref02.wav", "ref04.wav", "ref08.wav"],
                    help="which reference wavs to try")
    ap.add_argument("--language", default="English")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    manifest = {m["ref"]: m for m in
                json.loads((a.refdir / "refs.json").read_text(encoding="utf-8"))}

    model_id = MODELS[a.model]
    print(f"loading {model_id} on {a.device} ...")
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        model_id, device_map=a.device, dtype=torch.bfloat16)
    print(f"loaded in {time.time()-t0:.0f}s")
    if torch.cuda.is_available():
        print(f"VRAM after load: {torch.cuda.memory_allocated()/2**30:.2f} GiB")

    a.out.mkdir(exist_ok=True)
    total = 0
    for ref_name in a.refs:
        meta = manifest.get(ref_name)
        if meta is None:
            print(f"!! {ref_name} not in refs.json, skipping")
            continue
        ref_path = a.refdir / ref_name
        d = a.out / f"{a.model}_{ref_path.stem}"
        d.mkdir(exist_ok=True)
        # Put the real clip next to the fakes so A/B needs no file hunting.
        shutil.copy(ref_path, d / "00_REAL_reference.wav")
        (d / "reference_text.txt").write_text(meta["text"], encoding="utf-8")

        print(f"\n--- ref {ref_name} ({meta['duration']}s) {meta['title']}")
        for tag, text in SENTENCES:
            t0 = time.time()
            wavs, sr = model.generate_voice_clone(
                text=text, language=a.language,
                ref_audio=str(ref_path), ref_text=meta["text"])
            sf.write(d / f"{tag}.wav", wavs[0], sr)
            dur = len(wavs[0]) / sr
            print(f"  {tag:12s} {dur:5.2f}s audio in {time.time()-t0:5.1f}s "
                  f"(RTF {(time.time()-t0)/max(dur,1e-6):.2f})")
            total += 1

    print(f"\n{total} samples in {a.out}")
    print("Listen to 00_REAL_reference.wav first, then the rest in the same folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
