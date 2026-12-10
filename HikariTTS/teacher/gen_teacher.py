"""Batched Qwen3-TTS teacher generation in Hu Tao's voice (PLAN.md §7).

Each reference clip is encoded once (create_voice_clone_prompt); lines are spread
round-robin over the references and read in batches of --batch. Writes
<out>/utt<line>_t<take>.wav (24 kHz) and manifest.0.jsonl in the format
voice-distill's 03_filter_dataset.py reads. Resumable: existing wavs are skipped.
Stop safely by creating <out>/STOP (the current batch finishes first).

  python gen_teacher.py --prompts lines.txt --refs ref01.wav ref03.wav --out raw
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("F:/TTS")
MODELS = {"0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--refs", nargs="+", required=True, help="file names in F:/TTS/refs")
    ap.add_argument("--model", choices=MODELS, default="0.6B")
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines (pilot)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from qwen_tts import Qwen3TTSModel

    meta = {m["ref"]: m for m in json.loads((ROOT / "refs/refs.json").read_text(encoding="utf-8"))}
    lines = [l.strip() for l in a.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        lines = lines[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)

    model = Qwen3TTSModel.from_pretrained(MODELS[a.model], device_map="cuda:0", dtype=torch.bfloat16)
    prompts = {r: model.create_voice_clone_prompt(ref_audio=str(ROOT / "refs" / r),
                                                  ref_text=meta[r]["text"])
               for r in a.refs}

    # (line, take, ref) jobs still to do, grouped by ref so a batch shares one prompt
    jobs = {r: [] for r in a.refs}
    for i, text in enumerate(lines):
        ref = a.refs[i % len(a.refs)]
        for k in range(a.takes):
            if not (a.out / f"utt{i:06d}_t{k}.wav").exists():
                jobs[ref].append((i, k, text))
    todo = sum(len(v) for v in jobs.values())
    print(f"{len(lines)} lines x {a.takes} takes, {todo} to do, refs {a.refs}, model {a.model}", flush=True)

    t0, done, audio_s = time.time(), 0, 0.0
    with open(a.out / "manifest.0.jsonl", "a", encoding="utf-8") as man:
        for ref, js in jobs.items():
            for b in range(0, len(js), a.batch):
                if (a.out / "STOP").exists():
                    (a.out / "STOP").unlink()
                    print("STOP file: exiting cleanly", flush=True)
                    return
                chunk = js[b:b + a.batch]
                torch.manual_seed(hash((ref, chunk[0][0], chunk[0][1])) & 0x7FFFFFFF)
                # cap length: normal takes are <= 0.9 s/word; a take that never ends would otherwise
                # run to 2048 codec tokens (~170 s) and stall the batch for half an hour
                cap = int(12.5 * (3 + 1.0 * max(len(c[2].split()) for c in chunk)))
                try:
                    wavs, sr = model.generate_voice_clone(
                        text=[c[2] for c in chunk], language=["English"] * len(chunk),
                        voice_clone_prompt=prompts[ref] * len(chunk), max_new_tokens=cap)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"OOM on batch at line {chunk[0][0]}; retrying one by one", flush=True)
                    wavs = []
                    for c in chunk:
                        w, sr = model.generate_voice_clone(text=c[2], language="English",
                                                           voice_clone_prompt=prompts[ref], max_new_tokens=cap)
                        wavs.append(w[0])
                for (i, k, text), w in zip(chunk, wavs):
                    name = f"utt{i:06d}_t{k}.wav"
                    tmp = a.out / (name + ".tmp")
                    sf.write(tmp, np.asarray(w, dtype=np.float32), sr, subtype="PCM_16", format="WAV")
                    os.replace(tmp, a.out / name)
                    audio_s += len(w) / sr
                    man.write(json.dumps({"id": name[:-4], "line": i, "take": k, "text": text,
                                          "emotion": None, "ref": ref, "wav": name, "sr": sr}) + "\n")
                man.flush()
                done += len(chunk)
                if done % 40 < len(chunk):
                    el = time.time() - t0
                    print(f"{done}/{todo}  {el/60:.0f} min  {audio_s/el:.2f}x realtime  "
                          f"eta {el/done*(todo-done)/3600:.1f} h", flush=True)
    print(f"finished: {done} takes, {audio_s/3600:.2f} h audio in {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
