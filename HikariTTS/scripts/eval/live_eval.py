"""Phase 5 check of ttsnet/live.py: stream multi-sentence replies and measure what a listener gets.

Paragraphs = the 100 held-out teacher lines in groups of 3 (34 paragraphs). For each: time to first audio,
render time per sentence vs its audio length (does rendering keep ahead of playback?), and Whisper large-v3
WER of the joined reply. Writes OUT/para_XX.wav and OUT/live.json; also renders OUT/demo.wav from --demo text.

  python live_eval.py runs/live_eval
"""
import argparse, json, re, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "F:/TTS")
from ttsnet.live import LiveTTS, split_sentences

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--demo", default="Hey, you made it! I was starting to think you'd gotten lost again. "
                "Come on, the lanterns are already lit, and I saved you the best spot by the river. "
                "Oh, and don't worry about the fee. Tonight, it's on me!")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
FT = Path("F:/TTS/data/hutao_ft")
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
L = [text[l.split("|")[0]] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher/" in l]
paras = [" ".join(L[i:i + 3]) for i in range(0, len(L), 3)]

t0 = time.time()
tts = LiveTTS(seed=1234)
print(f"load + warm-up {time.time() - t0:.1f}s", flush=True)

rows = []
for pi, p in enumerate(paras):
    t = time.perf_counter(); first = None; parts = []; stalls = 0; play_end = None
    for s, w in tts.stream(p):
        now = time.perf_counter() - t
        if first is None:
            first = now; play_end = now
        elif now > play_end:  # this chunk arrived after the previous one would have finished playing
            stalls += 1; play_end = now
        play_end += len(w) / tts.sr
        parts.append(w)
    wav = np.concatenate(parts)
    sf.write(a.out / f"para_{pi:02d}.wav", wav, tts.sr)
    rows.append({"para": pi, "text": p, "n_sent": len(split_sentences(p)), "first_audio_s": first,
                 "audio_s": len(wav) / tts.sr, "stalls": stalls, "file": str(a.out / f"para_{pi:02d}.wav")})
sf.write(a.out / "demo.wav", tts.synthesize(a.demo), tts.sr)
del tts
import torch; torch.cuda.empty_cache()

import librosa, jiwer
from faster_whisper import WhisperModel
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
for r in rows:
    w = librosa.load(r["file"], sr=16000)[0]
    r["hyp"] = norm(" ".join(s.text for s in wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    r["wer"] = jiwer.wer(norm(r["text"]), r["hyp"])
json.dump(rows, open(a.out / "live.json", "w"), indent=1)
fa = np.array([r["first_audio_s"] for r in rows])
print(f"paragraphs {len(rows)}, sentences/para {np.mean([r['n_sent'] for r in rows]):.1f}, audio/para {np.mean([r['audio_s'] for r in rows]):.1f}s")
print(f"time to first audio: median {np.median(fa):.2f}s, max {fa.max():.2f}s; stalls after first chunk: {sum(r['stalls'] for r in rows)}")
print(f"WER (joined replies): {100 * jiwer.wer([norm(r['text']) for r in rows], [r['hyp'] for r in rows]):.1f}%")
