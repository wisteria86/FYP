#!/usr/bin/env python3
"""Step 3: score every teacher take, keep the best clean take per line, and write
a Piper-ready dataset (22.05 kHz mono 16-bit wavs + metadata.csv `file|text`).

Synthetic data is only as good as its worst 5%. Zero-shot teachers sometimes skip
or repeat words, drift to another timbre, hallucinate breaths/laughs, or trail off
into noise. A VITS student copies all of that faithfully, so we reject:
  * ASR mismatch   : character error rate (CER) vs the prompt > --max-cer
  * speaker drift  : cosine similarity to the reference voice < --min-sim
  * bad shape      : too short/long, clipped, too quiet, long internal silences
Then, per line, keep the take with the best combined score.

Emotion mode is automatic: if the manifest has `emotion` values, the speaker threshold
is computed per emotion (emotional speech naturally scores lower against a neutral
reference) and metadata.csv is written in Piper's multi-speaker form
`file|emotion|text`, so each emotion becomes a selectable speaker id.

Usage:
  pip install faster-whisper speechbrain torchaudio librosa soundfile jiwer
  python 03_filter_dataset.py --raw data/raw --ref ref.wav --lang ja --out data/piper
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 24000


# ---------- text normalization / CER (pure python, testable) ----------
def norm_text(s: str, lang: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    if lang == "ja":
        # Compare in hiragana so ASR kanji/kana choices do not count as errors
        # when pyopenjtalk is available; otherwise compare raw characters.
        try:
            import pyopenjtalk
            s = "".join(pyopenjtalk.g2p(s, kana=True))
            s = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
        except ImportError:
            pass
        return re.sub(r"[^\w]", "", s)
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


# ---------- audio checks (pure numpy, testable) ----------
def audio_stats(wav: np.ndarray, sr: int, top_db: float = 40.0):
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    frame = int(0.02 * sr)
    n = max(1, len(wav) // frame)
    rms = np.sqrt(np.mean(wav[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    voiced = db > -top_db
    # longest run of silence strictly inside the voiced region
    idx = np.flatnonzero(voiced)
    longest = 0
    if idx.size:
        inner = ~voiced[idx[0]: idx[-1] + 1]
        run = 0
        for v in inner:
            run = run + 1 if v else 0
            longest = max(longest, run)
    return {
        "dur": len(wav) / sr,
        "peak": peak,
        "clip_frac": float(np.mean(np.abs(wav) > 0.999)),
        "rms_db": float(20 * np.log10(np.sqrt(np.mean(wav ** 2)) + 1e-12)),
        "max_gap": longest * 0.02,
    }


def loudness_normalize(wav: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    rms = np.sqrt(np.mean(wav ** 2)) + 1e-12
    out = wav * (10 ** (target_db / 20) / rms)
    peak = np.max(np.abs(out))
    return out * (0.95 / peak) if peak > 0.95 else out


# ---------- heavy models (lazy) ----------
class Scorer:
    def __init__(self, lang, ref_wavs, device, asr_model):
        from faster_whisper import WhisperModel
        from speechbrain.inference.speaker import EncoderClassifier

        self.lang = lang
        compute = "float16" if device == "cuda" else "int8"
        self.asr = WhisperModel(asr_model, device=device, compute_type=compute)
        self.spk = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
        self.ref_emb = np.mean([self.embed(*self.load16k(p)) for p in ref_wavs], axis=0)
        self.ref_emb /= np.linalg.norm(self.ref_emb)

    @staticmethod
    def load16k(path):
        import librosa
        wav, _ = librosa.load(path, sr=16000, mono=True)
        return wav, 16000

    def embed(self, wav, sr):
        import torch
        with torch.no_grad():
            e = self.spk.encode_batch(torch.from_numpy(wav).float()[None]).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)

    def score(self, path, text):
        wav16, sr16 = self.load16k(path)
        segs, _ = self.asr.transcribe(wav16, language=self.lang, beam_size=5,
                                      condition_on_previous_text=False)
        hyp = "".join(s.text for s in segs)
        c = cer(norm_text(text, self.lang), norm_text(hyp, self.lang))
        sim = float(np.dot(self.embed(wav16, sr16), self.ref_emb))
        return {"hyp": hyp, "cer": c, "sim": sim}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="dir from step 2 (manifest.*.jsonl + wavs)")
    ap.add_argument("--ref", nargs="+", required=True,
                    help="reference clip(s) of the target voice (in emotion mode: all emotion refs)")
    ap.add_argument("--lang", choices=["en", "ja"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--asr-model", default="large-v3",
                    help="faster-whisper model; for ja consider kotoba-tech/kotoba-whisper-v2.0-faster")
    ap.add_argument("--max-cer", type=float, default=0.05)
    ap.add_argument("--min-sim", type=float, default=None,
                    help="default: median sim - 2*MAD of all takes (adaptive)")
    ap.add_argument("--min-dur", type=float, default=0.8)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--max-gap", type=float, default=0.8, help="longest internal silence, s")
    ap.add_argument("--real-clips", type=Path, default=None,
                    help="clips.csv from 00_extract_reference.py: real character audio is mixed "
                         "into the student set (check the transcripts first)")
    a = ap.parse_args()

    import librosa

    rows = []
    for m in sorted(a.raw.glob("manifest.*.jsonl")):
        rows += [json.loads(l) for l in m.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(rows)} takes")

    scorer = Scorer(a.lang, a.ref, a.device, a.asr_model)
    scores_path = a.out / "scores.jsonl"
    a.out.mkdir(parents=True, exist_ok=True)
    with open(scores_path, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            wav, sr = sf.read(a.raw / r["wav"], dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            r.update(audio_stats(wav, sr))
            r.update(scorer.score(a.raw / r["wav"], r["text"]))
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"scored {i}/{len(rows)}")

    multi = any(r.get("emotion") for r in rows)
    min_sim = {}
    for emo in {r.get("emotion") for r in rows}:
        sims = np.array([r["sim"] for r in rows if r.get("emotion") == emo])
        if a.min_sim is not None:
            min_sim[emo] = a.min_sim
        else:
            mad = np.median(np.abs(sims - np.median(sims)))
            min_sim[emo] = float(np.median(sims) - 2 * 1.4826 * mad)
        print(f"speaker-sim threshold [{emo or 'all'}] = {min_sim[emo]:.3f}")

    reasons, best = {}, {}
    for r in rows:
        why = None
        if r["cer"] > a.max_cer: why = "cer"
        elif r["sim"] < min_sim[r.get("emotion")]: why = "speaker"
        elif not (a.min_dur <= r["dur"] <= a.max_dur): why = "duration"
        elif r["clip_frac"] > 0.001: why = "clipping"
        elif r["rms_db"] < -45: why = "too_quiet"
        elif r["max_gap"] > a.max_gap: why = "long_pause"
        if why:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        key = r["line"]
        s = r["sim"] - 2.0 * r["cer"]
        if key not in best or s > best[key][0]:
            best[key] = (s, r)

    wav_dir = a.out / "wavs"
    wav_dir.mkdir(exist_ok=True)
    total = 0.0
    with open(a.out / "metadata.csv", "w", encoding="utf-8") as meta:
        for _, r in sorted(best.values(), key=lambda x: x[1]["line"]):
            wav, _ = librosa.load(a.raw / r["wav"], sr=TARGET_SR, mono=True)
            wav, _ = librosa.effects.trim(wav, top_db=40)
            pad = np.zeros(int(0.1 * TARGET_SR), dtype=np.float32)
            wav = loudness_normalize(np.concatenate([pad, wav, pad]))
            name = f"{r['id']}.wav"
            sf.write(wav_dir / name, wav, TARGET_SR, subtype="PCM_16")
            spk = f"{r['emotion']}|" if multi else ""
            meta.write(f"{name}|{spk}{r['text'].replace('|', ' ')}\n")
            total += len(wav) / TARGET_SR
        if a.real_clips:
            import csv
            n_real = 0
            with open(a.real_clips, encoding="utf-8") as fh:
                for r in csv.DictReader(fh, delimiter="|"):
                    emo = r.get("emotion") or "neutral"
                    if multi and emo not in min_sim:
                        continue  # an emotion the student is not trained on
                    wav, _ = librosa.load(a.real_clips.parent / "clips" / r["file"],
                                          sr=TARGET_SR, mono=True)
                    wav, _ = librosa.effects.trim(wav, top_db=40)
                    pad = np.zeros(int(0.1 * TARGET_SR), dtype=np.float32)
                    wav = loudness_normalize(np.concatenate([pad, wav, pad]))
                    name = "real_" + r["file"]
                    sf.write(wav_dir / name, wav, TARGET_SR, subtype="PCM_16")
                    spk = f"{emo}|" if multi else ""
                    meta.write(f"{name}|{spk}{r['text'].replace('|', ' ')}\n")
                    total += len(wav) / TARGET_SR
                    n_real += 1
            print(f"added {n_real} real clips")
    lines = len({r["line"] for r in rows})
    print(f"kept {len(best)}/{lines} lines, {total/3600:.2f} h; rejected takes: {reasons}")
    if multi:
        from collections import Counter
        print("lines per emotion:", dict(Counter(r["emotion"] for _, r in best.values())))


if __name__ == "__main__":
    main()
