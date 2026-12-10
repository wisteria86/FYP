"""Failure detectors for one rendered take (single-take quality work, PLAN_single_take.md phase 1).

Inputs: the info dict filled by SynthesizerTrn.infer(..., info=d) (interspersed token ids, frames per token,
frame f0 track), the 24 kHz wav, and the line's text. All times in ms.

  rushed_frac   share of phones whose own frames + the blank after them are <= 2 frames (<= 21 ms)
  phones_per_s  speaking rate in phones per second of speech
  final_rise_st pitch rise over the last word in semitones (median of its first 60% voiced frames -> max of
                its last 40%); only meaningful on lines ending in '.'
  final_vowel_ms frames given to the last vowel of the last word (+ its length mark and following blank)
  tail_ms       frames after the last phone (blanks, final punctuation)
  tail_audible_ms  how much of the audio after the last phone is louder than -35 dB re. the take's peak
"""
import numpy as np
from .text import PUNCT, SYMBOLS

HOP, SR = 256, 24000
FRAME_MS = 1000 * HOP / SR
N_PUNCT = len(PUNCT)
SPACE = SYMBOLS.index(" ")
MARKS = {SYMBOLS.index(c) for c in "ˈˌːˑ"}
LONG = SYMBOLS.index("ː")
VOWELS = {SYMBOLS.index(c) for c in "aeiouyæɑɐɒɔəɘɚɛɜɝɞɪʊʌɨʉøœɵɤɯʏᵻ" if c in SYMBOLS}


def detect(info, wav, text):
    ids = info["ids"].numpy().astype(int)
    w = info["w"].numpy().astype(float)
    f0 = info["f0"].numpy() if info.get("f0") is not None else None
    start = np.concatenate([[0], np.cumsum(w)[:-1]])  # first frame of each token
    phone = [(t > N_PUNCT) and (t not in MARKS) for t in ids]
    pidx = [i for i, p in enumerate(phone) if p]
    if not pidx:
        return {}
    # a phone's share = its own frames + a directly following blank (VITS puts many frames on blanks)
    pf = np.array([w[i] + (w[i + 1] if i + 1 < len(ids) and ids[i + 1] == 0 else 0) for i in pidx])
    last = pidx[-1]
    end_frame = start[last] + w[last] + (w[last + 1] if last + 1 < len(ids) and ids[last + 1] == 0 else 0)
    speech_s = (end_frame - start[pidx[0]]) * FRAME_MS / 1000
    out = {"rushed_frac": float(np.mean(pf <= 2)),
           "phones_per_s": float(len(pidx) / max(speech_s, 1e-3)),
           "tail_ms": float((w.sum() - end_frame) * FRAME_MS)}
    # last word: tokens after the last space that comes before the last phone
    sp = [i for i in range(last) if ids[i] == SPACE]
    w0 = sp[-1] + 1 if sp else 0
    word = [i for i in pidx if i >= w0]
    vow = [i for i in word if ids[i] in VOWELS]
    if vow:
        v = vow[-1]
        fr = w[v] + sum(w[j] for j in range(v + 1, min(v + 4, len(ids))) if ids[j] in (0, LONG))
        out["final_vowel_ms"] = float(fr * FRAME_MS)
    if f0 is not None:
        a, b = int(start[word[0]]), int(end_frame)
        seg = f0[a:b]
        seg = seg[seg > 0]
        if len(seg) >= 5 and text.strip().endswith("."):
            k = int(len(seg) * 0.6)
            out["final_rise_st"] = float(12 * np.log2(seg[k:].max() / np.median(seg[:k])))
    # audible tail in the waveform, after the last phone's frames
    s0 = int(end_frame * HOP)
    if s0 < len(wav):
        fr = np.lib.stride_tricks.sliding_window_view(wav, HOP)[::HOP]
        db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) / (np.abs(wav).max() + 1e-9) + 1e-9)
        out["tail_audible_ms"] = float((db[s0 // HOP:] > -35).sum() * FRAME_MS)
    else:
        out["tail_audible_ms"] = 0.0
    return out
