"""Live Hu Tao TTS (PLAN_single_take.md phase 5): one take per sentence, streamed, no checker.

    from ttsnet.live import LiveTTS
    tts = LiveTTS()                                   # loads v2 polished + ELECTRA-small word context (local)
    for sentence, wav in tts.stream("Hello there. How are you today?"):
        play(wav)                                     # float32 mono, tts.sr (24 kHz)

stream() renders ahead on a background thread: while sentence k plays, sentence k+1 is being made, so after the
first sentence the listener never waits (one take is ~0.25 s on the GPU, far shorter than any sentence).
Time to first audio = one sentence render. Long sentences are split at clause punctuation so the first chunk
is short.

Settings = the best single-take setting found on 2026-12-09 (single_take_eval.py, 100 held-out lines:
3.3% WER, voice 0.751, UTMOSv2 2.57): dur_temp 0.7, f0_temp 0.85, ac_temp 0.3, fm_steps 32, dur_max 45,
devoice p t k f th s sh h, timing = mean of 16 draws (one batched call) rounded UP.
Post-filter: +7 dB presence EQ (ttsnet/eq.py, 0.9-5 kHz, loudness kept) -- the raw output sounds tired/muffled;
the user picked +7 dB by ear on 2026-12-09.
"""
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .eq import presence  # noqa: E402
from .text import phonemize, to_ids, intersperse, SYMBOL_TO_ID  # noqa: E402

# Model weights: $HIKARI_TTS_MODEL, else the published usable weights (weights/hutao_tts.pt), else the local run.
# Best single-take model (2026-12-10, 600-sentence test 1.51% WER): v2 polished + decoder fine-tuned on generated latents.
_CANDIDATES = [os.environ.get("HIKARI_TTS_MODEL", ""), ROOT / "weights/hutao_tts.pt", ROOT / "runs/dec_gta/gta.pt",
               ROOT / "runs/hutao2_fma/polished.pt"]
MODEL = next((Path(c) for c in _CANDIDATES if c and Path(c).exists()), ROOT / "weights/hutao_tts.pt")
SPEAKER = 592
LIVE = dict(dur_temp=0.7, f0_temp=0.85, ac_temp=0.3, fm_steps=32, dur_max=45, dur_avg=16, dur_mode="ceil")
DEVOICE = "ptkfθsʃh"
EQ_DB = 7.0  # presence boost; 0 = raw model output
MAX_WORDS = 22  # split longer sentences at , ; : — so no chunk is very long


def clean(t):
    """Same cleaning as the training transcripts (prep_hutao.clean), plus whitespace/quote tidying."""
    t = re.sub(r"\*\s*sigh\w*\s*\*", " <sigh> ", t, flags=re.I)
    t = re.sub(r"\*\s*(laugh|giggle|chuckle)\w*\s*\*", " <laugh> ", t, flags=re.I)
    t = re.sub(r"\*[^*]*\*", " ", t)
    t = re.sub(r"[♪~\"“”]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def split_sentences(text, max_words=MAX_WORDS):
    """Sentences at . ! ? (keeping the mark); over-long ones split again at , ; : —."""
    text = clean(text)
    out = []
    for s in re.split(r"(?<=[.!?…])\s+", text):
        s = s.strip()
        if not s or not re.search(r"[A-Za-z0-9]", s):
            continue
        if len(s.split()) <= max_words:
            out.append(s); continue
        parts, cur = re.split(r"(?<=[,;:—])\s+", s), ""
        for p in parts:
            if cur and len((cur + " " + p).split()) > max_words:
                out.append(cur); cur = p
            else:
                cur = (cur + " " + p).strip()
        if cur:
            out.append(cur)
    return out


class LiveTTS:
    def __init__(self, model=MODEL, device=None, speaker=SPEAKER, seed=None, eq_db=EQ_DB, **overrides):
        from train import build
        torch.backends.cudnn.benchmark = False
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(model, map_location="cpu", weights_only=False)
        self.cfg = ck["config"]
        self.net, _, _ = build(self.cfg, ck["n_speakers"], self.dev)
        self.net.load_state_dict(ck["g"]); self.net.eval()
        self.sr = self.cfg["data"]["sample_rate"]
        self.sid = torch.LongTensor([speaker]).to(self.dev)
        self.kw = dict(LIVE, **overrides)
        self.kw["devoice"] = torch.LongTensor([SYMBOL_TO_ID[c] for c in DEVOICE])
        self.wc = None
        if getattr(self.net, "ctx_dim", 0):
            from .context import WordContext
            self.wc = WordContext(self.dev)
        self.seed = seed
        self.eq_db = eq_db
        self.lock = threading.Lock()
        self.say("Hi.")  # warm-up: first CUDA calls are slow

    @torch.no_grad()
    def say(self, sentence, seed=None):
        """One take of one sentence -> float32 numpy wav."""
        ph = phonemize([sentence])[0]
        ids = intersperse(to_ids(ph))
        x = torch.LongTensor([ids]).to(self.dev); xl = torch.LongTensor([len(ids)]).to(self.dev)
        kw = dict(self.kw)
        if self.wc is not None:
            kw["ctx"] = self.wc.features([sentence], [ph])[0][None].to(self.dev)
        s = seed if seed is not None else self.seed
        with self.lock:
            if s is not None:
                torch.manual_seed(s)
            o = self.net.infer(x, xl, sid=self.sid, max_len=3000, **kw)
        w = o[0, 0].float().cpu().numpy()
        return presence(w, self.sr, gain_db=self.eq_db) if self.eq_db else w

    def stream(self, text, lookahead=1, gap_ms=0):
        """Yield (sentence, wav) as soon as each is ready, rendering up to `lookahead` sentences ahead."""
        sents = split_sentences(text)
        q = queue.Queue(maxsize=max(1, lookahead))
        stop = threading.Event()

        def work():
            for i, s in enumerate(sents):
                if stop.is_set():
                    break
                try:
                    w = self.say(s, None if self.seed is None else self.seed + i)
                except Exception as e:  # never kill the conversation over one sentence
                    print(f"[LiveTTS] failed on {s!r}: {e}", file=sys.stderr)
                    w = np.zeros(int(self.sr * 0.2), np.float32)
                if gap_ms:
                    w = np.concatenate([w, np.zeros(int(self.sr * gap_ms / 1000), np.float32)])
                q.put((s, w))
            q.put(None)

        th = threading.Thread(target=work, daemon=True); th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop.set()

    def synthesize(self, text, gap_ms=120):
        """Whole text -> one wav (sentences joined with a short pause)."""
        return np.concatenate([w for _, w in self.stream(text, gap_ms=gap_ms)] or [np.zeros(1, np.float32)])
