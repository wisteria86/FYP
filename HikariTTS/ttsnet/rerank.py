"""Best-of-N: render several takes of a line and keep the clearest one that sounds most like her.

Scoring per take: Whisper word errors against the input text (lower wins); ties are broken by ECAPA
voice similarity to her real clips (higher wins). Only Whisper large-v3 is cached locally, so that is
the scorer for now; a smaller Whisper would make this cheap enough for live use.

    rr = Reranker(real_wavs, device="cuda")
    wav, info = rr.best(lambda seed: render(seed), text, n=4)
"""
import re
import numpy as np
import torch
import librosa
import jiwer

_norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


class Reranker:
    def __init__(self, real_wavs, device="cuda", asr="large-v3", mos=False):
        from faster_whisper import WhisperModel
        from speechbrain.inference.speaker import EncoderClassifier
        self.dev = device
        self.asr = WhisperModel(asr, device=device, compute_type="float16" if device == "cuda" else "int8")
        self.spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                  run_opts={"device": device}, savedir="F:/TTS/.cache/ecapa")
        ref = np.mean([self.embed(librosa.load(p, sr=16000)[0]) for p in real_wavs], 0)
        self.ref = ref / np.linalg.norm(ref)
        self.mos = None
        if mos:  # naturalness-aware picking: among the clearest takes, keep the most natural one
            import os
            os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
            import utmosv2
            self.mos = utmosv2.create_model(pretrained=True, device=device)

    def embed(self, w16):
        with torch.no_grad():
            e = self.spk.encode_batch(torch.from_numpy(w16)[None]).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)

    def score(self, wav24, text):
        w = librosa.resample(wav24, orig_sr=24000, target_sr=16000)
        segs, _ = self.asr.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)
        hyp = _norm(" ".join(s.text for s in segs))
        return jiwer.wer(_norm(text), hyp) if _norm(text) else 0.0, float(self.embed(w) @ self.ref), hyp

    def best(self, render, text, n=4, seeds=None):
        """render(seed) -> float32 numpy wav at 24 kHz. Returns (wav, dict with every take's scores)."""
        seeds = seeds or list(range(n))
        takes = []
        for s in seeds:
            w = render(s)
            wer, sim, hyp = self.score(w, text)
            mos = 0.0
            if self.mos is not None:
                mos = float(np.asarray(self.mos.predict(data=w.astype(np.float32), sr=24000, device=self.dev,
                                             num_workers=0, verbose=False)).ravel()[0])
            # clearest first; then most natural (if scoring naturalness), then most like her
            takes.append((wer, -mos, -sim, s, w, hyp))
        takes.sort(key=lambda t: t[:3])
        wer, nmos, nsim, s, w, hyp = takes[0]
        return w, {"seed": s, "wer": wer, "sim": -nsim, "mos": -nmos, "hyp": hyp,
                   "all": [(t[3], round(t[0], 3), round(-t[2], 3), round(-t[1], 2)) for t in takes]}
